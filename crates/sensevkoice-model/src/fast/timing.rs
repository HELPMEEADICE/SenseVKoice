//! Diagnostic replay only. Each operator is separately timestamped on the device.
use super::*;
use std::collections::BTreeMap;

impl Encoder {
    pub(crate) fn measure(&self) -> Result<BTreeMap<&'static str, f64>> {
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("encoder lock poisoned"))?;
        let plan = state
            .plan
            .as_ref()
            .context("run predict before profiling")?;
        let dev = &self.setup.device;
        let queue = &self.setup.queue;
        ensure!(
            dev.features().contains(w::Features::TIMESTAMP_QUERY),
            "device lacks timestamp support"
        );
        let count = 2 * plan.ops.len() as u32;
        let query = dev.create_query_set(&w::QuerySetDescriptor {
            label: None,
            ty: w::QueryType::Timestamp,
            count,
        });
        let size = u64::from(count) * 8;
        let alloc = |usage| {
            dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolve = alloc(U::QUERY_RESOLVE | U::COPY_SRC);
        let readback = alloc(U::MAP_READ | U::COPY_DST);
        let mut cmd = dev.create_command_encoder(&Default::default());
        cmd.clear_buffer(&plan.zero, 0, None);
        for (i, op) in plan.ops.iter().enumerate() {
            let mut pass = cmd.begin_compute_pass(&w::ComputePassDescriptor {
                label: None,
                timestamp_writes: Some(w::ComputePassTimestampWrites {
                    query_set: &query,
                    beginning_of_pass_write_index: Some(i as u32 * 2),
                    end_of_pass_write_index: Some(i as u32 * 2 + 1),
                }),
            });
            pass.set_pipeline(&op.pipeline);
            pass.set_bind_group(0, &op.group, &[]);
            pass.dispatch_workgroups(op.grid.0, op.grid.1, op.grid.2);
        }
        cmd.resolve_query_set(&query, 0..count, &resolve, 0);
        cmd.copy_buffer_to_buffer(&resolve, 0, &readback, 0, size);
        queue.submit([cmd.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback.map_async(w::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        dev.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        let view = readback.get_mapped_range(..)?;
        let mut totals = BTreeMap::new();
        let names = [
            "norm1",
            "qkv",
            "qk",
            "softmax",
            "av",
            "output",
            "fsmn_residual",
            "norm2",
            "ffn_up_relu",
            "ffn_down",
            "residual",
        ];
        let mut labels = Vec::new();
        for (idx, b) in self.layers.iter().enumerate() {
            if idx == 50 {
                labels.push("after_norm");
            }
            for name in names {
                if plan.fused_av && name == "softmax" {
                    continue;
                }
                if plan.fused_av && name == "av" {
                    labels.push("softmax_av");
                    continue;
                }
                // Layer 49 keeps FP32 projections and the separate add.
                if plan.fused_down && idx != 49 {
                    if name == "residual" {
                        continue;
                    }
                    if name == "ffn_down" {
                        labels.push("ffn_down_residual");
                        continue;
                    }
                }
                let q = match name {
                    "qkv" => Some(&b.qkv),
                    "output" => Some(&b.out),
                    "ffn_up_relu" => Some(&b.up),
                    "ffn_down" => Some(&b.down),
                    _ => None,
                };
                if q.is_some_and(|p| p.scales.is_some()) {
                    labels.push("quantize");
                }
                labels.push(name);
            }
        }
        ensure!(plan.ops.len() == labels.len(), "unexpected encoder plan");
        for (key, pair) in labels.into_iter().zip(view.as_chunks::<16>().0) {
            let begin = u64::from_le_bytes(pair[..8].try_into()?);
            let end = u64::from_le_bytes(pair[8..].try_into()?);
            *totals.entry(key).or_default() +=
                end.saturating_sub(begin) as f64 * queue.get_timestamp_period() as f64 / 1e6;
        }
        Ok(totals)
    }
}
