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
        ensure!(
            plan.ops.len() == 70 * names.len() + 1,
            "unexpected encoder plan"
        );
        let split = 50 * names.len();
        for (i, pair) in view.as_chunks::<16>().0.iter().enumerate() {
            let key = if i == split {
                "after_norm"
            } else {
                names[(i - usize::from(i > split)) % names.len()]
            };
            let begin = u64::from_le_bytes(pair[..8].try_into()?);
            let end = u64::from_le_bytes(pair[8..].try_into()?);
            *totals.entry(key).or_default() +=
                end.saturating_sub(begin) as f64 * queue.get_timestamp_period() as f64 / 1e6;
        }
        Ok(totals)
    }
}
