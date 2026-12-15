//! Symmetric per-output-channel weight quantization, once at model load.
use super::*;

pub(super) struct Projection {
    pub pair: [Buffer; 2],
    pub scales: Option<Buffer>,
}
pub(super) struct Scratch {
    pub narrow: Buffer,
    pub wide: Buffer,
    pub scales: Buffer,
}

impl Projection {
    pub(super) fn quantize(
        source: Buffer,
        n: usize,
        bias: Buffer,
        setup: &WgpuSetup,
        pipelines: &mut HashMap<String, w::ComputePipeline>,
    ) -> Result<Self> {
        let dev = &setup.device;
        let alloc = |size| {
            dev.create_buffer(&w::BufferDescriptor {
                label: Some("INT8 projection"),
                size,
                usage: U::STORAGE,
                mapped_at_creation: false,
            })
        };
        let weights = alloc(source.size() / 2);
        let scales = alloc((n * 4) as u64);
        let mut b = Builder {
            subgroup: false,
            tile: matmul::Tile::M32K8,
            dev,
            pipelines,
            ops: Vec::new(),
            captures: Vec::new(),
            trace: false,
        };
        b.dispatch(
            include_str!("pack.wgsl").to_owned(),
            &[&source, &weights, &scales],
            (n.div_ceil(256) as u32, 1, 1),
        )?;
        let mut cmd = dev.create_command_encoder(&Default::default());
        encode(&mut cmd, &b.ops);
        setup.queue.submit([cmd.finish()]);
        Ok(Self {
            pair: [weights, bias],
            scales: Some(scales),
        })
    }
}

impl Builder<'_> {
    pub(super) fn projection(
        &mut self,
        x: &Buffer,
        weights: &Projection,
        y: &Buffer,
        shape: (usize, usize, usize),
        half: bool,
        scratch: Option<&Scratch>,
    ) -> Result<()> {
        let (t, k, n) = shape;
        let relu = n == 2048;
        let Some(cols) = &weights.scales else {
            return self.linear(x, &weights.pair, y, shape, half, relu);
        };
        let tmp = scratch.context("missing INT8 scratch")?;
        let packed = if k == 512 { &tmp.narrow } else { &tmp.wide };
        ensure!(
            packed.size() == (t * k) as u64,
            "INT8 activation size mismatch"
        );
        let shader = format!(
            "enable f16; const K4={}u;\n{}",
            k / 4,
            include_str!("quant.wgsl")
        );
        self.dispatch(shader, &[x, packed, &tmp.scales], (t as u32, 1, 1))?;
        self.dispatch(
            dot8::shader(k, n, relu),
            &[
                packed,
                &weights.pair[0],
                &weights.pair[1],
                y,
                &tmp.scales,
                cols,
            ],
            dot8::grid(t, n),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sensevkoice_core::{Device, Precision};
    #[test]
    #[ignore = "requires Intel Vulkan FP16 subgroups"]
    fn packed_signed_projections() -> Result<()> {
        let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), Precision::Fp16)?;
        let dev = &gpu.setup.device;
        let upload = |data: &[f32]| {
            let bytes: Vec<_> = data
                .iter()
                .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                .collect();
            dev.create_buffer_init(&w::util::BufferInitDescriptor {
                label: None,
                contents: &bytes,
                usage: U::STORAGE,
            })
        };
        let alloc = |size: usize, usage| {
            dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let mut pipelines = HashMap::new();
        let m = 9;
        // Force scale 1/32 in every nonzero vector. Exercise signed bytes,
        // zero rows/columns, ReLU, partial row tiles, panels and the CTC tail.
        for (k, n) in [(512, 2048), (2048, 512), (512, 96)] {
            let mut a = vec![0.; m * k];
            let mut w = vec![0.; k * n];
            for i in 1..m {
                for p in 0..k {
                    a[i * k + p] = (((p * 19 + i * 71) % 255) as f32 - 127.) / 32.;
                }
            }
            for j in 1..n {
                for p in 0..k {
                    w[p * n + j] = (((p * 29 + j * 3) % 255) as f32 - 127.) / 32.;
                }
            }
            let weights = Projection::quantize(
                upload(&w),
                n,
                upload(&vec![-0.5; n]),
                &gpu.setup,
                &mut pipelines,
            )?;
            let tmp = Scratch {
                narrow: alloc(m * 512, U::STORAGE),
                wide: alloc(m * 2048, U::STORAGE),
                scales: alloc(m * 4, U::STORAGE),
            };
            let output = alloc(2 * m * n, U::STORAGE | U::COPY_SRC);
            let stage = alloc(2 * m * n, U::MAP_READ | U::COPY_DST);
            let mut b = Builder {
                subgroup: true,
                tile: matmul::Tile::M32K8,
                dev,
                pipelines: &mut pipelines,
                ops: vec![],
                captures: vec![],
                trace: false,
            };
            b.projection(&upload(&a), &weights, &output, (m, k, n), true, Some(&tmp))?;
            let mut cmd = dev.create_command_encoder(&Default::default());
            encode(&mut cmd, &b.ops);
            cmd.copy_buffer_to_buffer(&output, 0, &stage, 0, stage.size());
            gpu.setup.queue.submit([cmd.finish()]);
            let actual = read(dev, &stage, stage.size(), true)?;
            for i in 0..m {
                for j in (0..n).step_by(17).chain([n - 1]) {
                    let value = (0..k).map(|p| a[i * k + p] * w[p * n + j]).sum::<f32>() - 0.5;
                    let expected = if n == 2048 { value.max(0.) } else { value };
                    assert_eq!(
                        actual[i * n + j],
                        half::f16::from_f32(expected).to_f32(),
                        "K={k} N={n} ({i},{j})"
                    );
                }
            }
        }
        Ok(())
    }
}
