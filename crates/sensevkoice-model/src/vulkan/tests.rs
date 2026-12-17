//! Model-independent hardware tests. Set SVK_TEST_GPU to a Vulkan index
//! and run cargo test -p sensevkoice-model --release vulkan:: -- --ignored.
use super::*;
use sensevkoice_core::Device;

fn for_device(mut check: impl FnMut(Arc<Gpu>) -> Result<()>) -> Result<()> {
    let index = std::env::var("SVK_TEST_GPU")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()?;
    let device = Device::Vulkan(index);
    for precision in [Precision::Fp32, Precision::Fp16] {
        let gpu = sensevkoice_backend::open(&device, precision)?;
        if gpu.precision == precision {
            check(gpu)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn partial_projection_tiles() -> Result<()> {
    for_device(|gpu| {
        for (k, n) in [
            (560, 1536),
            (512, 1536),
            (512, 512),
            (512, 2048),
            (2048, 512),
            (512, 25056),
        ] {
            vulkan_gemm(gpu.clone(), 17, k, n, 2)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires Vulkan compute"]
fn argmax_ties_padding_and_nonfinite() -> Result<()> {
    for_device(|gpu| {
        let h = gpu.precision == Precision::Fp16;
        let mut rt = Runtime::new(gpu)?;
        let mut x = vec![-3f32; 5 * (VOCAB + 1)];
        let [a, b, c, d, e] = x.as_chunks_mut::<{ VOCAB + 1 }>().0 else {
            unreachable!()
        };
        a[2] = 1.;
        a[512] = 1.;
        b[VOCAB - 1] = 5.;
        b[VOCAB] = 10.;
        c[VOCAB] = f32::NAN;
        d[12000] = f32::INFINITY;
        e[1] = f32::NAN;
        e[VOCAB - 1] = 10.;
        let data = if h {
            let bits: Vec<u16> = x.into_iter().map(|v| f16::from_f32(v).to_bits()).collect();
            bytemuck::cast_slice(&bits).to_vec()
        } else {
            bytemuck::cast_slice(&x).to_vec()
        };
        let input = rt.alloc(data.len() as u64, true)?;
        let output = rt.alloc(5 * 4, true)?;
        rt.write(input, 0, &data)?;
        rt.begin(false)?;
        rt.dispatch(
            "argmax",
            spv!("top", h),
            [0; 3],
            [5, 0, 0],
            [5, 1, 1],
            &[input, output],
        )?;
        rt.finish()?;
        rt.submit()?;
        let ids: Vec<_> = rt
            .read(output, 20)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(ids, [2, (VOCAB - 1) as i32, 0, -1, -1]);
        Ok(())
    })
}

#[test]
#[ignore = "requires Vulkan compute"]
fn fsmn_edges_and_residual() -> Result<()> {
    for_device(|gpu| {
        let h = gpu.precision == Precision::Fp16;
        let mut rt = Runtime::new(gpu)?;
        let mut upload = |data: Vec<f32>| -> Result<Buf> {
            let bytes = if h {
                let bits: Vec<u16> = data
                    .into_iter()
                    .map(|v| f16::from_f32(v).to_bits())
                    .collect();
                bytemuck::cast_slice(&bits).to_vec()
            } else {
                bytemuck::cast_slice(&data).to_vec()
            };
            let b = rt.alloc(bytes.len() as u64, true)?;
            rt.write(b, 0, &bytes)?;
            Ok(b)
        };
        let t = 17usize;
        let mut rows = vec![0.; 1536 * t];
        for (i, row) in rows.as_chunks_mut::<1536>().0.iter_mut().enumerate() {
            row[1024..].fill(i as f32);
        }
        let qkv = upload(rows)?;
        let taps = upload((0..11 * 512).map(|i| (i / 512) as f32).collect())?;
        let context = upload(vec![1.; 512 * t])?;
        let x = rt.alloc((512 * t * 4) as u64, true)?;
        rt.write(x, 0, bytemuck::cast_slice(&vec![2f32; t * 512]))?;
        let memory = rt.alloc(x.size, true)?;
        rt.begin(false)?;
        rt.dispatch(
            "fsmn",
            spv!("fsmn", h),
            [0; 3],
            [t as u32, 0, 0],
            [t as u32, 1, 1],
            &[qkv, taps, context, x, memory],
        )?;
        rt.finish()?;
        rt.submit()?;
        let actual = read_float(&rt, x, false)?;
        let memory = read_float(&rt, memory, false)?;
        for i in 0..t {
            let expected = i
                + (0..11)
                    .filter_map(|j| (i + j).checked_sub(5).filter(|r| *r < t).map(|r| r * j))
                    .sum::<usize>();
            for col in 0..512 {
                assert_eq!(actual[i * 512 + col], expected as f32 + 3.);
                assert_eq!(memory[i * 512 + col], expected as f32);
            }
        }
        Ok(())
    })
}
