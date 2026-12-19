//! Hardware tests. See README.md for the GPU, checkpoint and CMVN variables.
//! Run cargo test -p sensevkoice-model --release vulkan:: -- --ignored.
use super::*;
use sensevkoice_core::Device;

#[test]
fn ctc_padding_preserves_each_row_and_clears_stale_bytes() {
    for size in [2, 4] {
        for rows in [1, 5] {
            let width = VOCAB * size;
            let len = width * rows;
            let mut buf: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let src = buf.clone();
            if rows == 1 {
                buf.resize(len + 100, 255);
            }
            let used = pad_vocab(&mut buf, len, size);
            assert_eq!(used, rows * (width + size));
            for (i, row) in buf[..used].chunks_exact(width + size).enumerate() {
                assert_eq!(&row[..width], &src[i * width..(i + 1) * width]);
                assert!(row[width..].iter().all(|&x| x == 0));
            }
        }
    }
}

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
            if gpu.nvidia_tiles() && gpu.precision == Precision::Fp32 && matches!(n, 1536 | 2048) {
                // Check both FP32 tile boundaries and the 560-wide first
                // projection, which needs the original K tail handling.
                for t in [32, 33, 112, 113, 171] {
                    vulkan_gemm(gpu.clone(), t, k, n, 1)?;
                }
            }
            if gpu.precision == Precision::Fp16 && k == 512 && matches!(n, 512 | 1536 | 2048) {
                // NVIDIA switches tile height at 81/105. Intel attention
                // output switches from compact to paired loads at 97.
                for t in [80, 81, 96, 97, 104, 105] {
                    vulkan_gemm(gpu.clone(), t, k, n, 1)?;
                }
            }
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

        // Replay without the diagnostic binding and compare every residual.
        rt.write(x, 0, bytemuck::cast_slice(&vec![2f32; t * 512]))?;
        rt.begin(false)?;
        rt.dispatch(
            "fsmn",
            spv!("fsmn_residual", h),
            [0; 3],
            [t as u32, 0, 0],
            [t as u32, 1, 1],
            &[qkv, taps, context, x],
        )?;
        rt.finish()?;
        rt.submit()?;
        assert_eq!(read_float(&rt, x, false)?, actual);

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
/// Reference checks for local developer hardware. Inputs are the original
/// model directory and normalized features emitted by the audio exporter.
#[test]
#[ignore = "requires SVK_TEST_MODEL_DIR, SVK_TEST_CMVN and Vulkan compute"]
fn fp32_trace_and_recording_reuse() -> Result<()> {
    let dir = std::env::var("SVK_TEST_MODEL_DIR")?;
    let dir = Path::new(&dir);
    let raw = std::fs::read(std::env::var("SVK_TEST_CMVN")?)?;
    ensure!(
        raw.len().is_multiple_of(560 * 4) && raw.len() >= 560 * 4 * 8,
        "invalid test CMVN"
    );
    let x = Features {
        frames: raw.len() / (560 * 4),
        data: raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
    };
    let mut reference = BTreeMap::new();
    let cpu = Model::load_cpu(dir)?;
    let predict = |model: &Model, x: &Features| model.predict(x, Language::Auto, true);
    let expected = predict(&cpu, &x)?;
    cpu.trace(&x, Language::Auto, true, |name, v| {
        reference.insert(name.to_owned(), v.to_owned());
        Ok(())
    })?;
    drop(cpu);
    let index = std::env::var("SVK_TEST_GPU")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()?;
    let (model, gpu) = Model::open_vulkan(dir, &Device::Vulkan(index), Precision::Fp32, false)?;
    let timestamps = gpu.timestamp_bits > 0;
    drop(gpu);
    let first = predict(&model, &x)?;
    let collapse = |mut ids: Vec<usize>| {
        ids.dedup();
        ids.retain(|&id| id != 0);
        ids
    };
    eprintln!(
        "frame agreement {}/{}",
        first.iter().zip(&expected).filter(|(a, b)| a == b).count(),
        expected.len()
    );
    assert_eq!(collapse(first.clone()), collapse(expected));
    let mut checked = 0;
    let mut failed = vec![];
    model.trace(&x, Language::Auto, true, |name, values| {
        if name == "attention0" {
            // Verify the diagnostic callback can re-enter the same model.
            assert_eq!(predict(&model, &x)?, first);
        }
        let wanted = reference
            .remove(name)
            .with_context(|| format!("unexpected trace {name}"))?;
        assert_eq!(wanted.len(), values.len());
        let (mut max, mut err, mut scale, mut dot, mut a2, mut b2) = (0f64, 0., 0., 0., 0., 0.);
        for (&a, &b) in wanted.iter().zip(values) {
            let (a, b) = (a as f64, b as f64);
            let d = (a - b).abs();
            max = max.max(d);
            err += d;
            scale += a.abs();
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        let cosine = dot / (a2 * b2).sqrt();
        println!(
            "{name},{max:.9},{:.9},{:.9},{cosine:.10}",
            err / values.len() as f64,
            err / scale.max(1e-12)
        );
        if !cosine.is_finite() || cosine < 0.9999 {
            failed.push(name.to_owned());
        }
        checked += 1;
        Ok(())
    })?;
    assert!(reference.is_empty());
    assert_eq!(checked, 213);
    assert!(failed.is_empty(), "tensor cosine below 0.9999: {failed:?}");
    // Exceed the recording cache on ordinary validation samples, then
    // revisit the full shape to check eviction and deterministic replay.
    let limit = runtime::PLAN_COUNT.min(x.frames - 1);
    for delta in [0, 1, 2, 3, 1].into_iter().chain(4..=limit).chain([0]) {
        let frames = x.frames - delta;
        let shortened = Features {
            frames,
            data: x.data[..frames * 560].to_vec(),
        };
        let prediction = predict(&model, &shortened)?;
        if delta == 0 {
            assert_eq!(prediction, first);
        }
        assert_eq!(prediction.len(), frames + 4);
    }
    if limit == runtime::PLAN_COUNT {
        // Revisiting length -1 kept it hot. The two misses replaced slot
        // zero and then length -2, without discarding the shared arena.
        let Engine::Vulkan(encoder) = &model.engine else {
            unreachable!()
        };
        let state = encoder.state.lock().unwrap();
        let t = x.frames as u32 + 4;
        assert_eq!(state.plans.len(), runtime::PLAN_COUNT);
        assert_eq!(state.plans[0].t, t - limit as u32);
        assert!(state.plans[0].capacity >= t);
        assert!(state.plans.iter().any(|p| p.t == t - 1));
        assert!(!state.plans.iter().any(|p| p.t == t - 2));
    }
    if timestamps {
        for _ in 0..2 {
            let totals = model.profile_encoder()?;
            assert!(totals["qkv"] > 0.);
        }
        assert_eq!(predict(&model, &x)?, first);
    }
    Ok(())
}
/// Use values exactly representable at the dynamic quantization scale 1/32.
/// This catches swapped bytes, unsigned accumulation, and row/column mixups.
#[test]
#[ignore = "requires Intel FP16 subgroups and signed integer dot products"]
fn intel_signed_projection() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), Precision::Fp16)?;
    ensure!(
        intel(&gpu) && gpu.supports_intel_int8(),
        "Intel INT8 unavailable"
    );
    let m = 9usize;
    let bits =
        |data: &[f32]| -> Vec<u16> { data.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    for (k, n) in [(512usize, 2048usize), (2048, 512), (512, 96)] {
        let mut rt = Runtime::new(gpu.clone())?;
        rt.start_upload()?;
        let mut a = vec![0f32; m * k];
        let mut b = vec![0f32; k * n];
        // Row and column zero exercise the zero-scale guard.
        for i in 1..m {
            for p in 0..k {
                a[i * k + p] = ((p * 19 + i * 71) % 255) as f32 / 32. - 127. / 32.;
            }
        }
        for j in 1..n {
            for p in 0..k {
                b[p * n + j] = ((p * 29 + j * 3) % 255) as f32 / 32. - 127. / 32.;
            }
        }
        let src = rt.upload(bytemuck::cast_slice(&bits(&a)))?;
        let bias = rt.upload(bytemuck::cast_slice(&bits(&vec![-0.5; n])))?;
        let (w, scale) = pack(&mut rt, bytemuck::cast_slice(&bits(&b)), k, n)?;
        rt.end_upload()?;
        let p = Projection {
            w,
            b: bias,
            k: k as u32,
            n: n as u32,
            h: true,
            scale: Some(scale),
        };
        let linear = Linear {
            t: m as u32,
            subgroup: true,
            quant: Some([
                rt.alloc((m * k) as u64, false)?,
                rt.alloc((m * 4) as u64, false)?,
            ]),
        };
        let y = rt.alloc((2 * m * n) as u64, true)?;
        rt.begin(false)?;
        linear.run(&mut rt, "signed", src, &p, y, None)?;
        rt.finish()?;
        rt.submit()?;
        let out = read_float(&rt, y, true)?;
        for i in 0..m {
            for j in 0..n {
                let value = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum::<f32>() - 0.5;
                let value = if n == 2048 { value.max(0.) } else { value };
                assert_eq!(
                    out[i * n + j],
                    f16::from_f32(value).to_f32(),
                    "{k} x {n}, i={i}, j={j}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA subgroup operations and FP16"]
fn optimized_attention_matches_reference() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("NVIDIA".into()), Precision::Fp16)?;
    ensure!(
        gpu.precision == Precision::Fp16 && gpu.nvidia_tiles() && gpu.subgroup == 32,
        "NVIDIA FP16 warp required"
    );
    let mut rt = Runtime::new(gpu)?;
    for t in [5u32, 16, 21, 31, 32, 129, 159, 160, 171, 191, 192] {
        let medium = t > 128;
        let tile = if medium { 16 } else { 8 };
        let bits: Vec<_> = (0..t * 1536)
            .map(|i| f16::from_f32(((i * 37 % 239) as f32 - 119.) / 128.).to_bits())
            .collect();
        let input = rt.alloc(bits.len() as u64 * 2, true)?;
        rt.write(input, 0, bytemuck::cast_slice(&bits))?;
        let scores = rt.alloc(16 * u64::from(t * t), false)?;
        let bytes = u64::from(t) * 1024;
        let expected = rt.alloc(bytes, true)?;
        let fused = rt.alloc(bytes, true)?;
        rt.begin(false)?;
        let params = [t, 0, 0];
        rt.dispatch(
            "qk",
            if medium {
                spv!("qk16")
            } else {
                spv!("nv_short")
            },
            [0; 3],
            params,
            [t.div_ceil(tile), t.div_ceil(tile), 4],
            &[input, scores],
        )?;
        rt.dispatch(
            "softmax_av",
            spv!("warp16"),
            [if medium { 256 } else { 128 }, 0, 0],
            params,
            [4, t, 1],
            &[input, scores, expected],
        )?;
        if medium {
            rt.dispatch(
                "qk",
                spv!("nv_short"),
                [0; 3],
                params,
                [t.div_ceil(8), t.div_ceil(8), 4],
                &[input, scores],
            )?;
            rt.dispatch(
                "softmax_av",
                spv!("nv_medium"),
                [0; 3],
                params,
                [4, t, 1],
                &[input, scores, fused],
            )?;
        } else {
            rt.dispatch(
                "short_attention",
                spv!("nv_tiny"),
                [0; 3],
                params,
                [4, t, 1],
                &[input, fused],
            )?;
        }
        rt.finish()?;
        rt.submit()?;
        let reference = rt.read(expected, bytes as usize)?;
        let actual = rt.read(fused, bytes as usize)?;
        let first = actual.iter().zip(&reference).position(|(a, b)| a != b);
        ensure!(first.is_none(), "T={t} mismatch at byte {first:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Intel FP16 subgroups"]
fn interleaved_projections_match_row_major() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), Precision::Fp16)?;
    ensure!(intel(&gpu) && gpu.subgroup_f16, "Intel FP16 required");
    let mut rt = Runtime::new(gpu)?;
    let t = 17usize;
    for (k, n) in [(512usize, 1536usize), (512, 2048), (2048, 512)] {
        let values = |len: usize| {
            (0..len)
                .map(|i| f16::from_f32(((i * 37 % 239) as f32 - 119.) / 512.).to_bits())
                .collect::<Vec<_>>()
        };
        let input = values(t * k);
        let mut packed = vec![0u16; t * k];
        for (i, x) in input.as_chunks::<4>().0.iter().enumerate() {
            let j = (i % (k / 4) * t + i / (k / 4)) * 4;
            packed[j..j + 4].copy_from_slice(x);
        }
        rt.start_upload()?;
        let a = rt.upload(bytemuck::cast_slice(&input))?;
        let b = rt.upload(bytemuck::cast_slice(&packed))?;
        let w = rt.upload(bytemuck::cast_slice(&values(k * n)))?;
        let bias = rt.upload(bytemuck::cast_slice(&values(n)))?;
        rt.end_upload()?;
        let size = (t * n * 2) as u64;
        let expected = rt.alloc(size, true)?;
        let actual = rt.alloc(size, true)?;
        rt.begin(false)?;
        let spec = [k as u32 / 4, n as u32 / 4, u32::from(n == 2048)];
        let grid = [n as u32 / 64, t.div_ceil(8) as u32, 1];
        for (shader, x, y) in [(spv!("direct"), a, expected), (spv!("compact"), b, actual)] {
            rt.dispatch(
                "projection",
                shader,
                spec,
                [t as u32, 0, 0],
                grid,
                &[x, w, bias, y],
            )?;
        }
        rt.finish()?;
        rt.submit()?;
        let lhs = rt.read(expected, size as usize)?;
        let rhs = rt.read(actual, size as usize)?;
        for (i, x) in lhs.as_chunks::<8>().0.iter().enumerate() {
            let row = i / (n / 4);
            let col = i % (n / 4);
            let j = if n == 1536 && col < 256 && (row | 7) < t {
                ((row & !7) + col / 32) * 384 + col % 32 * 8 + row % 8
            } else if n == 2048 {
                i % (n / 4) * t + i / (n / 4)
            } else {
                i
            };
            assert_eq!(x, &rhs[j * 8..j * 8 + 8], "{k}x{n} vector {i}");
        }
        if n == 1536 {
            let bytes = 4 * t * t * 4;
            let row_scores = rt.alloc(bytes as u64, true)?;
            let packed_scores = rt.alloc(bytes as u64, true)?;
            rt.begin(false)?;
            for (input, output, flag) in [(expected, row_scores, 0), (actual, packed_scores, 1)] {
                rt.dispatch(
                    "qk",
                    spv!("intel_qk16"),
                    [0; 3],
                    [t as u32, 0, flag],
                    [t.div_ceil(16) as u32, t.div_ceil(8) as u32, 4],
                    &[input, output],
                )?;
            }
            rt.finish()?;
            rt.submit()?;
            ensure!(
                rt.read(row_scores, bytes)? == rt.read(packed_scores, bytes)?,
                "packed attention mismatch"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Intel FP16 subgroups"]
fn sparse_ffn_matches_compact() -> Result<()> {
    check_sparse_ffn(Precision::Fp16)
}

#[test]
#[ignore = "requires Intel FP32 subgroups"]
fn sparse_ffn_matches_wide() -> Result<()> {
    check_sparse_ffn(Precision::Fp32)
}

fn check_sparse_ffn(precision: Precision) -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), precision)?;
    let half = precision == Precision::Fp16;
    ensure!(
        gpu.precision == precision && gpu.supports_intel_subgroups(),
        "Intel subgroups required"
    );
    ensure!(
        !half || (intel(&gpu) && gpu.subgroup_f16),
        "Intel FP16 required"
    );
    let dense = if half {
        spv!("compact")
    } else {
        spv!("wide32")
    };
    let encode = |values: Vec<f32>| {
        if half {
            let bits: Vec<u16> = values
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            bytemuck::cast_slice(&bits).to_vec()
        } else {
            bytemuck::cast_slice(&values).to_vec()
        }
    };
    let mut rt = Runtime::new(gpu)?;
    rt.start_upload()?;
    let mut upload = |len: usize, pattern: fn(usize) -> i32| {
        rt.upload(&encode(
            (0..len).map(|i| pattern(i) as f32 / 256.).collect(),
        ))
    };
    // Alternate empty 16-channel blocks with different active bits per frame.
    let up = upload(512 * 2048, |i| {
        let col = i % 2048;
        if col % 32 >= 16 && (2047 - col) % 43 == i / 2048 {
            128 + (col % 119) as i32
        } else {
            0
        }
    })?;
    let up_bias = upload(2048, |i| (i % 3) as i32 - 8)?;
    let down = upload(2048 * 512, |i| (i * 37 % 239) as i32 - 119)?;
    let down_bias = upload(512, |i| (i % 11) as i32 - 5)?;
    rt.end_upload()?;
    for t in [1u32, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 39] {
        // One-hot inputs in the layout produced by norm2. Only the last frame sets bit 2047.
        let mut input = vec![0.; t as usize * 512];
        for frame in 0..t {
            let k = t - 1 - frame;
            let offset = if half {
                (k / 4 * t + frame) * 4 + k % 4
            } else {
                frame * 512 + k
            };
            input[offset as usize] = 1.;
        }
        let mut packed = vec![0.; input.len()];
        for (i, values) in input.as_chunks::<4>().0.iter().enumerate() {
            let offset = (i % 128 * t as usize + i / 128) * 4;
            packed[offset..offset + 4].copy_from_slice(values);
        }
        let input = encode(input);
        let bytes = input.len() as u64;
        let x = rt.alloc(bytes, true)?;
        rt.write(x, 0, &input)?;
        let sparse_input = if half {
            x
        } else {
            let buf = rt.alloc(bytes, true)?;
            rt.write(buf, 0, &encode(packed))?;
            buf
        };
        let wide = rt.alloc(4 * bytes, true)?;
        let sparse_wide = rt.alloc(
            if half {
                u64::from(t.next_multiple_of(8)) * 4096
            } else {
                4 * bytes
            },
            true,
        )?;
        let expected = rt.alloc(bytes, true)?;
        let actual = rt.alloc(bytes, true)?;
        let masks = rt.alloc(2048 * u64::from(t), false)?;
        let params = [t, 0, 0];
        let up_grid = [32, t.div_ceil(8), 1];
        let down_grid = [8, t.div_ceil(8), 1];
        rt.begin(false)?;
        rt.dispatch(
            "up",
            dense,
            [128, 512, 1],
            params,
            up_grid,
            &[x, up, up_bias, wide],
        )?;
        rt.dispatch(
            "down",
            dense,
            [512, 128, 0],
            params,
            down_grid,
            &[wide, down, down_bias, expected],
        )?;
        rt.dispatch(
            "sparse_up",
            if half {
                spv!("sparse_up")
            } else {
                spv!("sparse_up32")
            },
            if half { [0; 3] } else { [128, 512, 1] },
            params,
            if half {
                [64, t.div_ceil(16), 1]
            } else {
                up_grid
            },
            &[sparse_input, up, up_bias, sparse_wide, masks],
        )?;
        rt.dispatch(
            "sparse_down",
            if half {
                spv!("sparse_down")
            } else {
                spv!("sparse_down32")
            },
            [0; 3],
            params,
            down_grid,
            &[sparse_wide, down, down_bias, actual, masks],
        )?;
        rt.finish()?;
        rt.submit()?;
        for (stage, a, b) in [("up", wide, sparse_wide), ("down", expected, actual)] {
            let lhs = rt.read(a, a.size as usize)?;
            let rhs = rt.read(b, b.size as usize)?;
            if half && stage == "up" {
                // The dense path interleaves groups of four channels over
                // time. The sparse path interleaves eight rows per channel.
                let dense = lhs.as_chunks::<2>().0;
                for (i, v) in rhs.as_chunks::<2>().0.iter().enumerate() {
                    let row = i / (2048 * 8) * 8 + i % 8;
                    let col = i / 8 % 2048;
                    if row < t as usize {
                        assert_eq!(v, &dense[(col / 4 * t as usize + row) * 4 + col % 4]);
                    } else {
                        assert_eq!(v, &[0; 2]);
                    }
                }
                continue;
            }
            if !half && stage == "up" {
                // wide32 stores rows. The sparse expansion stores channels.
                let vectors = rhs.as_chunks::<16>().0;
                for (i, v) in lhs.as_chunks::<16>().0.iter().enumerate() {
                    assert_eq!(v, &vectors[(i % 512) * t as usize + i / 512]);
                }
                continue;
            }
            let diff = lhs.iter().zip(&rhs).position(|(a, b)| a != b);
            ensure!(diff.is_none(), "{stage} T={t} mismatch at byte {diff:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA FP16 cooperative matrices"]
fn cooperative_projection_tiles() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("NVIDIA".into()), Precision::Fp16)?;
    ensure!(gpu.nvidia_coop(), "NVIDIA cooperative matrices unavailable");
    // The sum of 2048 signed products fits in 22 bits at scale 1/1024.
    // Only the final half conversion rounds, before the FP32 residual.
    let sample = |i: usize| ((i as u32).wrapping_mul(0x9e37_79b1) >> 26) as f32 / 32. - 1.;
    let bits = |len| {
        (0..len)
            .map(|i| f16::from_f32(sample(i)).to_bits())
            .collect::<Vec<_>>()
    };
    for (k, n) in [
        (560, 1536),
        (512, 1536),
        (512, 512),
        (512, 2048),
        (2048, 512),
        (512, 25056),
    ] {
        let mut rt = Runtime::new(gpu.clone())?;
        rt.start_upload()?;
        let mut x = rt.upload(bytemuck::cast_slice(&bits(171 * k)))?;
        let p = Projection {
            w: upload_weights(&mut rt, bytemuck::cast_slice(&bits(k * n)), k, n, true)?,
            b: rt.upload(bytemuck::cast_slice(&bits(n)))?,
            k: k as u32,
            n: n as u32,
            h: true,
            scale: None,
        };
        rt.end_upload()?;
        for t in [1, 5, 15, 16, 17, 33, 87, 171] {
            let linear = Linear {
                t: t as u32,
                subgroup: false,
                quant: None,
            };
            x.size = (2 * t * k) as u64;
            let y = rt.alloc((2 * t * n) as u64, true)?;
            let add = if k == 2048 { 0.125f32 + 1. / 8192. } else { 0. };
            let residual = if k == 2048 {
                let dst = rt.alloc(2 * y.size, true)?;
                rt.write(dst, 0, bytemuck::cast_slice(&vec![add; t * n]))?;
                Some(dst)
            } else {
                None
            };
            rt.begin(false)?;
            linear.run(&mut rt, "projection", x, &p, y, residual)?;
            rt.finish()?;
            rt.submit()?;
            let actual = read_float(&rt, residual.unwrap_or(y), residual.is_none())?;
            for i in 0..t {
                for j in [0, 3, 7, 8, 15, 16, 31, 32, 63, 64, n / 2, n - 2, n - 1] {
                    let dot = (0..k)
                        .map(|s| sample(i * k + s) * sample(s * n + j))
                        .sum::<f32>();
                    let v = dot + sample(j);
                    let rounded = f16::from_f32(if n == 2048 { v.max(0.) } else { v });
                    assert_eq!(
                        actual[i * n + j],
                        rounded.to_f32() + add,
                        "{t}x{k}x{n} at {i},{j}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Intel subgroups"]
fn local_softmax_preserves_scores() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), Precision::Fp32)?;
    ensure!(gpu.supports_intel_subgroups(), "Intel subgroups required");
    let mut rt = Runtime::new(gpu)?;
    for t in [1u32, 5, 32, 33, 64, 87, 96, 97, 128, 129, 160, 171, 192] {
        let data: Vec<f32> = (0..4 * t * t)
            .map(|i| (i * 37 % 257) as f32 / 8. - 16.)
            .collect();
        let bytes = bytemuck::cast_slice(&data);
        let expected = rt.alloc(bytes.len() as u64, true)?;
        let actual = rt.alloc(bytes.len() as u64, true)?;
        rt.begin(false)?;
        for (buffer, shader, count) in [
            (expected, spv!("softmax"), 0),
            (actual, spv!("soft_local"), t.div_ceil(32) * 4),
        ] {
            rt.write(buffer, 0, bytes)?;
            rt.dispatch(
                "softmax",
                shader,
                [count, 0, 0],
                [t, 0, 0],
                [4 * t, 1, 1],
                &[buffer],
            )?;
        }
        rt.finish()?;
        rt.submit()?;
        ensure!(
            rt.read(actual, bytes.len())? == rt.read(expected, bytes.len())?,
            "T={t} softmax mismatch"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA Vulkan compute"]
fn nvidia_sparse_down_matches_dense() -> Result<()> {
    for_device(|gpu| {
        if !gpu.nvidia_tiles() || gpu.subgroup != 32 || gpu.precision != Precision::Fp32 {
            return Ok(());
        }
        let mut rt = Runtime::new(gpu)?;
        let data = |n: usize| {
            (0..n)
                .map(|i| ((i * 37 % 251) as f32 - 124.) / 127.345)
                .collect::<Vec<_>>()
        };
        rt.start_upload()?;
        let w = rt.upload(bytemuck::cast_slice(&data(2048 * 512)))?;
        let b = rt.upload(bytemuck::cast_slice(&data(512)))?;
        rt.end_upload()?;
        for t in [2u32, 3, 17, 87, 171] {
            let rows = t as usize;
            let mut wide = vec![0f32; rows * 2048];
            for (i, row) in wide.as_chunks_mut::<2048>().0.iter_mut().enumerate() {
                let n = [0, 1, 15, 16, 17, 2048, 123, 0][(i / 2) % 8];
                row[0] = -0.;
                for j in (i % 2..n).step_by(2) {
                    row[2047 - (j * 379) % 2048] = (j + 1) as f32 / 2048.;
                }
                if i == 2 {
                    row[2047] = f32::from_bits(1);
                }
            }
            let pairs = t.div_ceil(2);
            let x = rt.alloc(t as u64 * 8192, true)?;
            let idx = rt.alloc(t as u64 * 6144, true)?;
            let y = rt.alloc(t as u64 * 2048, false)?;
            let expected = rt.alloc(y.size, true)?;
            let actual = rt.alloc(y.size, true)?;
            rt.write(x, 0, bytemuck::cast_slice(&wide))?;
            for dst in [expected, actual] {
                rt.write(dst, 0, bytemuck::cast_slice(&data(rows * 512)))?;
            }
            rt.begin(false)?;
            let params = [t, 0, 0];
            rt.dispatch(
                "dense",
                spv!("nv32"),
                [512, 128, 2],
                params,
                [8, t.div_ceil(8), 1],
                &[x, w, b, y, expected],
            )?;
            rt.dispatch(
                "ffn_active",
                spv!("nv_active"),
                [0; 3],
                params,
                [pairs, 1, 1],
                &[x, idx],
            )?;
            rt.dispatch(
                "ffn_down",
                spv!("nv_sparse"),
                [0; 3],
                params,
                [8, pairs, 1],
                &[x, w, b, idx, actual],
            )?;
            rt.finish()?;
            rt.submit()?;
            let raw = rt.read(idx, pairs as usize * 2052 * 4)?;
            let words = raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>();
            for (pair, list) in wide.chunks(4096).zip(words.as_chunks::<2052>().0) {
                let channels: Vec<_> = (0..2048u32)
                    .filter(|&k| {
                        pair.as_chunks::<2048>()
                            .0
                            .iter()
                            .any(|r| r[k as usize] != 0.)
                    })
                    .collect();
                assert_eq!(list[0] as usize, channels.len());
                assert_eq!(&list[4..4 + channels.len()], channels);
            }
            let dense = rt.read(expected, rows * 2048)?;
            let sparse = rt.read(actual, rows * 2048)?;
            assert_eq!(
                dense.iter().zip(&sparse).position(|(a, b)| a != b),
                None,
                "first differing byte at {t} frames"
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires Intel FP16 subgroups"]
fn intel_norm_residual_matches_separate_dispatches() -> Result<()> {
    let gpu = sensevkoice_backend::open(&Device::Named("Intel".into()), Precision::Fp16)?;
    ensure!(intel(&gpu) && gpu.subgroup_f16, "Intel FP16 required");
    let mut rt = Runtime::new(gpu)?;
    let t = 171;
    let len = t as usize * 512;
    let mut buffer = |data: &[u8]| {
        let b = rt.alloc(data.len() as u64, true)?;
        rt.write(b, 0, data)?;
        Ok::<_, anyhow::Error>(b)
    };
    let sample = |i: usize| (i.wrapping_mul(7919) % 499) as f32 / 173. - 1.;
    let x: Vec<_> = (0..len).map(sample).collect();
    let add: Vec<_> = (0..len)
        .map(|i| f16::from_f32(sample(i + 127)).to_bits())
        .collect();
    let w = buffer(bytemuck::cast_slice(&x[..512]))?;
    let bias = buffer(bytemuck::cast_slice(&x[256..768]))?;
    let residual = buffer(bytemuck::cast_slice(&add))?;
    let a = buffer(bytemuck::cast_slice(&x))?;
    let b = buffer(bytemuck::cast_slice(&x))?;
    let reference = rt.alloc(residual.size, true)?;
    let fused = rt.alloc(residual.size, true)?;
    // Exercise both the interleaved layout and the row-major INT8 input.
    for flags in [1, 0] {
        let grid = [t, 1, 1];
        let params = [t, 128, flags];
        rt.begin(false)?;
        rt.dispatch("add", spv!("add16"), [0; 3], params, grid, &[residual, a])?;
        rt.dispatch(
            "norm",
            spv!("intel_norm16"),
            [0; 3],
            params,
            grid,
            &[a, w, bias, reference],
        )?;
        rt.dispatch(
            "fused",
            spv!("intel_norm_residual16"),
            [0; 3],
            params,
            grid,
            &[b, w, bias, fused, residual],
        )?;
        rt.finish()?;
        rt.submit()?;
        for (left, right) in [(a, b), (reference, fused)] {
            let bytes = left.size as usize;
            ensure!(
                rt.read(left, bytes)? == rt.read(right, bytes)?,
                "flags {flags}"
            );
        }
    }
    Ok(())
}
