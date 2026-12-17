use super::*;
use w::naga::{front::wgsl, valid::*};

fn validate(name: &str, source: &str) {
    let module =
        wgsl::parse_str(source).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
}

#[test]
fn wgsl_files() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/fast");
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "wgsl") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let body = if name == "av_nv.wgsl" {
            nvidia_av(256)
        } else {
            std::fs::read_to_string(&path).unwrap()
        };
        match name {
            "pack.wgsl" => validate(name, &body),
            "quant.wgsl" => validate(name, &format!("enable f16; const K4=128u;\n{body}")),
            _ => {
                for half in [false, true] {
                    validate(name, &format!("{}{body}", prefix(half)));
                }
            }
        }
    }
}

#[test]
fn generated_projections() {
    use matmul::Tile::*;
    for (k, n) in [(512, 2048), (2048, 512), (512, 1536)] {
        let relu = n == 2048;
        validate("dot8", &dot8::shader(k, n, relu));
        validate("ffn", &ffn::shader(k, n, relu));
        validate("nv_gemm", &nv_gemm::shader(k, n, relu));
        for tile in [M32K8, M16K16, M8K32] {
            for half in [false, true] {
                validate("matmul", &tile.shader(k, n, half, relu));
            }
        }
    }
    validate("dot8 initial", &dot8::shader(560, 1536, false));
    validate("residual", &nv_gemm::down_residual());
}
