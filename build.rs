fn main() {
    // MinGW ld can discard linkme's distributed registration tables in pliron.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
    {
        println!("cargo:rustc-link-arg=-Wl,--no-gc-sections");
    }
}
