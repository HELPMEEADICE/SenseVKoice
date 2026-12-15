fn main() {
    // MinGW's section GC discards linkme registrations required by CubeCL's
    // pliron type interfaces. Keep them in this package's examples and tests.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
    {
        println!("cargo:rustc-link-arg=-Wl,--no-gc-sections");
    }
}
