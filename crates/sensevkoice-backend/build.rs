fn main() {
    // MinGW section GC drops pliron/linkme interface registrations needed by CubeCL.
    // This applies to local examples and tests. Downstream binaries need the same flag.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
    {
        println!("cargo::rustc-link-arg=-Wl,--no-gc-sections");
    }
}
