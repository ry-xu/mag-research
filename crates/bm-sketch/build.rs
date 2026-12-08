fn main() {
    // Link static libdeflate.a directly so macOS ld never pulls libdeflate.0.dylib!
    // Portable bundle: on Linux link the distro's static libdeflate (Debian/Ubuntu: apt-get install libdeflate-dev).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=/opt/homebrew/lib/libdeflate.a");
    } else {
        for dir in ["/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/local/lib", "/usr/lib64", "/usr/lib"] {
            if std::path::Path::new(dir).join("libdeflate.a").exists() {
                println!("cargo:rustc-link-search=native={}", dir);
                break;
            }
        }
        println!("cargo:rustc-link-lib=static=deflate");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
