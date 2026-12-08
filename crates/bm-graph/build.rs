use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=build.rs");

    // Copy libdeflate.a to a uniquely named static archive inside OUT_DIR so macOS ld cannot
    // prefer libdeflate.dylib over libdeflate.a (guarantees zero /opt/homebrew dylibs in otool -L).
    let deflate_candidates = [
        "/opt/homebrew/opt/libdeflate/lib/libdeflate.a",
        "/opt/homebrew/lib/libdeflate.a",
        "/usr/local/opt/libdeflate/lib/libdeflate.a",
        "/usr/local/lib/libdeflate.a",
        "/usr/lib/x86_64-linux-gnu/libdeflate.a",
        "/usr/lib/aarch64-linux-gnu/libdeflate.a",
        "/usr/lib64/libdeflate.a",
        "/usr/lib/libdeflate.a",
    ];
    let mut linked_static = false;
    for cand in &deflate_candidates {
        if Path::new(cand).exists() {
            let dst = out_dir.join("libdeflate_static.a");
            let _ = fs::remove_file(&dst);
            fs::write(&dst, fs::read(cand).expect("failed to read libdeflate.a")).expect("failed to write libdeflate_static.a");
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=static=deflate_static");
            linked_static = true;
            break;
        }
    }
    if !linked_static {
        if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            println!("cargo:rustc-link-search=native=/opt/homebrew/lib");
        }
        println!("cargo:rustc-link-lib=static=deflate");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let gpu_dir = PathBuf::from("gpu");
        let files = ["gpu_part.mm", "gpu_count.mm", "gpu_bridge.mm"];
        for f in &files {
            println!("cargo:rerun-if-changed=gpu/{}", f);
        }
        for f in ["gpu_part.h", "gpu_count.h", "gpu_mem.h"] {
            println!("cargo:rerun-if-changed=gpu/{}", f);
        }
        let mut objs = Vec::new();
        for f in &files {
            let src = gpu_dir.join(f);
            let obj = out_dir.join(f.replace(".mm", ".o"));
            let status = Command::new("clang++")
                .args([
                    "-O3",
                    "-std=c++20",
                    "-fobjc-arc",
                    "-Wno-unused-function",
                    "-I",
                    gpu_dir.to_str().unwrap(),
                    "-c",
                    src.to_str().unwrap(),
                    "-o",
                    obj.to_str().unwrap(),
                ])
                .status()
                .expect("failed to invoke clang++");
            assert!(status.success(), "clang++ failed compiling {}", f);
            objs.push(obj);
        }
        let lib = out_dir.join("libbm_gpu.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib);
        for o in &objs {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to invoke ar");
        assert!(status.success(), "ar failed building libbm_gpu.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=bm_gpu");
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
