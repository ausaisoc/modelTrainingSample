use std::{env, path::PathBuf};
fn main() {
    let install = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.build/install");
    let lib = install.join("lib");
    println!("cargo:rerun-if-changed=bridge.cpp");
    println!("cargo:rerun-if-changed={}", lib.join("libmlx.a").display());
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .include(install.join("include"))
        .flag("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-copy")
        .file("bridge.cpp")
        .compile("bridge");
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in ["mlx", "jaccl"] {
        println!("cargo:rustc-link-lib=static={name}");
    }
    for name in ["Metal", "Foundation", "QuartzCore", "IOKit", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={name}");
    }
}
