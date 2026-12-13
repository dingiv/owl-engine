fn main() {
    println!("cargo:rerun-if-changed=src/layers/qwen4/moe/cpu_avx2.c");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        let mut b = cc::Build::new();
        b.file("src/layers/qwen4/moe/cpu_avx2.c")
            .flag_if_supported("-mavx2")
            .flag_if_supported("-mfma")
            .flag_if_supported("-mf16c")
            .flag_if_supported("-O3")
            .flag_if_supported("-funroll-loops")
            .flag_if_supported("-fno-tree-slp-vectorize")
            .flag_if_supported("-mtune=znver3")
            .warnings(false);
        b.compile("owl_cpu_avx2");
    }
}
