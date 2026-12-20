//! With the `cuda` feature, compiles every `cuda/*.cu` to PTX and writes
//! `$OUT_DIR/ptx.rs`, one `&str` constant per file (`routing.cu` ->
//! `ROUTING`). Without it there is nothing to build.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=cuda");
    #[cfg(feature = "cuda")]
    {
        let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
        let ptx = cudaforge::KernelBuilder::new()
            .source_dir("cuda")
            .arg("-std=c++17")
            .arg("-O3")
            // llama.cpp's flash-attention headers use device lambdas
            .arg("--extended-lambda")
            .build_ptx()
            .expect("compiling the CUDA kernels in cuda/ (is nvcc on PATH?)");
        ptx.write(out.join("ptx.rs"))
            .expect("writing the PTX bindings");
    }
}
