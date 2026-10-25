//! Compiles kernels/*.cu into one fatbin (native SASS + PTX for newer GPUs) embedded by lib.rs.
//!
//! Env overrides: CUDA_PATH (toolkit), RLF_CUDA_ARCH (compute capability, default 120 = RTX 50xx),
//! RLF_CCBIN (folder with the host compiler, cl.exe on Windows), RLF_CUDA_PTXAS_VERBOSE=1
//! (register/shared-memory/spill diagnostics; visible with cargo build -vv).
//!
//! Owns native linkage: the toolkit's static cuda.lib driver loader on Windows, libcuda.so on Linux.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        return PathBuf::from(p);
    }
    // A shell started before the toolkit install has no CUDA_PATH: take the newest default install
    let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(root)
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.join("bin").join("nvcc.exe").exists()).collect())
        .unwrap_or_default();
    versions.sort();
    versions.pop().or_else(|| Some(PathBuf::from("/usr/local/cuda")).filter(|p| p.exists())).expect("CUDA toolkit not found: set CUDA_PATH")
}

/// Newest MSVC x64 host compiler folder (Windows only)
fn find_ccbin() -> Option<PathBuf> {
    if let Ok(p) = env::var("RLF_CCBIN") {
        return Some(PathBuf::from(p));
    }
    if !cfg!(windows) {
        return None;
    }
    let mut found = Vec::new();
    for year in ["2022", "2019"] {
        for edition in ["Enterprise", "Professional", "Community", "BuildTools"] {
            for pf in [r"C:\Program Files", r"C:\Program Files (x86)"] {
                let msvc = Path::new(pf).join("Microsoft Visual Studio").join(year).join(edition).join(r"VC\Tools\MSVC");
                if let Ok(dir) = std::fs::read_dir(&msvc) {
                    for e in dir.filter_map(|e| e.ok()) {
                        let bin = e.path().join(r"bin\Hostx64\x64");
                        if bin.join("cl.exe").exists() {
                            found.push(bin);
                        }
                    }
                }
            }
        }
    }
    found.sort();
    found.pop()
}

fn main() {
    let cuda = find_cuda();
    let nvcc = cuda.join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    let arch = env::var("RLF_CUDA_ARCH").unwrap_or_else(|_| "120".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("nn.fatbin");
    let src = Path::new("kernels").join("nn.cu");

    let mut cmd = Command::new(&nvcc);
    cmd.arg("--fatbin")
        .arg("-O3")
        // Precise math: IEEE division/sqrt, denormals kept. FMA contraction stays on (one rounding);
        // kernels that must match the CPU bit for bit use explicit _rn intrinsics.
        .args(["-prec-div=true", "-prec-sqrt=true", "-ftz=false"])
        .arg(format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
        .arg(format!("-gencode=arch=compute_{arch},code=compute_{arch}"))
        .arg(&src)
        .arg("-o")
        .arg(&out);
    if env::var("RLF_CUDA_PTXAS_VERBOSE").as_deref() == Ok("1") {
        cmd.args(["-Xptxas", "-v"]);
    }
    if let Some(ccbin) = find_ccbin() {
        cmd.arg("-ccbin").arg(ccbin);
    }
    let status = cmd.status().unwrap_or_else(|e| panic!("could not run {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed to compile {}", src.display());

    let lib = if cfg!(windows) { cuda.join("lib").join("x64") } else { cuda.join("lib64") };
    println!("cargo:rustc-link-search=native={}", lib.display());
    // Recent Windows toolkits ship cuda.lib as a static driver loader, not a DLL import library.
    let kind = if cfg!(windows) { "static" } else { "dylib" };
    println!("cargo:rustc-link-lib={kind}=cuda");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=RLF_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=RLF_CCBIN");
    println!("cargo:rerun-if-env-changed=RLF_CUDA_PTXAS_VERBOSE");
}
