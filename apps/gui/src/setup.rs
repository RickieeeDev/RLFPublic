//! What training needs on this machine, checked one by one for the setup wizard: the workspace,
//! Rust, the host compiler and CUDA toolkit the GPU kernels are built with, the GPU itself (and
//! the architecture to build for), collision meshes, the viewer, wandb, and the built apps.

use crate::settings::{self, Settings};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Serialize)]
pub struct Check {
    pub id: &'static str,
    pub title: &'static str,
    /// ok, warn (works, but worth fixing), fail (blocks training), info (optional)
    pub status: &'static str,
    pub detail: String,
    /// A fix the wizard offers: pick-root, install-files, update-files, install-rust,
    /// install-msvc, install-cuda, pick-meshes, install-viewer, install-wandb, build, set-arch
    pub action: Option<&'static str>,
    /// The value for the action (e.g. the architecture to set)
    pub value: Option<String>,
}

fn check(id: &'static str, title: &'static str, status: &'static str, detail: impl Into<String>) -> Check {
    Check { id, title, status, detail: detail.into(), action: None, value: None }
}

impl Check {
    fn fix(mut self, action: &'static str, value: Option<String>) -> Self {
        self.action = Some(action);
        self.value = value;
        self
    }
}

/// The CUDA toolkit the build script will use (same search order)
fn find_cuda(s: &Settings) -> Option<PathBuf> {
    if !s.cuda_path.is_empty() {
        return Some(PathBuf::from(&s.cuda_path));
    }
    if let Some(p) = std::env::var_os("CUDA_PATH") {
        return Some(PathBuf::from(p));
    }
    let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    let mut versions: Vec<PathBuf> =
        std::fs::read_dir(root).map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.join("bin").join("nvcc.exe").exists()).collect()).unwrap_or_default();
    versions.sort();
    versions.pop().or_else(|| Some(PathBuf::from("/usr/local/cuda")).filter(|p| p.exists()))
}

/// The MSVC host compiler the build script will use (Windows)
fn find_ccbin() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RLF_CCBIN") {
        return Some(PathBuf::from(p));
    }
    let mut found = Vec::new();
    for year in ["2022", "2019"] {
        for edition in ["Enterprise", "Professional", "Community", "BuildTools"] {
            for pf in [r"C:\Program Files", r"C:\Program Files (x86)"] {
                let msvc = Path::new(pf).join("Microsoft Visual Studio").join(year).join(edition).join(r"VC\Tools\MSVC");
                if let Ok(dir) = std::fs::read_dir(&msvc) {
                    found.extend(dir.filter_map(|e| e.ok()).map(|e| e.path().join(r"bin\Hostx64\x64")).filter(|b| b.join("cl.exe").exists()));
                }
            }
        }
    }
    found.sort();
    found.pop()
}

/// "rustc 1.95.0 (...)" -> (1, 95)
fn rust_version(text: &str) -> Option<(u32, u32)> {
    let v = text.split_whitespace().nth(1)?;
    let mut parts = v.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

fn count_files(dir: &Path) -> usize {
    std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok()).count()).unwrap_or(0)
}

pub fn checks(s: &Settings) -> Vec<Check> {
    let mut out = Vec::new();
    let root = s.root().filter(|r| settings::is_root(r));
    let own = settings::default_workspace();
    let winget = cfg!(windows) && settings::which("winget").is_some();
    out.push(match &root {
        Some(r) if Some(r) == own => {
            let st = crate::workspace::status(r);
            if st.update_available {
                let edited = if st.edited.is_empty() { String::new() } else { format!(" Your {} edited files are kept.", st.edited.len()) };
                check("root", "rlf files", "warn", format!("{}: this app has a newer version of the files.{edited}", r.display())).fix("update-files", None)
            } else {
                check("root", "rlf files", "ok", r.display().to_string())
            }
        }
        Some(r) => check("root", "rlf files", "ok", r.display().to_string()),
        None if !s.root.is_empty() => check("root", "rlf files", "fail", format!("{} is not the rlf workspace (it needs Cargo.toml, crates/ and apps/)", s.root)).fix("pick-root", None),
        None => check("root", "rlf files", "fail", format!("Not installed yet. They go to {}.", own.map_or("the app data folder".into(), |d| d.display().to_string()))).fix("install-files", None),
    });

    let cargo = settings::which_program(&s.cargo());
    out.push(match settings::output(&cargo.to_string_lossy(), &["-V"]) {
        Ok(v) => match rust_version(&v) {
            Some((1, minor)) if minor < 95 => check("rust", "Rust", "fail", format!("{v}: rlf needs 1.95 or newer (rustup update)")),
            _ => check("rust", "Rust", "ok", v),
        },
        Err(_) => {
            let c = check("rust", "Rust", "fail", "Not installed. Rust compiles the training code on this machine.");
            if cfg!(windows) { c.fix("install-rust", None) } else { check("rust", "Rust", "fail", "Not installed. Install it from rustup.rs (or set the cargo path in Settings).") }
        }
    });

    if cfg!(windows) {
        out.push(match find_ccbin() {
            Some(p) => check("msvc", "C++ host compiler", "ok", p.display().to_string()),
            None if winget => check("msvc", "C++ host compiler", "fail", "Not found. The CUDA compiler needs the Visual Studio 2022 C++ Build Tools (a few GB).").fix("install-msvc", None),
            None => check("msvc", "C++ host compiler", "fail", "No MSVC x64 compiler (cl.exe) found in Visual Studio 2019/2022. Install the \"Desktop development with C++\" workload, or set RLF_CCBIN."),
        });
    }

    out.push(match find_cuda(s) {
        Some(p) => {
            let nvcc = p.join("bin").join(format!("nvcc{}", std::env::consts::EXE_SUFFIX));
            match settings::output(&nvcc.to_string_lossy(), &["--version"]) {
                Ok(v) => {
                    let release = v.lines().find(|l| l.contains("release")).map_or(v.clone(), |l| l.trim().to_string());
                    check("cuda", "CUDA toolkit", "ok", format!("{release} ({})", p.display()))
                }
                Err(_) => check("cuda", "CUDA toolkit", "fail", format!("{} has no working nvcc", p.display())),
            }
        }
        None if winget => check("cuda", "CUDA toolkit", "fail", "Not found. Training compiles its GPU kernels with it (a few GB).").fix("install-cuda", None),
        None => check("cuda", "CUDA toolkit", "fail", "Not found. Install the CUDA toolkit (12.x), or set its folder in Settings."),
    });

    let current = if s.cuda_arch.is_empty() { std::env::var("RLF_CUDA_ARCH").unwrap_or_else(|_| "120".into()) } else { s.cuda_arch.clone() };
    out.push(match settings::output("nvidia-smi", &["--query-gpu=name,compute_cap", "--format=csv,noheader"]) {
        Ok(v) => {
            let first = v.lines().next().unwrap_or_default();
            let (name, cap) = first.rsplit_once(',').map_or((first, ""), |(n, c)| (n.trim(), c.trim()));
            let arch = cap.replace('.', "");
            if arch.is_empty() {
                check("gpu", "GPU", "warn", format!("{name}: compute capability unknown, building for {current}"))
            } else if arch == current {
                check("gpu", "GPU", "ok", format!("{name}, compute capability {cap}: kernels are built for {arch}"))
            } else {
                check("gpu", "GPU", "warn", format!("{name} has compute capability {cap}, but the kernels are built for {current}")).fix("set-arch", Some(arch))
            }
        }
        Err(_) => check("gpu", "GPU", "fail", "nvidia-smi found no NVIDIA GPU (training needs CUDA; play needs none)"),
    });

    if let Some(root) = &root {
        let meshes = root.join("collision_meshes");
        let soccar = count_files(&meshes.join("soccar"));
        let others: Vec<&str> = ["hoops", "dropshot"].into_iter().filter(|m| count_files(&meshes.join(m)) > 0).collect();
        out.push(if soccar == 0 {
            check("meshes", "Collision meshes", "fail", "None yet. They are dumped from your own Rocket League install with a mesh dumper; choose the folder that has soccar/ (and hoops/, dropshot/) in it.").fix("pick-meshes", None)
        } else if others.len() < 2 {
            check("meshes", "Collision meshes", "warn", format!("soccar ({soccar} files){}; hoops / dropshot missing, so those modes can't train", others.iter().map(|m| format!(", {m}")).collect::<String>())).fix("pick-meshes", None)
        } else {
            check("meshes", "Collision meshes", "ok", format!("soccar ({soccar} files), hoops, dropshot"))
        });
    }

    let viewer = if s.viewer.is_empty() { std::env::var_os("ROCKETSIM_VIEWER").map(PathBuf::from).or_else(|| settings::which("rocketsim-viewer")) } else { Some(PathBuf::from(&s.viewer)) };
    out.push(match viewer.filter(|p| p.is_file()) {
        Some(p) => check("viewer", "RocketSim viewer", "ok", p.display().to_string()),
        None => check("viewer", "RocketSim viewer", "warn", "Not installed: needed to watch a policy (Play).").fix("install-viewer", None),
    });

    let python = settings::which_program(&s.python());
    out.push(match settings::output(&python.to_string_lossy(), &["-c", "import wandb; print(wandb.__version__)"]) {
        Ok(v) => check("wandb", "Weights & Biases", "ok", format!("wandb {v} ({})", python.display())),
        Err(_) if settings::output(&python.to_string_lossy(), &["-V"]).is_err() => check("wandb", "Weights & Biases", "info", "Optional. No Python found; set its path in Settings to log runs to wandb."),
        Err(_) => check("wandb", "Weights & Biases", "info", "Optional. The wandb package is not installed.").fix("install-wandb", None),
    });

    if let Some(root) = &root {
        let bins = binaries(root);
        let missing: Vec<&str> = bins.iter().filter(|b| b.modified.is_none() && b.app != "bot").map(|b| b.app).collect();
        let stale: Vec<&str> = bins.iter().filter(|b| b.outdated && b.app != "bot").map(|b| b.app).collect();
        out.push(if !missing.is_empty() {
            check("build", "Apps", "fail", format!("Not built yet: {}", missing.join(", "))).fix("build", None)
        } else if !stale.is_empty() {
            check("build", "Apps", "warn", format!("Older than the source: {}", stale.join(", "))).fix("build", None)
        } else {
            check("build", "Apps", "ok", "train, play, eval and bench are built and up to date")
        });
    }
    out
}

/// Copies the soccar, hoops and dropshot mesh folders from `from` (or `from` itself if it is one
/// of them) into the workspace's collision_meshes. Returns the number of files copied.
pub fn import_meshes(root: &Path, from: &Path) -> Result<usize, String> {
    let dest = root.join("collision_meshes");
    let mut sources: Vec<(PathBuf, &str)> = ["soccar", "hoops", "dropshot"].into_iter().map(|m| (from.join(m), m)).filter(|(p, _)| p.is_dir()).collect();
    if sources.is_empty() {
        let name = from.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        match ["soccar", "hoops", "dropshot"].into_iter().find(|m| *m == name) {
            Some(m) => sources.push((from.to_path_buf(), m)),
            None => return Err(format!("{} has no soccar, hoops or dropshot folder", from.display())),
        }
    }
    let mut n = 0;
    for (src, mode) in sources {
        let to = dest.join(mode);
        std::fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
        for e in std::fs::read_dir(&src).map_err(|e| e.to_string())?.filter_map(|e| e.ok()).filter(|e| e.path().is_file()) {
            std::fs::copy(e.path(), to.join(e.file_name())).map_err(|err| format!("{}: {err}", e.path().display()))?;
            n += 1;
        }
    }
    Ok(n)
}

#[derive(Serialize)]
pub struct Binary {
    pub app: &'static str,
    pub path: String,
    pub modified: Option<f64>,
    /// A source file of the workspace is newer than the build
    pub outdated: bool,
}

/// Newest modification time of the source files under `dir` (skipping build output)
fn newest_source(dir: &Path, newest: &mut f64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        let name = e.file_name();
        if p.is_dir() {
            if !matches!(name.to_str(), Some("target" | "node_modules" | "dist" | "ui" | "gen" | "tests" | "benches")) {
                newest_source(&p, newest);
            }
        } else if p.extension().is_some_and(|x| x == "rs" || x == "cu" || x == "cuh" || x == "py") || name == "Cargo.toml" {
            if let Some(t) = settings::modified(&p) {
                *newest = newest.max(t);
            }
        }
    }
}

pub fn binaries(root: &Path) -> Vec<Binary> {
    let mut crates = 0.0;
    newest_source(&root.join("crates"), &mut crates);
    for f in ["Cargo.toml", "Cargo.lock"] {
        crates = crates.max(settings::modified(&root.join(f)).unwrap_or(0.0));
    }
    crate::jobs::APPS
        .iter()
        .map(|&app| {
            let path = settings::binary(root, if app == "bot" { "rlf-bot" } else { app });
            let modified = settings::modified(&path);
            let mut src = crates;
            newest_source(&root.join("apps").join(app), &mut src);
            Binary { app, path: path.to_string_lossy().into_owned(), modified, outdated: modified.is_some_and(|m| m < src) }
        })
        .collect()
}

#[derive(Serialize)]
pub struct EvalReport {
    pub path: String,
    pub run: String,
    pub modified: Option<f64>,
    pub report: Option<serde_json::Value>,
    pub error: Option<String>,
}

/// Eval reports in the runs' `evals` folders, newest first
pub fn evals(root: &Path) -> Vec<EvalReport> {
    let mut out = Vec::new();
    for dir in crate::runs::discover(root) {
        let Ok(rd) = std::fs::read_dir(dir.join("evals")) else { continue };
        for p in rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")) {
            let parsed = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| toml::from_str::<toml::Table>(&t).map_err(|e| e.to_string()));
            let (report, error) = match parsed {
                Ok(t) => (serde_json::to_value(t).ok(), None),
                Err(e) => (None, Some(e)),
            };
            out.push(EvalReport { path: settings::relative(root, &p), run: settings::relative(root, &dir), modified: settings::modified(&p), report, error });
        }
    }
    out.sort_by(|a, b| b.modified.partial_cmp(&a.modified).unwrap_or(std::cmp::Ordering::Equal));
    out
}
