//! The GUI's own settings (where rlf lives, tool paths, build environment), kept as JSON in the
//! app's config folder, and helpers for paths and processes shared by the other modules.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The app's own copy of the workspace (in the app data folder), used when no other is found
static DEFAULT_WORKSPACE: OnceLock<PathBuf> = OnceLock::new();

pub fn set_default_workspace(dir: PathBuf) {
    let _ = DEFAULT_WORKSPACE.set(dir);
}

pub fn default_workspace() -> Option<&'static PathBuf> {
    DEFAULT_WORKSPACE.get()
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The rlf workspace folder; empty = detect it
    pub root: String,
    /// RLF_CUDA_ARCH for builds (e.g. "89"); empty = the build script's default (120)
    pub cuda_arch: String,
    /// CUDA_PATH for builds; empty = the build script's search
    pub cuda_path: String,
    /// cargo executable; empty = "cargo" on PATH
    pub cargo: String,
    /// rocketsim-viewer executable for play (ROCKETSIM_VIEWER); empty = on PATH
    pub viewer: String,
    /// Python with the wandb package; empty = "python"
    pub python: String,
    /// The setup wizard has been completed (or skipped) once
    pub setup_done: bool,
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The workspace folder: the setting, else one around the working directory or the
    /// executable (running from a checkout), else the app's own copy in the app data folder
    pub fn root(&self) -> Option<PathBuf> {
        if !self.root.is_empty() {
            return Some(PathBuf::from(&self.root));
        }
        let starts = [std::env::current_dir().ok(), std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf))];
        starts
            .into_iter()
            .flatten()
            .find_map(|start| start.ancestors().find(|d| is_root(d)).map(Path::to_path_buf))
            .or_else(|| default_workspace().filter(|d| is_root(d)).cloned())
    }

    pub fn require_root(&self) -> Result<PathBuf, String> {
        self.root().filter(|r| is_root(r)).ok_or_else(|| "the rlf folder is not set or not valid: choose it in Settings".to_string())
    }

    pub fn cargo(&self) -> String {
        if self.cargo.is_empty() { "cargo".into() } else { self.cargo.clone() }
    }

    pub fn python(&self) -> String {
        if self.python.is_empty() { "python".into() } else { self.python.clone() }
    }

    /// The rocketsim-viewer executable: the setting (a path, or a name looked up like `which`),
    /// else ROCKETSIM_VIEWER from the environment, else `rocketsim-viewer` on PATH or in
    /// ~/.cargo/bin, where the Setup page installs it
    pub fn viewer(&self) -> Option<PathBuf> {
        if !self.viewer.is_empty() {
            return Some(which_program(&self.viewer));
        }
        std::env::var_os("ROCKETSIM_VIEWER").filter(|v| !v.is_empty()).map(PathBuf::from).or_else(|| which("rocketsim-viewer"))
    }

    /// Environment for builds and the apps
    pub fn env(&self) -> Vec<(String, String)> {
        let mut env = Vec::new();
        if !self.cuda_arch.is_empty() {
            env.push(("RLF_CUDA_ARCH".into(), self.cuda_arch.clone()));
        }
        if !self.cuda_path.is_empty() {
            env.push(("CUDA_PATH".into(), self.cuda_path.clone()));
        }
        // Always pass the full path: play looks only on PATH, which for an app started from the
        // Start menu usually lacks ~/.cargo/bin
        if let Some(viewer) = self.viewer() {
            env.push(("ROCKETSIM_VIEWER".into(), viewer.to_string_lossy().into_owned()));
        }
        env
    }
}

/// An rlf workspace: a Cargo workspace with the env crate and the train app
pub fn is_root(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("crates").join("env").is_dir() && dir.join("apps").join("train").is_dir()
}

/// A built app in target/release
pub fn binary(root: &Path, name: &str) -> PathBuf {
    root.join("target").join("release").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// `name` found on PATH (with the platform's executable suffix), or in ~/.cargo/bin
pub fn which(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(|h| PathBuf::from(h).join(".cargo").join("bin"));
    std::env::split_paths(&path).chain(home).map(|d| d.join(&file)).find(|p| p.is_file())
}

/// A program setting as a path: a bare name is looked up like `which` (so ~/.cargo/bin works
/// even when the GUI was started without it on PATH), a path is taken as is
pub fn which_program(program: &str) -> PathBuf {
    if program.contains(['/', '\\']) { PathBuf::from(program) } else { which(program).unwrap_or_else(|| PathBuf::from(program)) }
}

/// A command that opens no console window on Windows
pub fn command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Runs a short command and returns its trimmed stdout (or why it failed)
pub fn output(program: &str, args: &[&str]) -> Result<String, String> {
    let out = command(program).args(args).output().map_err(|e| format!("could not run {program}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(if err.is_empty() { format!("{program} exited with {}", out.status) } else { err })
    }
}

/// Seconds since the Unix epoch of a file's modification, if known
pub fn modified(path: &Path) -> Option<f64> {
    let t = std::fs::metadata(path).ok()?.modified().ok()?;
    t.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs_f64())
}

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `path` relative to `root` with forward slashes when it is inside it, else as given
pub fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

/// A path the front end gave: relative ones are inside the workspace
pub fn resolve(root: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() { p.to_path_buf() } else { root.join(p) }
}
