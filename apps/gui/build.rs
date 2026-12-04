//! Packs the rlf workspace (the crates, the apps the GUI drives, configs) into the executable, so
//! the installed app can put a copy in the user's app data folder and build it there. The GUI
//! itself is left out: it is the program carrying the copy.

use std::path::{Path, PathBuf};

/// What a fresh workspace gets: files, then folders taken whole
const FILES: &[&str] = &["Cargo.toml", "Cargo.lock", "README.md", ".gitignore", ".cargo/config.toml"];
const DIRS: &[&str] = &["crates", "configs", "apps/train", "apps/play", "apps/eval", "apps/bench", "apps/bot"];
/// Never packed: build output and local data
const SKIP: &[&str] = &["target", "node_modules", "dist", "gen", "checkpoints", "collision_meshes", ".git"];

fn collect(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(root.join(dir)) else { return };
    let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name();
        let rel = dir.join(&name);
        if e.path().is_dir() {
            if !SKIP.contains(&name.to_string_lossy().as_ref()) {
                collect(root, &rel, out);
            }
        } else if name != ".DS_Store" && name != "Thumbs.db" {
            out.push(rel);
        }
    }
}

/// The archive: file count, then per file its path (forward slashes) and bytes, lengths as u64 LE
fn pack_workspace() {
    let root = Path::new("../..");
    let mut files: Vec<PathBuf> = FILES.iter().map(PathBuf::from).filter(|f| root.join(f).is_file()).collect();
    for d in DIRS {
        collect(root, Path::new(d), &mut files);
        println!("cargo:rerun-if-changed=../../{d}");
    }
    for f in FILES {
        println!("cargo:rerun-if-changed=../../{f}");
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(files.len() as u64).to_le_bytes());
    for f in &files {
        let path = f.to_string_lossy().replace('\\', "/");
        let data = std::fs::read(root.join(f)).expect("read workspace file");
        out.extend_from_slice(&(path.len() as u64).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&data);
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("workspace.bin");
    std::fs::write(dest, out).expect("write workspace archive");
}

fn main() {
    pack_workspace();
    // `tauri::generate_context!` embeds the built front end and fails without it. A placeholder
    // keeps `cargo build --workspace` / `cargo test --workspace` working before `npm run build`.
    let dist = Path::new("ui/dist");
    if !dist.join("index.html").exists() {
        std::fs::create_dir_all(dist).expect("create ui/dist");
        std::fs::write(dist.join("index.html"), "<!doctype html><p>The front end is not built yet: run <code>npm install</code> and <code>npm run build</code> in apps/gui/ui.</p>").expect("write placeholder");
    }
    tauri_build::build()
}
