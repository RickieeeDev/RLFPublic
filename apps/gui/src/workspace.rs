//! The rlf workspace that ships inside this executable (packed by build.rs), and its copy in the
//! user's app data folder (`%APPDATA%\rlf` on Windows), where it is built and trained.
//!
//! A manifest next to the copy records each file's hash as installed. Updating to a newer app
//! replaces only the files the user hasn't changed; edited files are kept and reported.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

static ARCHIVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/workspace.bin"));
const MANIFEST: &str = ".rlf-manifest.json";

/// 64-bit FNV-1a: stable across builds and platforms, enough to tell file versions apart
fn hash(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn read_u64(data: &[u8], at: &mut usize) -> usize {
    let v = u64::from_le_bytes(data[*at..*at + 8].try_into().expect("8 bytes"));
    *at += 8;
    v as usize
}

/// The packed files: (path with forward slashes, contents)
pub fn bundled() -> Vec<(&'static str, &'static [u8])> {
    let mut at = 0;
    let n = read_u64(ARCHIVE, &mut at);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = read_u64(ARCHIVE, &mut at);
        let path = std::str::from_utf8(&ARCHIVE[at..at + len]).expect("utf-8 path");
        at += len;
        let len = read_u64(ARCHIVE, &mut at);
        out.push((path, &ARCHIVE[at..at + len]));
        at += len;
    }
    out
}

/// Identifies this executable's version of the files
pub fn bundle_id() -> String {
    hash(ARCHIVE)
}

#[derive(Serialize, Deserialize, Default)]
struct Manifest {
    bundle: String,
    app_version: String,
    /// Path -> hash of the file as this app last wrote it
    files: BTreeMap<String, String>,
}

fn load_manifest(dir: &Path) -> Option<Manifest> {
    serde_json::from_str(&std::fs::read_to_string(dir.join(MANIFEST)).ok()?).ok()
}

fn save_manifest(dir: &Path, m: &Manifest) -> Result<(), String> {
    std::fs::write(dir.join(MANIFEST), serde_json::to_string_pretty(m).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn target(dir: &Path, rel: &str) -> PathBuf {
    rel.split('/').fold(dir.to_path_buf(), |p, part| p.join(part))
}

fn write_file(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Serialize, Default)]
pub struct UpdateReport {
    /// Files written (new or replaced)
    pub written: Vec<String>,
    /// Files the user changed, so kept as they are although this app has a newer version
    pub kept: Vec<String>,
}

/// Puts the packed files into `dir`, or brings an earlier copy up to date. A file is replaced
/// only when it is still exactly as this app installed it; files the user edited are kept.
pub fn install(dir: &Path) -> Result<UpdateReport, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let old = load_manifest(dir).unwrap_or_default();
    let mut manifest = Manifest { bundle: bundle_id(), app_version: env!("CARGO_PKG_VERSION").into(), files: BTreeMap::new() };
    let mut report = UpdateReport::default();
    for (rel, data) in bundled() {
        let path = target(dir, rel);
        let new = hash(data);
        let current = std::fs::read(&path).ok().map(|d| hash(&d));
        match current {
            None => {
                write_file(&path, data)?;
                report.written.push(rel.into());
                manifest.files.insert(rel.into(), new);
            }
            Some(cur) if cur == new => {
                manifest.files.insert(rel.into(), new);
            }
            Some(cur) if old.files.get(rel) == Some(&cur) => {
                // Untouched since this app last wrote it
                write_file(&path, data)?;
                report.written.push(rel.into());
                manifest.files.insert(rel.into(), new);
            }
            Some(_) => {
                report.kept.push(rel.into());
                // Keep the hash of what was installed, so the file still counts as edited
                if let Some(h) = old.files.get(rel) {
                    manifest.files.insert(rel.into(), h.clone());
                }
            }
        }
    }
    save_manifest(dir, &manifest)?;
    Ok(report)
}

#[derive(Serialize)]
pub struct Status {
    /// Where the app keeps its copy
    pub dir: String,
    pub installed: bool,
    /// The copy is from another version of this app
    pub update_available: bool,
    /// Files the user changed since they were installed
    pub edited: Vec<String>,
}

pub fn status(dir: &Path) -> Status {
    let manifest = load_manifest(dir);
    let edited = manifest
        .as_ref()
        .map(|m| m.files.iter().filter(|(rel, h)| std::fs::read(target(dir, rel)).ok().is_some_and(|d| &hash(&d) != *h)).map(|(rel, _)| rel.clone()).collect())
        .unwrap_or_default();
    Status {
        dir: dir.to_string_lossy().into_owned(),
        installed: crate::settings::is_root(dir),
        update_available: manifest.as_ref().is_some_and(|m| m.bundle != bundle_id()),
        edited,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_the_workspace_without_the_gui() {
        let files = bundled();
        let names: Vec<&str> = files.iter().map(|f| f.0).collect();
        for want in ["Cargo.toml", "crates/env/src/reward.rs", "apps/train/src/main.rs", "configs/soccar_1v1.toml"] {
            assert!(names.contains(&want), "{want} missing");
        }
        assert!(!names.iter().any(|n| n.starts_with("apps/gui") || n.contains("/target/") || n.starts_with("checkpoints")));
    }

    #[test]
    fn update_replaces_untouched_files_and_keeps_edits() {
        let dir = std::env::temp_dir().join(format!("rlf-ws-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = install(&dir).unwrap();
        assert_eq!(first.written.len(), bundled().len());
        assert!(crate::settings::is_root(&dir));

        // Pretend an older app installed these: one file untouched since, one edited by the user
        let mut m = load_manifest(&dir).unwrap();
        m.bundle = "older".into();
        std::fs::write(dir.join("README.md"), "old readme").unwrap();
        m.files.insert("README.md".into(), hash(b"old readme"));
        std::fs::write(dir.join("Cargo.toml"), "edited").unwrap();
        m.files.insert("Cargo.toml".into(), hash(b"as installed earlier"));
        save_manifest(&dir, &m).unwrap();
        assert!(status(&dir).update_available);
        assert_eq!(status(&dir).edited, vec!["Cargo.toml".to_string()]);

        let r = install(&dir).unwrap();
        assert_eq!(r.written, vec!["README.md".to_string()]);
        assert_eq!(r.kept, vec!["Cargo.toml".to_string()]);
        assert_eq!(std::fs::read_to_string(dir.join("Cargo.toml")).unwrap(), "edited");
        assert!(!status(&dir).update_available);
        assert_eq!(status(&dir).edited, vec!["Cargo.toml".to_string()]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
