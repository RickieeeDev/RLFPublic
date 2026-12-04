//! Files of the workspace for the code editor: list, read, write, create, rename, delete, search.
//! Every path is relative to the workspace and must stay inside it.

use serde::Serialize;
use std::path::{Component, Path, PathBuf};

/// Folders the editor doesn't show: build output, data, tooling
const HIDDEN: &[&str] = &["target", "node_modules", ".git", "checkpoints", "collision_meshes", "dist", "gen"];
/// Files above this size open read-only as "too large"
const MAX_EDIT: u64 = 4 << 20;

/// `rel` inside `root`, refusing anything that would leave it
pub fn inside(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel = Path::new(rel);
    if rel.is_absolute() || rel.components().any(|c| !matches!(c, Component::Normal(_) | Component::CurDir)) {
        return Err(format!("{} is not a path inside the rlf folder", rel.display()));
    }
    Ok(root.join(rel))
}

fn rel_of(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/")
}

#[derive(Serialize)]
pub struct Entry {
    pub name: String,
    pub path: String,
    pub dir: bool,
    pub size: u64,
}

/// One folder's entries: folders first, then files, by name
pub fn list(root: &Path, rel: &str) -> Result<Vec<Entry>, String> {
    let dir = inside(root, rel)?;
    let rd = std::fs::read_dir(&dir).map_err(|e| format!("{rel}: {e}"))?;
    let mut out: Vec<Entry> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let meta = e.metadata().ok()?;
            let hidden = HIDDEN.contains(&name.as_str()) || name == ".DS_Store" || name == ".rlf-manifest.json";
            (!hidden).then(|| Entry { path: rel_of(root, &e.path()), dir: meta.is_dir(), size: meta.len(), name })
        })
        .collect();
    out.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    Ok(out)
}

#[derive(Serialize)]
pub struct FileText {
    pub text: String,
    pub modified: Option<f64>,
    /// Not text, or too large: shown read-only with this reason
    pub readonly: Option<String>,
}

pub fn read(root: &Path, rel: &str) -> Result<FileText, String> {
    let path = inside(root, rel)?;
    let meta = std::fs::metadata(&path).map_err(|e| format!("{rel}: {e}"))?;
    let modified = crate::settings::modified(&path);
    if meta.len() > MAX_EDIT {
        return Ok(FileText { text: String::new(), modified, readonly: Some(format!("{rel} is {} MB, too large to edit here", meta.len() >> 20)) });
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{rel}: {e}"))?;
    match String::from_utf8(bytes) {
        Ok(text) => Ok(FileText { text, modified, readonly: None }),
        Err(_) => Ok(FileText { text: String::new(), modified, readonly: Some(format!("{rel} is not a text file")) }),
    }
}

/// Saves `text`. With `expected` (the modification time when it was opened), refuses to overwrite
/// a file that changed on disk since, unless `force`.
pub fn write(root: &Path, rel: &str, text: &str, expected: Option<f64>, force: bool) -> Result<Option<f64>, String> {
    let path = inside(root, rel)?;
    if !force {
        if let (Some(exp), Some(now)) = (expected, crate::settings::modified(&path)) {
            if (now - exp).abs() > 1e-3 {
                return Err("CHANGED_ON_DISK".into());
            }
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, text).map_err(|e| format!("{rel}: {e}"))?;
    Ok(crate::settings::modified(&path))
}

pub fn create(root: &Path, rel: &str, dir: bool) -> Result<(), String> {
    let path = inside(root, rel)?;
    if path.exists() {
        return Err(format!("{rel} already exists"));
    }
    if dir {
        std::fs::create_dir_all(&path).map_err(|e| e.to_string())
    } else {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, "").map_err(|e| e.to_string())
    }
}

pub fn rename(root: &Path, from: &str, to: &str) -> Result<(), String> {
    let (a, b) = (inside(root, from)?, inside(root, to)?);
    if b.exists() {
        return Err(format!("{to} already exists"));
    }
    if let Some(parent) = b.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&a, &b).map_err(|e| e.to_string())
}

pub fn delete(root: &Path, rel: &str) -> Result<(), String> {
    let path = inside(root, rel)?;
    if path == root || rel.trim_matches(['/', '.']).is_empty() {
        return Err("refusing to delete the whole rlf folder".into());
    }
    if path.is_dir() { std::fs::remove_dir_all(&path) } else { std::fs::remove_file(&path) }.map_err(|e| format!("{rel}: {e}"))
}

#[derive(Serialize)]
pub struct Match {
    pub path: String,
    pub line: usize,
    pub col: usize,
    pub text: String,
}

/// Lines containing `query` in the workspace's text files (at most `limit`)
pub fn search(root: &Path, query: &str, case: bool, limit: usize) -> Vec<Match> {
    let mut out = Vec::new();
    if query.is_empty() {
        return out;
    }
    let needle = if case { query.to_string() } else { query.to_lowercase() };
    fn walk(root: &Path, dir: &Path, needle: &str, case: bool, limit: usize, out: &mut Vec<Match>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            if out.len() >= limit {
                return;
            }
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !HIDDEN.contains(&name.as_str()) {
                    walk(root, &p, needle, case, limit, out);
                }
                continue;
            }
            if e.metadata().map_or(true, |m| m.len() > 1 << 20) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            for (i, line) in text.lines().enumerate() {
                let hay = if case { std::borrow::Cow::Borrowed(line) } else { std::borrow::Cow::Owned(line.to_lowercase()) };
                if let Some(col) = hay.find(needle) {
                    let shown: String = line.trim_end().chars().take(240).collect();
                    out.push(Match { path: rel_of(root, &p), line: i + 1, col: line[..col.min(line.len())].chars().count() + 1, text: shown });
                    if out.len() >= limit {
                        return;
                    }
                }
            }
        }
    }
    walk(root, root, &needle, case, limit, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_must_stay_inside() {
        let root = Path::new("/w");
        assert!(inside(root, "crates/env/src/lib.rs").is_ok());
        assert!(inside(root, "../etc/passwd").is_err());
        assert!(inside(root, "crates/../../x").is_err());
        assert!(inside(root, "/etc/passwd").is_err());
    }

    #[test]
    fn edit_cycle_and_search() {
        let root = std::env::temp_dir().join(format!("rlf-files-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(root.join("target/hidden.rs"), "fn needle() {}").unwrap();
        create(&root, "src/a.rs", false).unwrap();
        let t = write(&root, "src/a.rs", "fn main() {\n    let Needle = 1;\n}\n", None, false).unwrap();
        // Changed on disk after opening: refused unless forced
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(root.join("src/a.rs"), "other").unwrap();
        assert_eq!(write(&root, "src/a.rs", "mine", t, false).unwrap_err(), "CHANGED_ON_DISK");
        write(&root, "src/a.rs", "fn main() {\n    let Needle = 1;\n}\n", t, true).unwrap();

        let hits = search(&root, "needle", false, 50);
        assert_eq!(hits.len(), 1, "build output is skipped");
        assert_eq!((hits[0].path.as_str(), hits[0].line, hits[0].col), ("src/a.rs", 2, 9));
        assert!(search(&root, "needle", true, 50).is_empty());

        assert_eq!(list(&root, "").unwrap().iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), vec!["src"]);
        rename(&root, "src/a.rs", "src/b.rs").unwrap();
        assert!(read(&root, "src/b.rs").unwrap().text.contains("Needle"));
        assert!(delete(&root, "").is_err());
        delete(&root, "src").unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }
}
