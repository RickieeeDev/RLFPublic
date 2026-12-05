//! Training runs, one per checkpoint folder: discovery, status, the history the train app writes
//! (`metrics.jsonl`), its console output (`train.log`, when the GUI started it), snapshots, and
//! starting / saving / stopping training.
//!
//! Training runs as its own process with its output going to a file, so it keeps running through
//! an update of the GUI, which picks it up again from the checkpoint folder. Closing the GUI asks
//! every training run to save and stop.

use crate::settings::{self, Settings};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const HISTORY: &str = "metrics.jsonl";
pub const LOG: &str = "train.log";

/// Training processes this GUI started: checkpoint folder -> (process id, start time)
pub type Launched = HashMap<PathBuf, (u32, f64)>;

#[derive(Serialize)]
pub struct Snapshot {
    pub name: String,
    pub iteration: Option<u64>,
    pub modified: Option<f64>,
    pub bytes: u64,
    pub latest: bool,
}

#[derive(Serialize)]
pub struct RunSummary {
    /// The checkpoint folder, relative to the workspace when inside it
    pub dir: String,
    pub name: String,
    pub abs: String,
    /// running, starting, stopping, stopped, ended (no clean stop: killed or crashed), failed
    /// (started from here but never got going), idle (no history)
    pub status: &'static str,
    pub pid: Option<u32>,
    /// The latest `start` and `iter` lines of the history
    pub start: Option<Value>,
    pub last: Option<Value>,
    pub updated: Option<f64>,
    pub snapshots: Vec<Snapshot>,
    pub has_config: bool,
    pub has_log: bool,
    pub has_history: bool,
    pub evals: usize,
}

/// Folders that hold a run: checkpoints/* and the checkpoint_dir of every config, if present
pub fn discover(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(root.join("checkpoints")) {
        dirs.extend(rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()));
    }
    for cfg in crate::configs::config_files(root) {
        if let Some(dir) = crate::configs::checkpoint_dir(&cfg) {
            dirs.push(settings::resolve(root, &dir));
        }
    }
    let mut seen = Vec::new();
    dirs.retain(|d| {
        let key = d.canonicalize().unwrap_or_else(|_| d.clone());
        let new = is_run(d) && !seen.contains(&key);
        seen.push(key);
        new
    });
    dirs.sort();
    dirs
}

fn is_run(dir: &Path) -> bool {
    ["metrics.jsonl", "latest", "snapshots", "policy.mlp", LOG].iter().any(|f| dir.join(f).exists())
}

/// Calls `f` on the complete lines of `path` from the end backwards until it returns false
fn lines_backwards(path: &Path, mut f: impl FnMut(&[u8]) -> bool) {
    const CHUNK: u64 = 256 * 1024;
    let Ok(mut file) = File::open(path) else { return };
    let Ok(len) = file.metadata().map(|m| m.len()) else { return };
    let mut pos = len;
    let mut carry: Vec<u8> = Vec::new();
    while pos > 0 {
        let start = pos.saturating_sub(CHUNK);
        let mut buf = vec![0u8; (pos - start) as usize];
        if file.seek(SeekFrom::Start(start)).is_err() || file.read_exact(&mut buf).is_err() {
            return;
        }
        buf.extend_from_slice(&carry);
        pos = start;
        // Everything after the first newline is complete lines; before it may continue further up
        let first = match buf.iter().position(|&b| b == b'\n') {
            _ if pos == 0 => None,
            Some(i) => Some(i),
            // One line longer than a chunk: keep reading up
            None => {
                carry = buf;
                continue;
            }
        };
        let body = first.map_or(&buf[..], |i| &buf[i + 1..]);
        for line in body.split(|&b| b == b'\n').rev() {
            if !line.iter().all(u8::is_ascii_whitespace) && !f(line) {
                return;
            }
        }
        carry = first.map_or_else(Vec::new, |i| buf[..i].to_vec());
    }
}

/// The latest start and iter lines, and whether a clean stop followed that start
fn history_tail(path: &Path) -> (Option<Value>, Option<Value>, bool) {
    let (mut start, mut last, mut stopped) = (None, None, false);
    lines_backwards(path, |line| {
        let Ok(v) = serde_json::from_slice::<Value>(line) else { return true };
        match v.get("event").and_then(Value::as_str) {
            Some("iter") if last.is_none() => last = Some(v),
            Some("stop") if start.is_none() => stopped = true,
            Some("start") => {
                start = Some(v);
                return false;
            }
            _ => {}
        }
        true
    });
    (start, last, stopped)
}

fn snapshots(dir: &Path) -> Vec<Snapshot> {
    let latest = std::fs::read_to_string(dir.join("latest")).map(|s| s.trim().to_string()).unwrap_or_default();
    let size = |d: &Path| std::fs::read_dir(d).map(|rd| rd.filter_map(|e| e.ok()).filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()).unwrap_or(0);
    let mut out: Vec<Snapshot> = std::fs::read_dir(dir.join("snapshots"))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .map(|p| {
                    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    Snapshot { iteration: name.split('-').next().and_then(|i| i.parse().ok()), modified: settings::modified(&p.join("policy.mlp")), bytes: size(&p), latest: name == latest, name }
                })
                .collect()
        })
        .unwrap_or_default();
    // Older checkpoints keep the files directly in the folder
    if out.is_empty() && dir.join("policy.mlp").is_file() {
        out.push(Snapshot { name: ".".into(), iteration: None, modified: settings::modified(&dir.join("policy.mlp")), bytes: size(dir), latest: true });
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.iteration));
    out
}

pub fn summary(root: &Path, dir: &Path, launched: &Launched) -> RunSummary {
    let history = dir.join(HISTORY);
    let (start, last, stopped) = history_tail(&history);
    let start_time = start.as_ref().and_then(|s| s.get("time")).and_then(Value::as_f64).unwrap_or(0.0);
    let history_pid = start.as_ref().and_then(|s| s.get("pid")).and_then(Value::as_u64).map(|p| p as u32);
    let key = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let mine = launched.get(&key).copied();

    let (status, pid) = match mine {
        // Started from here and not yet written its start line
        Some((pid, at)) if start_time < at => (if crate::procs::alive(pid, "train") { "starting" } else { "failed" }, Some(pid)),
        _ => match (start.is_some(), stopped, history_pid) {
            (false, _, _) => ("idle", None),
            (true, true, _) => ("stopped", None),
            (true, false, Some(pid)) if crate::procs::alive(pid, "train") => (if dir.join("STOP").exists() { "stopping" } else { "running" }, Some(pid)),
            (true, false, _) => ("ended", None),
        },
    };
    let evals = std::fs::read_dir(dir.join("evals")).map(|rd| rd.filter_map(|e| e.ok()).filter(|e| e.path().extension().is_some_and(|x| x == "toml")).count()).unwrap_or(0);
    RunSummary {
        dir: settings::relative(root, dir),
        name: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        abs: dir.to_string_lossy().into_owned(),
        status,
        pid,
        start,
        last,
        updated: settings::modified(&history),
        snapshots: snapshots(dir),
        has_config: dir.join("train_config.toml").is_file(),
        has_log: dir.join(LOG).is_file(),
        has_history: history.is_file(),
        evals,
    }
}

#[derive(Serialize)]
pub struct Chunk<T> {
    /// Where the next read continues
    pub offset: u64,
    /// The file was replaced or truncated: drop what was read before
    pub reset: bool,
    pub data: T,
}

/// Bytes of `path` from `offset` up to the last complete line (at most `max`)
fn read_lines_from(path: &Path, offset: u64, max: u64) -> Result<(u64, bool, Vec<u8>), String> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Ok((0, offset > 0, Vec::new())),
    };
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let (offset, reset) = if offset > len { (0, true) } else { (offset, false) };
    let n = (len - offset).min(max);
    let mut buf = vec![0u8; n as usize];
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let end = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    buf.truncate(end);
    Ok((offset + end as u64, reset, buf))
}

/// History lines from `offset` (64 MB per call; call again while more remains)
pub fn history(dir: &Path, offset: u64) -> Result<Chunk<Vec<Value>>, String> {
    let (next, reset, buf) = read_lines_from(&dir.join(HISTORY), offset, 64 << 20)?;
    let data = buf.split(|&b| b == b'\n').filter(|l| !l.is_empty()).filter_map(|l| serde_json::from_slice(l).ok()).collect();
    Ok(Chunk { offset: next, reset, data })
}

/// Console output from `offset`; `None` = only the last 256 KB
pub fn log(dir: &Path, offset: Option<u64>) -> Result<Chunk<String>, String> {
    let path = dir.join(LOG);
    let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let from = offset.unwrap_or(len.saturating_sub(256 * 1024));
    let (next, reset, buf) = read_lines_from(&path, from, 8 << 20)?;
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if offset.is_none() && from > 0 {
        // Started mid-line: drop the partial first line
        text = text.split_once('\n').map_or(String::new(), |(_, rest)| rest.to_string());
    }
    Ok(Chunk { offset: next, reset: reset || offset.is_none(), data: text })
}

/// Starts training with `config` (a path relative to the workspace or absolute). Output goes to
/// `train.log` in the checkpoint folder. Returns the folder.
pub fn start(s: &Settings, config: &str, launched: &mut Launched) -> Result<PathBuf, String> {
    let root = s.require_root()?;
    let exe = settings::binary(&root, "train");
    if !exe.is_file() {
        return Err("train is not built yet: build it on the Build page".into());
    }
    let cfg_path = settings::resolve(&root, config);
    let dir = crate::configs::checkpoint_dir(&cfg_path).ok_or_else(|| format!("{config}: no checkpoint_dir (or the file does not parse)"))?;
    let dir = settings::resolve(&root, &dir);
    let current = summary(&root, &dir, launched);
    if matches!(current.status, "running" | "starting" | "stopping") {
        return Err(format!("{} is already training (process {})", current.dir, current.pid.unwrap_or(0)));
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // A STOP left from an earlier run would end this one after its first iteration
    let _ = std::fs::remove_file(dir.join("STOP"));
    let log_path = dir.join(LOG);
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    use std::io::Write;
    let _ = writeln!(log, "\n━━ rlf-gui: train {config} (started {:.0})", settings::now());
    let log2 = log.try_clone().map_err(|e| e.to_string())?;

    let mut cmd = settings::command(&exe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // No console window, and not in the GUI's process group (it ends through STOP when the GUI closes, not with it)
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
    let mut child = cmd
        .arg(settings::relative(&root, &cfg_path))
        .current_dir(&root)
        .envs(s.env())
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log2)
        .spawn()
        .map_err(|e| format!("could not start {}: {e}", exe.display()))?;
    let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
    launched.insert(key, (child.id(), settings::now()));
    // Reaps it when it ends, so it doesn't linger as a zombie that still looks alive
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(dir)
}

pub fn request_stop(dir: &Path) -> Result<(), String> {
    std::fs::write(dir.join("STOP"), "").map_err(|e| e.to_string())
}

pub fn cancel_stop(dir: &Path) -> Result<(), String> {
    match std::fs::remove_file(dir.join("STOP")) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

pub fn request_save(dir: &Path) -> Result<(), String> {
    std::fs::write(dir.join("SAVE"), "").map_err(|e| e.to_string())
}

/// Ends the run's training process at once (no final save)
pub fn kill(root: &Path, dir: &Path, launched: &Launched) -> Result<(), String> {
    let pid = summary(root, dir, launched).pid.ok_or("this run has no training process")?;
    if crate::procs::kill(pid, "train") { Ok(()) } else { Err(format!("could not end process {pid}")) }
}

/// Asks every run that is training to save and stop (the GUI is closing). Returns how many.
pub fn stop_all(root: &Path, launched: &Launched) -> usize {
    discover(root)
        .iter()
        .filter(|d| matches!(summary(root, d, launched).status, "running" | "starting"))
        .filter(|d| request_stop(d).is_ok())
        .count()
}

/// Deletes a run's checkpoint folder with everything in it. Only a folder `discover` lists (so
/// never the workspace or an arbitrary path), and not while its training process is alive.
pub fn delete(root: &Path, dir: &Path, launched: &mut Launched) -> Result<(), String> {
    let key = dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
    let is_listed = discover(root).iter().any(|d| d.canonicalize().is_ok_and(|c| c == key));
    let root_key = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    if !is_listed || root_key.starts_with(&key) {
        return Err(format!("{} is not a run folder", dir.display()));
    }
    let s = summary(root, dir, launched);
    if matches!(s.status, "running" | "starting" | "stopping") {
        return Err(format!("{} is still training: stop it first", s.dir));
    }
    std::fs::remove_dir_all(dir).map_err(|e| format!("could not delete {}: {e}", s.dir))?;
    launched.remove(&key);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rlf-gui-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_lines(path: &Path, lines: &[Value]) {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
    }

    #[test]
    fn tail_finds_the_last_start_across_chunks() {
        let dir = temp_dir("tail");
        let h = dir.join(HISTORY);
        write_lines(&h, &[json!({"event": "start", "time": 1.0, "pid": 1, "n": 1})]);
        // Well over one 256 kB chunk of iterations, with long lines
        let pad = "x".repeat(700);
        let iters: Vec<Value> = (1..=1200).map(|i| json!({"event": "iter", "iteration": i, "pad": pad})).collect();
        write_lines(&h, &iters);
        write_lines(&h, &[json!({"event": "stop", "iteration": 1200})]);
        let (start, last, stopped) = history_tail(&h);
        assert_eq!(start.unwrap()["n"], json!(1));
        assert_eq!(last.unwrap()["iteration"], json!(1200));
        assert!(stopped);

        // A new start after the stop: not stopped any more
        write_lines(&h, &[json!({"event": "start", "time": 2.0, "pid": 1, "n": 2}), json!({"event": "iter", "iteration": 1180})]);
        let (start, last, stopped) = history_tail(&h);
        assert_eq!(start.unwrap()["n"], json!(2));
        assert_eq!(last.unwrap()["iteration"], json!(1180));
        assert!(!stopped);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn history_reads_whole_lines_and_resumes_from_the_offset() {
        let dir = temp_dir("history");
        let h = dir.join(HISTORY);
        write_lines(&h, &[json!({"event": "iter", "iteration": 1}), json!({"event": "iter", "iteration": 2})]);
        // A line still being written
        std::fs::OpenOptions::new().append(true).open(&h).unwrap().write_all(b"{\"event\": \"iter\", \"itera").unwrap();
        let a = history(&dir, 0).unwrap();
        assert_eq!(a.data.len(), 2);
        assert!(!a.reset);
        std::fs::OpenOptions::new().append(true).open(&h).unwrap().write_all(b"tion\": 3}\n").unwrap();
        let b = history(&dir, a.offset).unwrap();
        assert_eq!(b.data.len(), 1);
        assert_eq!(b.data[0]["iteration"], json!(3));
        // Replaced by a shorter file: start over
        std::fs::write(&h, "{\"event\": \"iter\", \"iteration\": 9}\n").unwrap();
        let c = history(&dir, b.offset).unwrap();
        assert!(c.reset);
        assert_eq!(c.data[0]["iteration"], json!(9));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn status_and_snapshots() {
        let dir = temp_dir("status");
        let launched = Launched::new();
        std::fs::create_dir_all(dir.join("snapshots/40-abc")).unwrap();
        std::fs::create_dir_all(dir.join("snapshots/60-def")).unwrap();
        std::fs::write(dir.join("snapshots/60-def/policy.mlp"), [0u8; 10]).unwrap();
        std::fs::write(dir.join("latest"), "60-def\n").unwrap();
        let s = summary(&dir, &dir, &launched);
        assert_eq!(s.status, "idle");
        assert_eq!(s.snapshots.iter().map(|s| s.iteration).collect::<Vec<_>>(), vec![Some(60), Some(40)]);
        assert!(s.snapshots[0].latest && s.snapshots[0].bytes == 10);

        // Started by a process that no longer exists, never stopped cleanly
        write_lines(&dir.join(HISTORY), &[json!({"event": "start", "time": 1.0, "pid": u32::MAX - 7})]);
        assert_eq!(summary(&dir, &dir, &launched).status, "ended");
        write_lines(&dir.join(HISTORY), &[json!({"event": "stop"})]);
        assert_eq!(summary(&dir, &dir, &launched).status, "stopped");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn delete_only_listed_runs_that_are_not_training() {
        let root = temp_dir("delete");
        for d in ["crates/env", "apps/train", "checkpoints/old", "other"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(root.join("Cargo.toml"), "").unwrap();
        std::fs::write(root.join("other/policy.mlp"), "").unwrap();
        let old = root.join("checkpoints/old");
        write_lines(&old.join(HISTORY), &[json!({"event": "start", "time": 1.0, "pid": u32::MAX - 7}), json!({"event": "stop"})]);
        let mut launched = Launched::new();

        // Not runs the app lists
        assert!(delete(&root, &root, &mut launched).is_err());
        assert!(delete(&root, &root.join("other"), &mut launched).is_err());
        assert!(delete(&root, &root.join("crates"), &mut launched).is_err());
        delete(&root, &old, &mut launched).unwrap();
        assert!(!old.exists() && root.join("crates/env").is_dir());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
