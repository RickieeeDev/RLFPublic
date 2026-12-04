//! The run's history as JSON lines in the checkpoint folder (`metrics.jsonl`): one `start` line per
//! invocation, one `iter` line per iteration (the same metrics as wandb), `note` lines and a `stop`
//! line on a clean exit. The GUI reads it to chart a run, whether or not it started the run. Lines
//! are appended, so a resumed run continues the file; after resuming from an older snapshot the
//! iterations past it appear twice, and readers keep the newest.
//!
//! Writing never stops training: after a failed write the history is switched off with a note.

use rlf_ppo::IterStats;
use serde_json::{Map, Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

pub struct History {
    file: Option<File>,
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl History {
    /// Opens (appending) `metrics.jsonl` in `ckpt`. On failure the history is off and the error is
    /// returned as a note.
    pub fn open(ckpt: &Path) -> (Self, Option<String>) {
        let path = ckpt.join("metrics.jsonl");
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => (Self { file: Some(file) }, None),
            Err(e) => (Self { file: None }, Some(format!("no run history: {}: {e}", path.display()))),
        }
    }

    /// Writes one line; returns a note if that failed (the history is off from then on)
    fn write(&mut self, event: &str, mut fields: Map<String, Value>) -> Option<String> {
        let file = self.file.as_mut()?;
        fields.insert("event".into(), json!(event));
        fields.insert("time".into(), json!(now()));
        let line = Value::Object(fields).to_string() + "\n";
        if let Err(e) = file.write_all(line.as_bytes()) {
            self.file = None;
            return Some(format!("run history off: {e}"));
        }
        None
    }

    /// The run's static facts (an object), plus this process's id so readers can tell whether it
    /// still runs
    pub fn start(&mut self, info: Value) -> Option<String> {
        let mut m = match info {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        m.insert("pid".into(), json!(std::process::id()));
        self.write("start", m)
    }

    pub fn iter(&mut self, s: &IterStats, tick_skip: u32, saved: bool) -> Option<String> {
        let mut m = crate::wandb::metrics(s, tick_skip);
        m.insert("saved".into(), json!(saved));
        self.write("iter", m)
    }

    pub fn note(&mut self, text: &str) -> Option<String> {
        let mut m = Map::new();
        m.insert("text".into(), json!(text));
        self.write("note", m)
    }

    pub fn stop(&mut self, iteration: u64, total_steps: u64) -> Option<String> {
        let mut m = Map::new();
        m.insert("iteration".into(), json!(iteration));
        m.insert("total_steps".into(), json!(total_steps));
        self.write("stop", m)
    }
}
