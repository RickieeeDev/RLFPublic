//! Weights & Biases logging through the official Python package. A bridge script (embedded here,
//! written to the checkpoint folder at start) runs as a child process and gets one JSON line per
//! iteration on its stdin. Training never waits for it: lines go through a bounded queue to a
//! writer thread and are dropped if the bridge falls behind, and if the bridge dies, logging stops
//! while training goes on. The wandb run id is kept in the checkpoint folder, so a resumed
//! training run continues the same wandb run.

use rlf_ppo::IterStats;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const BRIDGE: &str = include_str!("wandb_bridge.py");
/// Iterations that may wait for the bridge before new ones are dropped
const QUEUE: usize = 256;
/// How long `finish` waits for the last upload
const FINISH_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WandbConfig {
    pub enabled: bool,
    pub project: String,
    /// Team or user name; empty = your default entity
    pub entity: String,
    /// Run name; empty = the checkpoint folder's name
    pub name: String,
    pub group: String,
    pub tags: Vec<String>,
    /// Python executable that has the `wandb` package
    pub python: String,
    /// Send one point per this many iterations, combining them: totals for counts (episodes,
    /// goals), means for everything else
    pub log_every: u64,
}

impl Default for WandbConfig {
    fn default() -> Self {
        Self { enabled: false, project: "rlf".into(), entity: String::new(), name: String::new(), group: String::new(), tags: Vec::new(), python: "python".into(), log_every: 1 }
    }
}

pub struct Wandb {
    tx: Option<SyncSender<String>>,
    writer: Option<JoinHandle<()>>,
    child: Child,
    pub log_path: PathBuf,
    dropped: u64,
    tick_skip: u32,
    log_every: usize,
    /// Iterations since the last point sent
    pending: Vec<Map<String, Value>>,
}

/// Metrics that are added up when iterations are combined (the rest are averaged)
const SUMMED: &[&str] = &["game/episodes", "game/goals_blue", "game/goals_orange"];

impl Wandb {
    /// Starts the bridge. `resumed`: the trainer continued a checkpoint, so continue its wandb run
    /// too. Returns the bridge and a one-line description for the startup log.
    pub fn start(cfg: &WandbConfig, ckpt: &Path, resumed: bool, tick_skip: u32, run_config: Value) -> Result<(Self, String), String> {
        // Fail early with a clear message instead of a dead bridge later
        let check = Command::new(&cfg.python).args(["-c", "import wandb"]).output().map_err(|e| format!("could not run '{}': {e}", cfg.python))?;
        if !check.status.success() {
            return Err(format!("'{}' has no wandb package (install it with: {} -m pip install wandb)", cfg.python, cfg.python));
        }

        let id_file = ckpt.join("wandb_run_id");
        let id = match std::fs::read_to_string(&id_file) {
            Ok(id) if resumed && !id.trim().is_empty() => id.trim().to_string(),
            _ => {
                let id = new_run_id();
                std::fs::write(&id_file, &id).map_err(|e| format!("{}: {e}", id_file.display()))?;
                id
            }
        };
        let script = ckpt.join("wandb_bridge.py");
        std::fs::write(&script, BRIDGE).map_err(|e| format!("{}: {e}", script.display()))?;
        let log_path = ckpt.join("wandb_bridge.log");
        let log = std::fs::File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
        let log2 = log.try_clone().map_err(|e| e.to_string())?;
        let mut child = Command::new(&cfg.python)
            .arg("-u")
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(log)
            .stderr(log2)
            .spawn()
            .map_err(|e| format!("could not start the wandb bridge: {e}"))?;

        let mut stdin = child.stdin.take().expect("piped stdin");
        let (tx, rx) = sync_channel::<String>(QUEUE);
        let writer = std::thread::Builder::new()
            .name("wandb".into())
            .spawn(move || {
                for line in rx {
                    if writeln!(stdin, "{line}").and_then(|_| stdin.flush()).is_err() {
                        break;
                    }
                }
                // Dropping stdin closes the pipe: the bridge sees end of input and finishes
            })
            .map_err(|e| e.to_string())?;

        let name = if cfg.name.is_empty() { ckpt.file_name().map_or("rlf".into(), |n| n.to_string_lossy().into_owned()) } else { cfg.name.clone() };
        let dir = ckpt.canonicalize().unwrap_or_else(|_| ckpt.to_path_buf());
        let init = json!({ "init": {
            "project": cfg.project, "entity": cfg.entity, "name": name, "group": cfg.group, "tags": cfg.tags,
            "id": id, "dir": dir.to_string_lossy(), "config": run_config,
        }});
        let _ = tx.try_send(init.to_string());
        let info = format!("wandb: project {}, run {name} ({id}{}), bridge log {}", cfg.project, if resumed { ", continued" } else { "" }, log_path.display());
        let log_every = cfg.log_every.max(1) as usize;
        let info = if log_every > 1 { format!("{info}, one point per {log_every} iterations") } else { info };
        Ok((Self { tx: Some(tx), writer: Some(writer), child, log_path, dropped: 0, tick_skip, log_every, pending: Vec::new() }, info))
    }

    /// Adds one iteration; every `log_every` iterations their combination is queued. Returns a
    /// message once if the bridge has stopped.
    pub fn log(&mut self, s: &IterStats) -> Option<String> {
        self.tx.as_ref()?;
        if let Ok(Some(status)) = self.child.try_wait() {
            self.tx = None;
            return Some(format!("wandb bridge stopped ({status}), training continues without it; see {}", self.log_path.display()));
        }
        self.pending.push(metrics(s, self.tick_skip));
        if self.pending.len() < self.log_every {
            return None;
        }
        self.send_pending()
    }

    /// Queues the combination of the pending iterations (if any)
    fn send_pending(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let point = combine(&std::mem::take(&mut self.pending));
        let tx = self.tx.as_ref()?;
        match tx.try_send(json!({ "log": point }).to_string()) {
            Ok(()) => None,
            Err(TrySendError::Full(_)) => {
                self.dropped += 1;
                (self.dropped == 1).then(|| "wandb is falling behind: dropping iterations until it catches up".to_string())
            }
            Err(TrySendError::Disconnected(_)) => {
                self.tx = None;
                Some(format!("wandb bridge stopped, training continues without it; see {}", self.log_path.display()))
            }
        }
    }

    /// Closes the run: sends what is queued, then waits (bounded) for the upload to finish
    pub fn finish(mut self) {
        // The iterations since the last point still count
        let _ = self.send_pending();
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(json!({ "finish": true }).to_string());
        }
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
        let start = Instant::now();
        while start.elapsed() < FINISH_TIMEOUT {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            }
        }
        let _ = self.child.kill();
    }
}

/// One point for several iterations: the last iteration / step count, totals for SUMMED, and the
/// mean over the iterations that have it for every other metric (e.g. returns only exist in
/// iterations where episodes finished)
fn combine(points: &[Map<String, Value>]) -> Map<String, Value> {
    if points.len() == 1 {
        return points[0].clone();
    }
    let mut sums: Vec<(String, f32, u32)> = Vec::new();
    for p in points {
        for (k, v) in p {
            if k == "iteration" || k == "total_steps" {
                continue;
            }
            let Some(v) = v.as_f64() else { continue };
            match sums.iter_mut().find(|(name, _, _)| name == k) {
                Some(e) => {
                    e.1 += v as f32;
                    e.2 += 1;
                }
                None => sums.push((k.clone(), v as f32, 1)),
            }
        }
    }
    let mut out = Map::new();
    for (k, sum, n) in sums {
        let v = if SUMMED.contains(&k.as_str()) { sum } else { sum / n as f32 };
        out.insert(k, json!(v));
    }
    let last = points.last().expect("at least one point");
    for k in ["iteration", "total_steps"] {
        if let Some(v) = last.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    out
}

/// A fresh wandb run id: 12 lowercase letters / digits
fn new_run_id() -> String {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut rng = rlf_common::Rng::new(nanos ^ ((std::process::id() as u64) << 32));
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    (0..12).map(|_| CHARS[rng.below(CHARS.len() as u64) as usize] as char).collect()
}

/// Metric name -> value for one iteration, grouped into wandb sections. Values that don't exist
/// this iteration (no finished episodes) or aren't finite are left out.
fn metrics(s: &IterStats, tick_skip: u32) -> Map<String, Value> {
    let mut m = Map::new();
    let mut put = |k: &str, v: f32| {
        if v.is_finite() {
            m.insert(k.into(), json!(v));
        }
    };
    let (collect_sps, consume_sps, sps) = crate::speeds(s);
    put("speed/sps", sps);
    put("speed/collect_sps", collect_sps);
    put("speed/train_sps", consume_sps);
    put("time/iteration_s", s.iter_secs);
    put("time/collect_s", s.collect_secs);
    put("time/collect_env_s", s.collect_env_secs);
    put("time/collect_inference_s", s.collect_infer_secs);
    put("time/train_s", s.train_secs);
    put("game/episodes", s.episodes as f32);
    put("game/goals_blue", s.goals_blue as f32);
    put("game/goals_orange", s.goals_orange as f32);
    if let Some(v) = s.mean_episode_return {
        put("game/mean_return", v);
    }
    if let Some(v) = s.mean_blue_return {
        put("game/blue_return", v);
    }
    if let Some(v) = s.mean_episode_length {
        put("game/episode_length_s", v * tick_skip as f32 / 120.0);
    }
    put("learn/policy_loss", s.policy.loss);
    put("learn/entropy", s.policy.entropy);
    put("learn/approx_kl", s.policy.approx_kl);
    put("learn/update_kl", s.update_kl);
    put("learn/clip_fraction", s.policy.clip_frac);
    put("learn/value_loss", s.value_loss);
    put("learn/explained_variance", s.explained_variance);
    put("learn/policy_grad_norm", s.policy_grad_norm);
    put("learn/value_grad_norm", s.value_grad_norm);
    if s.shared_grad_norm > 0.0 {
        put("learn/shared_grad_norm", s.shared_grad_norm);
    }
    put("learn/epochs", s.epochs_run as f32);
    put("learn/minibatches", s.minibatches_run as f32);
    put("learn/critic_updates", s.critic_updates as f32);
    put("learn/policy_lr", s.policy_lr);
    // Averaged over combined iterations: the fraction of them stopped early by the KL limit
    put("learn/kl_stopped", s.kl_stopped as u8 as f32);
    for (name, v) in &s.reward_components {
        put(&format!("reward/{name}"), *v);
    }
    m.insert("iteration".into(), json!(s.iteration));
    m.insert("total_steps".into(), json!(s.total_steps));
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(iteration: u64, episodes: f32, entropy: f32, ret: Option<f32>) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("iteration".into(), json!(iteration));
        m.insert("total_steps".into(), json!(iteration * 100));
        m.insert("game/episodes".into(), json!(episodes));
        m.insert("learn/entropy".into(), json!(entropy));
        if let Some(r) = ret {
            m.insert("game/mean_return".into(), json!(r));
        }
        m
    }

    #[test]
    fn combine_sums_counts_averages_the_rest_and_keeps_the_last_step() {
        let c = combine(&[point(1, 2.0, 4.0, Some(1.0)), point(2, 0.0, 3.0, None), point(3, 5.0, 2.0, Some(3.0))]);
        assert_eq!(c["iteration"], json!(3));
        assert_eq!(c["total_steps"], json!(300));
        assert_eq!(c["game/episodes"].as_f64(), Some(7.0));
        assert_eq!(c["learn/entropy"].as_f64(), Some(3.0));
        // Only iterations that finished episodes have a return
        assert_eq!(c["game/mean_return"].as_f64(), Some(2.0));
    }
}
