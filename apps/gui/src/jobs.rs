//! Short-lived processes started from the GUI (play, eval, bench, builds, installs) with their
//! output captured line by line. The front end polls for new lines with a cursor per job.
//! Training is not a job: it runs detached (see `runs`).

use crate::settings::{self, Settings};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Output lines kept per job
const KEEP: usize = 20_000;
/// Lines returned per job per poll
const PER_POLL: usize = 4_000;

pub const APPS: [&str; 5] = ["train", "play", "eval", "bench", "bot"];

struct Job {
    id: u64,
    kind: String,
    title: String,
    command: String,
    started: f64,
    ended: Option<f64>,
    exit: Option<i32>,
    killed: bool,
    /// Anything the front end wants back (e.g. the eval report path)
    meta: Value,
    /// (sequence number, stream, text)
    lines: VecDeque<(u64, u8, String)>,
    next_seq: u64,
}

#[derive(Default)]
pub struct Jobs {
    next_id: Mutex<u64>,
    jobs: Mutex<BTreeMap<u64, Arc<Mutex<Job>>>>,
    children: Mutex<HashMap<u64, Arc<Mutex<Child>>>>,
}

#[derive(Serialize)]
pub struct JobView {
    pub id: u64,
    pub kind: String,
    pub title: String,
    pub command: String,
    pub started: f64,
    pub ended: Option<f64>,
    pub exit: Option<i32>,
    pub killed: bool,
    pub meta: Value,
    /// New lines since the cursor: [seq, stream (0 out, 1 err, 2 gui), text]
    pub lines: Vec<(u64, u8, String)>,
    /// Lines dropped before the cursor could read them
    pub skipped: bool,
}

fn push(job: &Mutex<Job>, stream: u8, text: String) {
    let mut j = job.lock().unwrap();
    let seq = j.next_seq;
    j.next_seq += 1;
    j.lines.push_back((seq, stream, text));
    if j.lines.len() > KEEP {
        j.lines.pop_front();
    }
}

/// Reads a stream into lines; a carriage return (progress redraws) also ends a line
fn pump(job: Arc<Mutex<Job>>, stream: u8, reader: impl Read + Send + 'static) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(reader);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let text = String::from_utf8_lossy(&buf);
                    for part in text.trim_end_matches(['\n', '\r']).split('\r') {
                        if !part.is_empty() {
                            push(&job, stream, part.to_string());
                        }
                    }
                }
            }
        }
    });
}

impl Jobs {
    pub fn spawn(&self, kind: &str, title: String, program: &Path, args: &[String], cwd: &Path, env: Vec<(String, String)>, meta: Value) -> Result<u64, String> {
        let mut child = settings::command(program)
            .args(args)
            .current_dir(cwd)
            .envs(env)
            // Rust tools print colors only to terminals, but say so anyway
            .env("CARGO_TERM_COLOR", "never")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not start {}: {e}", program.display()))?;
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n
        };
        let shown = std::iter::once(program.file_name().map_or_else(|| program.to_string_lossy(), |n| n.to_string_lossy()).into_owned())
            .chain(args.iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }))
            .collect::<Vec<_>>()
            .join(" ");
        let job = Arc::new(Mutex::new(Job { id, kind: kind.into(), title, command: shown, started: settings::now(), ended: None, exit: None, killed: false, meta, lines: VecDeque::new(), next_seq: 1 }));
        pump(job.clone(), 0, child.stdout.take().expect("piped"));
        pump(job.clone(), 1, child.stderr.take().expect("piped"));
        let child = Arc::new(Mutex::new(child));
        self.jobs.lock().unwrap().insert(id, job.clone());
        self.children.lock().unwrap().insert(id, child.clone());
        std::thread::spawn(move || {
            loop {
                let status = child.lock().unwrap().try_wait();
                match status {
                    Ok(Some(st)) => {
                        // Give the readers a moment to drain the pipes
                        std::thread::sleep(Duration::from_millis(150));
                        let mut j = job.lock().unwrap();
                        j.ended = Some(settings::now());
                        j.exit = st.code();
                        break;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                    Err(_) => {
                        job.lock().unwrap().ended = Some(settings::now());
                        break;
                    }
                }
            }
        });
        Ok(id)
    }

    pub fn poll(&self, cursors: &HashMap<u64, u64>) -> Vec<JobView> {
        let jobs: Vec<_> = self.jobs.lock().unwrap().values().cloned().collect();
        jobs.iter()
            .map(|j| {
                let j = j.lock().unwrap();
                let cursor = cursors.get(&j.id).copied().unwrap_or(0);
                let first = j.lines.front().map_or(j.next_seq, |l| l.0);
                let lines: Vec<_> = j.lines.iter().filter(|l| l.0 > cursor).take(PER_POLL).cloned().collect();
                JobView {
                    id: j.id,
                    kind: j.kind.clone(),
                    title: j.title.clone(),
                    command: j.command.clone(),
                    started: j.started,
                    ended: j.ended,
                    exit: j.exit,
                    killed: j.killed,
                    meta: j.meta.clone(),
                    lines,
                    skipped: cursor + 1 < first,
                }
            })
            .collect()
    }

    pub fn kill(&self, id: u64) -> Result<(), String> {
        let child = self.children.lock().unwrap().get(&id).cloned().ok_or("no such job")?;
        if let Some(j) = self.jobs.lock().unwrap().get(&id) {
            let mut j = j.lock().unwrap();
            if j.ended.is_some() {
                return Ok(());
            }
            j.killed = true;
        }
        child.lock().unwrap().kill().map_err(|e| e.to_string())
    }

    /// Forgets a finished job
    pub fn remove(&self, id: u64) {
        let done = self.jobs.lock().unwrap().get(&id).is_some_and(|j| j.lock().unwrap().ended.is_some());
        if done {
            self.jobs.lock().unwrap().remove(&id);
            self.children.lock().unwrap().remove(&id);
        }
    }

    /// Ends every job still running (when the GUI closes)
    pub fn kill_all(&self) {
        for c in self.children.lock().unwrap().values() {
            let _ = c.lock().unwrap().kill();
        }
    }
}

/// Starts one of the rlf apps from target/release with `args`
pub fn start_app(jobs: &Jobs, s: &Settings, app: &str, mut args: Vec<String>, title: String) -> Result<u64, String> {
    if !APPS.contains(&app) || app == "train" {
        return Err(format!("unknown app {app}"));
    }
    let root = s.require_root()?;
    let exe = settings::binary(&root, if app == "bot" { "rlf-bot" } else { app });
    if !exe.is_file() {
        return Err(format!("{app} is not built yet: build it on the Build page"));
    }
    let mut meta = serde_json::json!({ "app": app });
    if app == "eval" && !args.iter().any(|a| a == "--output") {
        // Reports go next to the candidate checkpoint, so its run page can list them
        let candidate = settings::resolve(&root, args.first().ok_or("eval needs a candidate")?);
        let dir = candidate.join("evals");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut stamp = settings::now() as u64;
        let mut out = dir.join(format!("eval-{stamp}.toml"));
        while out.exists() {
            stamp += 1;
            out = dir.join(format!("eval-{stamp}.toml"));
        }
        args.push("--output".into());
        args.push(settings::relative(&root, &out));
        meta["report"] = Value::from(settings::relative(&root, &out));
    }
    jobs.spawn(app, title, &exe, &args, &root, s.env(), meta)
}

/// `cargo build --release` of some apps
pub fn start_build(jobs: &Jobs, s: &Settings, apps: &[String]) -> Result<u64, String> {
    let root = s.require_root()?;
    if apps.is_empty() || apps.iter().any(|a| !APPS.contains(&a.as_str())) {
        return Err("choose apps to build".into());
    }
    let mut args = vec!["build".to_string(), "--release".into()];
    for a in apps {
        args.push("-p".into());
        args.push(a.clone());
    }
    let cargo = settings::which_program(&s.cargo());
    jobs.spawn("build", format!("Build {}", apps.join(", ")), &cargo, &args, &root, s.env(), serde_json::json!({ "apps": apps }))
}

/// Installs a tool the apps need: the RocketSim viewer, or the wandb package
pub fn start_install(jobs: &Jobs, s: &Settings, tool: &str) -> Result<u64, String> {
    let root = s.require_root().unwrap_or_else(|_| std::env::temp_dir());
    match tool {
        "viewer" => {
            let args: Vec<String> = ["install", "--locked", "rocketsim_viewer", "--version", "0.3.2"].map(String::from).to_vec();
            jobs.spawn("install", "Install rocketsim-viewer".into(), &settings::which_program(&s.cargo()), &args, &root, Vec::new(), Value::Null)
        }
        "wandb" => {
            let args: Vec<String> = ["-m", "pip", "install", "wandb"].map(String::from).to_vec();
            jobs.spawn("install", "Install wandb".into(), &settings::which_program(&s.python()), &args, &root, Vec::new(), Value::Null)
        }
        // Windows tools. Rust from rustup (the official installer); the rest through winget,
        // which asks for administrator rights itself.
        "rust" => {
            let script = "$ErrorActionPreference = 'Stop'; $p = Join-Path $env:TEMP 'rustup-init.exe'; Invoke-WebRequest -UseBasicParsing https://win.rustup.rs/x86_64 -OutFile $p; & $p -y --default-toolchain stable";
            let args: Vec<String> = ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script].map(String::from).to_vec();
            jobs.spawn("install", "Install Rust".into(), Path::new("powershell"), &args, &root, Vec::new(), Value::Null)
        }
        "msvc" => {
            let args: Vec<String> = [
                "install", "--id", "Microsoft.VisualStudio.2022.BuildTools", "-e", "--accept-package-agreements", "--accept-source-agreements",
                "--override", "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended",
            ]
            .map(String::from)
            .to_vec();
            jobs.spawn("install", "Install the C++ Build Tools".into(), Path::new("winget"), &args, &root, Vec::new(), Value::Null)
        }
        "cuda" => {
            let args: Vec<String> = ["install", "--id", "Nvidia.CUDA", "-e", "--accept-package-agreements", "--accept-source-agreements"].map(String::from).to_vec();
            jobs.spawn("install", "Install the CUDA toolkit".into(), Path::new("winget"), &args, &root, Vec::new(), Value::Null)
        }
        _ => Err(format!("unknown tool {tool}")),
    }
}
