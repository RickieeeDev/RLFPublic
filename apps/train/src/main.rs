//! Trains a Rocket League policy with PPO.
//!
//!   train <config.toml>
//!
//! Saves a checkpoint every `checkpoint_every` iterations (and on exit via a STOP file in the
//! checkpoint folder; a SAVE file there saves without stopping). Metrics go to `metrics.jsonl` in
//! the checkpoint folder, and to Weights & Biases when `[wandb]` is enabled.

mod history;
mod tui;
mod wandb;

use rlf_cuda::Gpu;
use rlf_env::*;
use rlf_nn::Activation;
use rlf_ppo::{AdaptiveLr, IterStats, PpoConfig, Trainer};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// -1 (the default) = a fresh random seed every run; 0 or more = fixed, reproducible run
    #[serde(default = "random_seed_marker")]
    seed: i64,
    #[serde(default = "default_meshes")]
    meshes: String,
    checkpoint_dir: String,
    #[serde(default = "default_ckpt_every")]
    checkpoint_every: u64,
    /// Additional iterations in this invocation, then save and exit. None runs until STOP/q.
    #[serde(default)]
    max_iterations: Option<u64>,
    #[serde(default = "yes")]
    resume: bool,
    #[serde(default = "default_tick_skip")]
    tick_skip: u32,
    #[serde(default)]
    threads: usize,
    /// Live full-screen dashboard (falls back to plain lines when output is not a terminal)
    #[serde(default = "yes")]
    tui: bool,
    /// Dashboard redraws per second (each one costs the terminal some CPU)
    #[serde(default = "default_tui_fps")]
    tui_fps: f32,
    /// Plain output (no dashboard): iterations per report
    #[serde(default = "default_report_every")]
    report_every: u64,
    arenas: Vec<ArenaGroup>,
    #[serde(default)]
    episodes: Episodes,
    #[serde(default)]
    rewards: rlf_env::reward_config::RewardConfig,
    #[serde(default)]
    ppo: Ppo,
    #[serde(default)]
    wandb: wandb::WandbConfig,
}

fn default_tui_fps() -> f32 {
    2.0
}

fn default_report_every() -> u64 {
    10
}

fn random_seed_marker() -> i64 {
    -1
}

fn default_meshes() -> String {
    "collision_meshes".into()
}
fn default_ckpt_every() -> u64 {
    20
}
fn default_tick_skip() -> u32 {
    8
}
fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArenaGroup {
    mode: String,
    blue: usize,
    orange: usize,
    count: usize,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Episodes {
    timeout_seconds: f32,
    no_touch_seconds: f32,
    kickoff_weight: f32,
    random_weight: f32,
    /// Seeded real warm-up in rollout-sized cohorts before the first collection.
    stagger_startup: bool,
}

impl Default for Episodes {
    fn default() -> Self {
        Self { timeout_seconds: 300.0, no_touch_seconds: 30.0, kickoff_weight: 1.0, random_weight: 1.0, stagger_startup: false }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Ppo {
    steps_per_iter: usize,
    epochs: usize,
    minibatch_size: usize,
    gamma: f32,
    gae_lambda: f32,
    clip: f32,
    ent_coef: f32,
    policy_lr: f32,
    value_lr: f32,
    max_grad_norm: f32,
    target_kl: Option<f32>,
    kl_check_minibatch: bool,
    continue_critic_after_kl: bool,
    fresh_gae: bool,
    shared_network: bool,
    shared_value_coef: f32,
    adaptive_policy_lr: bool,
    policy_lr_min: Option<f32>,
    policy_lr_max: Option<f32>,
    policy_hidden: Vec<usize>,
    value_hidden: Vec<usize>,
    activation: String,
    normalize_obs: bool,
    scale_rewards: bool,
    overlap: bool,
    pipeline: bool,
    cuda_graphs: bool,
}

impl Default for Ppo {
    fn default() -> Self {
        let d = PpoConfig::default();
        Self {
            steps_per_iter: d.steps_per_iter,
            epochs: d.epochs,
            minibatch_size: d.minibatch_size,
            gamma: d.gamma,
            gae_lambda: d.gae_lambda,
            clip: d.clip,
            ent_coef: d.ent_coef,
            policy_lr: d.policy_lr,
            value_lr: d.value_lr,
            max_grad_norm: d.max_grad_norm,
            target_kl: d.target_kl,
            kl_check_minibatch: d.kl_check_minibatch,
            continue_critic_after_kl: d.continue_critic_after_kl,
            fresh_gae: d.fresh_gae,
            shared_network: d.shared_network,
            shared_value_coef: d.shared_value_coef,
            adaptive_policy_lr: false,
            policy_lr_min: None,
            policy_lr_max: None,
            policy_hidden: d.policy_hidden,
            value_hidden: d.value_hidden,
            activation: "relu".into(),
            normalize_obs: d.normalize_obs,
            scale_rewards: d.scale_rewards,
            overlap: d.overlap,
            pipeline: d.pipeline,
            cuda_graphs: d.cuda_graphs,
        }
    }
}

/// A seed from the OS's randomness (std seeds its hasher keys from it), in 0..=i64::MAX so the
/// printed value can be written back into the config (TOML integers are signed 64-bit)
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    h.finish() >> 1
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

fn parse_activation(s: &str) -> Activation {
    match s.to_ascii_lowercase().as_str() {
        "relu" => Activation::Relu,
        "leaky_relu" => Activation::LeakyRelu(0.01),
        "tanh" => Activation::Tanh,
        _ => fail(format!("unknown activation '{s}' (relu, leaky_relu, tanh)")),
    }
}

/// 12345678 -> "12.35M", 259000 -> "259k"
fn si(x: f32) -> String {
    match x.abs() {
        v if v >= 1e9 => format!("{:.2}B", x / 1e9),
        v if v >= 1e6 => format!("{:.2}M", x / 1e6),
        v if v >= 1e3 => format!("{:.0}k", x / 1e3),
        _ => format!("{x:.0}"),
    }
}

fn hms(secs: f32) -> String {
    let s = secs as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// Steps per second of each part: collection (env + inference), consumption (training on them),
/// and overall (what the iteration actually achieved; with overlap the two parts run at once)
fn speeds(s: &IterStats) -> (f32, f32, f32) {
    let per = |secs: f32| if secs > 0.0 { s.steps as f32 / secs } else { 0.0 };
    (per(s.collect_secs), per(s.train_secs), per(s.iter_secs))
}

/// Report layout: label column, then fixed-width cells
const LABEL_W: usize = 11;
const CELL_W: usize = 23;
const REWARD_CELL_W: usize = 26;
const REWARDS_PER_ROW: usize = 3;
const REPORT_W: usize = 3 + LABEL_W + 4 * CELL_W;

/// Notes the report already counts (LR changes, KL stops), so plain output doesn't print them
fn is_routine_note(note: &str) -> bool {
    note.starts_with("policy LR ") || note.starts_with("PPO stop with KL ")
}

/// One report line: label, then cells padded to `width` (the last one unpadded)
fn report_row(label: &str, cells: &[String], width: usize) -> String {
    let mut out = format!("   {label:<LABEL_W$}");
    for (i, c) in cells.iter().enumerate() {
        if i + 1 == cells.len() {
            out += c;
        } else {
            out += &format!("{c:<width$}");
        }
    }
    out.trim_end().to_string()
}

/// The report over the last iterations: progress, speeds, games, learning, optimizer, rewards.
/// Means are over the iterations; episode length and blue return are weighted by episodes.
fn report(window: &[IterStats], tick_skip: u32, saved: Option<u64>, elapsed: f32, total_steps: u64) -> String {
    let (first, last) = (window[0].iteration, window[window.len() - 1].iteration);
    let n = window.len() as f32;
    let sum = |f: fn(&IterStats) -> f32| window.iter().map(f).sum::<f32>();
    let mean = |f: fn(&IterStats) -> f32| sum(f) / n;
    let fmax = |f: fn(&IterStats) -> f32| window.iter().map(f).fold(f32::NEG_INFINITY, f32::max);
    let fmin = |f: fn(&IterStats) -> f32| window.iter().map(f).fold(f32::INFINITY, f32::min);

    let steps = sum(|s| s.steps as f32);
    let (iter_t, collect_t, train_t) = (sum(|s| s.iter_secs), sum(|s| s.collect_secs), sum(|s| s.train_secs));
    let overall = steps / iter_t;
    let limit = if collect_t >= train_t { "collection-bound" } else { "training-bound" };
    let to_next_b = ((total_steps / 1_000_000_000 + 1) * 1_000_000_000 - total_steps) as f32 / overall;

    let weighted = |f: fn(&IterStats) -> Option<f32>| {
        let w: f32 = window.iter().filter_map(|s| f(s).map(|v| v * s.episodes as f32)).sum();
        let e: usize = window.iter().filter(|s| f(s).is_some()).map(|s| s.episodes).sum();
        (e > 0).then(|| w / e as f32)
    };
    let ep_len = weighted(|s| s.mean_episode_length).map_or("-".into(), |l| format!("{:.1}s", l * tick_skip as f32 / 120.0));
    let blue = weighted(|s| s.mean_blue_return).map_or("-".into(), |r| format!("{r:+.1}"));
    let blues: Vec<f32> = window.iter().filter_map(|s| s.mean_blue_return).collect();
    let blue_range = if blues.is_empty() {
        "-".to_string()
    } else {
        let (lo, hi) = blues.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &b| (lo.min(b), hi.max(b)));
        format!("{lo:+.0} … {hi:+.0}")
    };
    let goals_blue: usize = window.iter().map(|s| s.goals_blue).sum();
    let goals_orange: usize = window.iter().map(|s| s.goals_orange).sum();
    let episodes: usize = window.iter().map(|s| s.episodes).sum();

    let policy_updates: usize = window.iter().map(|s| s.policy_minibatches_run).sum();
    let value_updates: usize = window.iter().map(|s| s.value_minibatches_run).sum();
    let kl_stops = window.iter().filter(|s| s.kl_stopped).count();
    let lr_changes = window.windows(2).filter(|w| w[0].policy_lr != w[1].policy_lr).count();
    let (lr_lo, lr_hi) = (fmin(|s| s.policy_lr), fmax(|s| s.policy_lr));
    let lr = if lr_lo == lr_hi { format!("lr {lr_lo:.2e}") } else { format!("lr {lr_lo:.2e} … {lr_hi:.2e}") };

    let title = format!("━━ iterations {first} – {last} ");
    let game = if episodes == 0 {
        report_row("game", &["no finished episodes".into()], CELL_W)
    } else {
        report_row("game", &[format!("episode {ep_len}"), format!("goals {goals_blue} – {goals_orange}"), format!("blue {blue}"), format!("range {blue_range}")], CELL_W)
    };
    let mut lines = vec![
        String::new(),
        format!("{title}{}", "━".repeat(REPORT_W.saturating_sub(title.chars().count()))),
        String::new(),
        report_row(
            "progress",
            &[format!("{} steps", si(total_steps as f32)), format!("elapsed {}", hms(elapsed)), format!("next 1B in {}", hms(to_next_b)), saved.map_or(String::new(), |i| format!("saved at {i}"))],
            CELL_W,
        ),
        report_row("speed", &[format!("{} sps", si(overall)), format!("collect {}", si(steps / collect_t)), format!("train {}", si(steps / train_t)), limit.into()], CELL_W),
        String::new(),
        game,
        report_row(
            "learn",
            &[
                format!("entropy {:.3}", mean(|s| s.policy.entropy)),
                format!("kl {:.4}", mean(|s| s.policy.approx_kl)),
                format!("kl max {:.4}", fmax(|s| s.policy.approx_kl)),
                format!("clip {:.1}%", mean(|s| s.policy.clip_frac) * 100.0),
            ],
            CELL_W,
        ),
        report_row("value", &[format!("loss {:.3}", mean(|s| s.value_loss)), format!("explained {:.2}", mean(|s| s.explained_variance))], CELL_W),
        report_row(
            "optimizer",
            &[format!("updates {policy_updates} / {value_updates}"), format!("KL stops {kl_stops} / {}", window.len()), format!("lr changes {lr_changes}"), lr],
            CELL_W,
        ),
    ];
    if let Some(last) = window.last().filter(|s| !s.reward_components.is_empty()) {
        lines.push(String::new());
        let cells: Vec<String> = last.reward_components.iter().map(|(name, v)| format!("{name:<13} {v:+.4}")).collect();
        for (i, row) in cells.chunks(REWARDS_PER_ROW).enumerate() {
            lines.push(report_row(if i == 0 { "rewards" } else { "" }, row, REWARD_CELL_W));
        }
    }
    lines.join("\n")
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| fail("usage: train <config.toml>"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let cfg: Config = toml::from_str(&text).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    if cfg.tick_skip == 0 || cfg.checkpoint_every == 0 || cfg.report_every == 0 || cfg.max_iterations == Some(0) {
        fail("tick_skip, checkpoint_every, report_every and max_iterations must be positive");
    }
    if ![cfg.episodes.timeout_seconds, cfg.episodes.no_touch_seconds].iter().all(|s| s.is_finite() && *s > 0.0) {
        fail("episode timeouts must be positive and finite");
    }
    if cfg.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build_global().unwrap();
    }

    let mut configs = Vec::new();
    for g in &cfg.arenas {
        let mode = parse_mode(&g.mode).unwrap_or_else(|| fail(format!("unknown mode '{}'", g.mode)));
        for _ in 0..g.count {
            configs.push(EnvConfig { mode, blue: g.blue, orange: g.orange, tick_skip: cfg.tick_skip });
        }
    }
    if configs.is_empty() {
        fail("no arenas configured");
    }
    let steps_per_sec = 120.0 / cfg.tick_skip as f32;
    let e = &cfg.episodes;
    let mut setters: Vec<(Box<dyn StateSetter>, f32)> = Vec::new();
    if e.kickoff_weight > 0.0 {
        setters.push((Box::new(KickoffSetter), e.kickoff_weight));
    }
    if e.random_weight > 0.0 {
        setters.push((Box::new(RandomSetter::default()), e.random_weight));
    }
    if setters.is_empty() {
        fail("episodes: at least one of kickoff_weight / random_weight must be > 0");
    }
    let components = EnvComponents {
        obs: Arc::new(DefaultObs),
        actions: Arc::new(DiscreteActions::new()),
        reward: Box::new(cfg.rewards.build()),
        terminals: vec![
            Box::new(GoalScored),
            Box::new(Timeout::new((e.timeout_seconds * steps_per_sec).ceil() as u32)),
            Box::new(NoTouchTimeout::new((e.no_touch_seconds * steps_per_sec).ceil() as u32)),
        ],
        setter: Box::new(WeightedSetter::new(setters)),
    };
    let (seed, seed_kind) = match cfg.seed {
        -1 => (random_seed(), "random"),
        s if s >= 0 => (s as u64, "fixed"),
        s => fail(format!("seed must be -1 (random) or 0 or more, got {s}")),
    };
    let mut pool = EnvPool::new(&configs, components, &cfg.meshes, seed).unwrap_or_else(|e| fail(e));
    if e.stagger_startup {
        let stride = u32::try_from(cfg.ppo.steps_per_iter).ok().filter(|&n| n > 0).unwrap_or_else(|| fail("steps_per_iter must fit a positive u32 for staggering"));
        let horizon = (e.no_touch_seconds.min(e.timeout_seconds) * steps_per_sec).ceil() as u32;
        pool.stagger_next_reset(horizon, stride, seed ^ 0x5354_4147_4745_52);
    }

    let p = &cfg.ppo;
    let ppo = PpoConfig {
        steps_per_iter: p.steps_per_iter,
        epochs: p.epochs,
        minibatch_size: p.minibatch_size,
        gamma: p.gamma,
        gae_lambda: p.gae_lambda,
        clip: p.clip,
        ent_coef: p.ent_coef,
        policy_lr: p.policy_lr,
        value_lr: p.value_lr,
        max_grad_norm: p.max_grad_norm,
        target_kl: p.target_kl,
        kl_check_minibatch: p.kl_check_minibatch,
        continue_critic_after_kl: p.continue_critic_after_kl,
        fresh_gae: p.fresh_gae,
        shared_network: p.shared_network,
        shared_value_coef: p.shared_value_coef,
        adaptive_policy_lr: p.adaptive_policy_lr.then_some(AdaptiveLr {
            min: p.policy_lr_min.unwrap_or(p.policy_lr * 0.1),
            max: p.policy_lr_max.unwrap_or(p.policy_lr * 3.0),
        }),
        policy_hidden: p.policy_hidden.clone(),
        value_hidden: p.value_hidden.clone(),
        activation: parse_activation(&p.activation),
        normalize_obs: p.normalize_obs,
        scale_rewards: p.scale_rewards,
        normalize_advantages: true,
        overlap: p.overlap,
        pipeline: p.pipeline,
        cuda_graphs: p.cuda_graphs,
        seed,
    };
    let gpu = Gpu::new(0).unwrap_or_else(|e| fail(format!("CUDA GPU required: {e}")));
    let (n_envs, n_agents, obs_dim, n_actions) = (pool.num_envs(), pool.num_agents(), pool.obs_dim(), pool.num_actions());
    let mut trainer = Trainer::new(pool, ppo, &gpu);
    let ckpt = PathBuf::from(&cfg.checkpoint_dir);
    let mut startup = Vec::new();
    if e.stagger_startup {
        let st = trainer.collector.env.startup_stats();
        startup.push(format!("staggered startup: {} arena decisions / {} agent decisions (excluded from training counters); partial episodes excluded from return/length means, all ends counted", st.arena_steps, st.agent_steps));
    }
    let resumed = cfg.resume && rlf_ppo::checkpoint::has_checkpoint(&ckpt);
    if resumed {
        let notes = trainer.load(&ckpt).unwrap_or_else(|e| fail(format!("resuming from {}: {e}", ckpt.display())));
        startup.push(format!("resumed {} at iteration {} ({} steps)", ckpt.display(), trainer.iteration, si(trainer.total_steps as f32)));
        startup.extend(notes.into_iter().map(|n| format!("note: {n}")));
    } else {
        startup.push(format!("new run, checkpoints go to {}", ckpt.display()));
    }
    std::fs::create_dir_all(&ckpt).unwrap_or_else(|e| fail(e));
    // A copy of the config next to the checkpoint: play shows the rewards with it, and uses its
    // tick_skip
    if let Err(e) = std::fs::write(ckpt.join("train_config.toml"), &text) {
        startup.push(format!("note: could not copy the config into {}: {e}", ckpt.display()));
    }
    let stop = ckpt.join("STOP");
    let save_request = ckpt.join("SAVE");
    // Left over from a run that ended before it could act on them
    let _ = std::fs::remove_file(&save_request);
    let steps_per_iter = trainer.cfg.steps_per_iter * n_agents;
    startup.push(format!("seed {seed} ({seed_kind}; put `seed = {seed}` in the config to repeat this run)"));
    if trainer.learner.is_shared() {
        startup.push(format!("shared actor/critic trunk: one Adam, joint gradient clipping, value coefficient {}", p.shared_value_coef));
    }

    let arena_groups: Vec<String> = cfg.arenas.iter().map(|g| format!("{}x {} {}v{}", g.count, g.mode, g.blue, g.orange)).collect();
    let (mut history, note) = history::History::open(&ckpt);
    startup.extend(note);
    let note = history.start(serde_json::json!({
        "config": path, "gpu": gpu.name, "arenas": arena_groups.join(" + "), "num_arenas": n_envs, "agents": n_agents,
        "obs_dim": obs_dim, "actions": n_actions, "policy_dims": trainer.learner.policy_dims(), "value_dims": trainer.learner.value_dims(),
        "shared_network": trainer.learner.is_shared(), "steps_per_iter": steps_per_iter, "epochs": trainer.cfg.epochs,
        "overlap": trainer.cfg.overlap, "seed": seed, "seed_kind": seed_kind, "tick_skip": cfg.tick_skip,
        "resumed": resumed, "iteration": trainer.iteration, "total_steps": trainer.total_steps,
    }));
    startup.extend(note);

    let mut wb = None;
    if cfg.wandb.enabled {
        // The whole config file, plus what it resolved to
        let mut run_config = toml::from_str::<toml::Value>(&text).ok().and_then(|v| serde_json::to_value(v).ok()).unwrap_or_default();
        if let Some(obj) = run_config.as_object_mut() {
            obj.insert(
                "resolved".into(),
                serde_json::json!({
                    "seed": seed, "agents": n_agents, "arenas": n_envs, "obs_dim": obs_dim, "actions": n_actions,
                    "steps_per_iter": steps_per_iter, "gpu": gpu.name,
                    "policy_dims": trainer.learner.policy_dims(), "value_dims": trainer.learner.value_dims(),
                    "shared_network": trainer.learner.is_shared(), "shared_value_coef": p.shared_value_coef,
                }),
            );
        }
        match wandb::Wandb::start(&cfg.wandb, &ckpt, resumed, cfg.tick_skip, run_config) {
            Ok((w, info)) => {
                startup.push(info);
                wb = Some(w);
            }
            Err(e) => startup.push(format!("wandb off: {e}")),
        }
    }

    let use_tui = cfg.tui && std::io::IsTerminal::is_terminal(&std::io::stdout());
    let controls = Arc::new(tui::Controls::default());
    let ui = if use_tui {
        let info = tui::RunInfo {
            config: path.clone(),
            gpu: gpu.name.clone(),
            arenas: arena_groups.join(" + "),
            agents: n_agents,
            policy: format!("{:?}", trainer.learner.policy_dims()),
            value: format!("{:?}", trainer.learner.value_dims()),
            steps_per_iter,
            epochs: trainer.cfg.epochs,
            overlap: trainer.cfg.overlap,
            seed: format!("{seed} ({seed_kind})"),
            checkpoint: ckpt.display().to_string(),
            tick_skip: cfg.tick_skip,
        };
        match tui::Tui::start(info, controls.clone(), cfg.tui_fps) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("could not start the dashboard ({e}), using plain output");
                None
            }
        }
    } else {
        None
    };

    if let Some(ui) = &ui {
        for l in startup {
            ui.log(l);
        }
        if trainer.cfg.overlap {
            ui.log("speeds = work done this iteration; games, rewards and learning = the rollout trained on (collected the iteration before)".to_string());
        }
    } else {
        println!("rlf training ({path})");
        println!("  gpu       {}", gpu.name);
        println!("  arenas    {n_envs} ({n_agents} agents), obs {obs_dim}, {n_actions} actions, tick skip {}", cfg.tick_skip);
        println!("  networks  {}: policy {:?}, value {:?}", if trainer.learner.is_shared() { "shared" } else { "separate" }, trainer.learner.policy_dims(), trainer.learner.value_dims());
        println!("  rollout   {} steps per iteration, {} epochs, overlap {}", si(steps_per_iter as f32), trainer.cfg.epochs, if trainer.cfg.overlap { "on" } else { "off" });
        for l in &startup {
            println!("  {l}");
        }
        println!("  output    {} (create a file named STOP there to save and exit)", ckpt.display());
        println!("  report    every {} iterations, means over them: goals = blue – orange, blue = blue team mean return,", cfg.report_every);
        println!("            updates = actor / critic minibatches, rewards = mean raw value per step");
        if trainer.cfg.overlap {
            println!("            speeds = work done in the iterations; games, rewards and learning = the rollouts trained on (collected one iteration earlier)");
        }
    }

    let started = std::time::Instant::now();
    let mut window: Vec<IterStats> = Vec::new();
    let mut window_saved: Option<u64> = None;
    let mut iterations_run = 0u64;
    loop {
        let s = trainer.iterate();
        iterations_run += 1;
        if let Some(note) = wb.as_mut().and_then(|w| w.log(&s)) {
            match &ui {
                Some(ui) => ui.log(note),
                None => println!("  note: {note}"),
            }
        }
        let stopping = stop.exists() || controls.stop.load(std::sync::atomic::Ordering::Relaxed) || cfg.max_iterations.is_some_and(|n| iterations_run >= n);
        let save_now = controls.save_now.swap(false, std::sync::atomic::Ordering::Relaxed) || std::fs::remove_file(&save_request).is_ok();
        let mut saved = false;
        if s.iteration % cfg.checkpoint_every == 0 || stopping || save_now {
            match trainer.save(&ckpt) {
                Ok(()) => saved = true,
                Err(e) => match &ui {
                    Some(ui) => ui.log(format!("checkpoint FAILED: {e}")),
                    None => eprintln!("  checkpoint FAILED: {e}"),
                },
            }
        }
        // The iteration's notes, plus one if the history could not be written
        let mut notes = s.notes.clone();
        notes.extend(history.iter(&s, cfg.tick_skip, saved));
        for note in &s.notes {
            notes.extend(history.note(note));
        }
        for note in &notes {
            match &ui {
                Some(ui) => ui.log(note.clone()),
                None if is_routine_note(note) => {}
                None => println!("  note: {note}"),
            }
        }
        match &ui {
            Some(ui) => {
                let _ = ui.tx.send(tui::Msg::Iter(Box::new(s), saved));
            }
            None => {
                if saved {
                    window_saved = Some(s.iteration);
                }
                window.push(s);
                if window.len() as u64 >= cfg.report_every || stopping {
                    println!("{}", report(&window, cfg.tick_skip, window_saved, started.elapsed().as_secs_f32(), trainer.total_steps));
                    window.clear();
                    window_saved = None;
                }
            }
        }
        if stopping {
            let _ = std::fs::remove_file(&stop);
            if saved {
                let _ = history.stop(trainer.iteration, trainer.total_steps);
            }
            if let Some(ui) = ui {
                ui.finish();
            }
            if let Some(w) = wb {
                println!("wandb: uploading the last metrics...");
                w.finish();
            }
            if !saved {
                fail("could not save the final checkpoint");
            }
            println!("saved to {} at iteration {} ({} steps), exiting", ckpt.display(), trainer.iteration, si(trainer.total_steps as f32));
            break;
        }
    }
}
