//! Trains a Rocket League policy with PPO.
//!
//!   train <config.toml>
//!
//! Saves a checkpoint every `checkpoint_every` iterations (and on exit via a STOP file in the
//! checkpoint folder). Metrics go to Weights & Biases when `[wandb]` is enabled.

mod tui;
mod wandb;

use rlf_cuda::Gpu;
use rlf_env::reward::*;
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
    arenas: Vec<ArenaGroup>,
    #[serde(default)]
    episodes: Episodes,
    #[serde(default)]
    rewards: Rewards,
    #[serde(default)]
    ppo: Ppo,
    #[serde(default)]
    wandb: wandb::WandbConfig,
}

fn default_tui_fps() -> f32 {
    2.0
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

/// One reward's setting: a plain weight (`touch = 10.0`, team shaping from `team_spirit` /
/// `opp_scale` in [rewards]), or its own shaping as `[weight, team_spirit, opp_scale]`
/// (`touch = [10.0, 0.3, 0.5]`)
#[derive(Clone, Copy)]
struct RewardSpec {
    weight: f32,
    shaping: Option<TeamShaping>,
}

impl RewardSpec {
    const fn weight(weight: f32) -> Self {
        Self { weight, shaping: None }
    }
}

impl<'de> Deserialize<'de> for RewardSpec {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Weight(f32),
            Shaped(Vec<f32>),
        }
        let msg = "a weight (touch = 10.0) or [weight, team_spirit, opp_scale] (touch = [10.0, 0.3, 0.5])";
        match Raw::deserialize(d).map_err(|_| serde::de::Error::custom(format!("expected {msg}")))? {
            Raw::Weight(weight) => Ok(Self::weight(weight)),
            Raw::Shaped(v) if v.len() == 3 => Ok(Self { weight: v[0], shaping: Some(TeamShaping::new(v[1], v[2])) }),
            Raw::Shaped(v) => Err(serde::de::Error::custom(format!("got {} numbers, expected {msg}", v.len()))),
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Rewards {
    /// Default team shaping, for rewards given as a plain weight
    team_spirit: f32,
    opp_scale: f32,
    goal: RewardSpec,
    touch: RewardSpec,
    touch_height_bonus: f32,
    vel_to_ball: RewardSpec,
    ball_to_goal: RewardSpec,
    face_ball: RewardSpec,
    speed: RewardSpec,
    save_boost: RewardSpec,
    boost_pickup: RewardSpec,
    demo: RewardSpec,
    air: RewardSpec,
}

impl Default for Rewards {
    fn default() -> Self {
        Self {
            team_spirit: 0.0,
            opp_scale: 1.0,
            goal: RewardSpec::weight(10.0),
            touch: RewardSpec::weight(0.5),
            touch_height_bonus: 0.0,
            vel_to_ball: RewardSpec::weight(0.05),
            ball_to_goal: RewardSpec::weight(0.1),
            face_ball: RewardSpec::weight(0.01),
            speed: RewardSpec::weight(0.0),
            save_boost: RewardSpec::weight(0.0),
            boost_pickup: RewardSpec::weight(0.0),
            demo: RewardSpec::weight(0.0),
            air: RewardSpec::weight(0.0),
        }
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

fn build_reward(r: &Rewards) -> CombinedReward {
    let mut parts: Vec<(RewardSpec, Box<dyn RewardFn>)> = Vec::new();
    let mut add = |spec: RewardSpec, f: Box<dyn RewardFn>| {
        if spec.weight != 0.0 {
            parts.push((spec, f));
        }
    };
    add(r.goal, Box::new(GoalReward::default()));
    add(r.touch, Box::new(TouchBallReward { height_bonus: r.touch_height_bonus }));
    add(r.vel_to_ball, Box::new(VelocityToBallReward));
    add(r.ball_to_goal, Box::new(BallToGoalReward));
    add(r.face_ball, Box::new(FaceBallReward));
    add(r.speed, Box::new(SpeedReward));
    add(r.save_boost, Box::new(SaveBoostReward));
    add(r.boost_pickup, Box::new(BoostPickupReward::default()));
    add(r.demo, Box::new(DemoReward::default()));
    add(r.air, Box::new(AirReward));
    let combined = CombinedReward::new(Vec::new()).with_team_shaping(r.team_spirit, r.opp_scale);
    parts.into_iter().fold(combined, |c, (spec, f)| c.with_part(f, spec.weight, spec.shaping))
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

/// Iterations between table headers
const HEADER_EVERY: u64 = 20;
/// Iterations per summary line
const SUMMARY_EVERY: u64 = 10;

fn table_header() -> String {
    let cols = format!(
        "{:>6}  {:>7}  {:>6}  {:>7}  {:>6}  {:>7}  {:>7}  {:>6}  {:>5}  {:>6}  {:>5}",
        "iter", "steps", "sps", "ep len", "goals", "blue", "entropy", "kl", "clip", "v loss", "expl"
    );
    format!("\n{cols}\n{}", "-".repeat(cols.len()))
}

/// One aligned row per iteration
fn table_row(s: &IterStats, tick_skip: u32, saved: bool) -> String {
    let (_, _, overall) = speeds(s);
    let length = s.mean_episode_length.map_or("-".into(), |l| format!("{:.1}s", l * tick_skip as f32 / 120.0));
    let goals = if s.episodes == 0 { "-".to_string() } else { format!("{}-{}", s.goals_blue, s.goals_orange) };
    let blue = s.mean_blue_return.map_or("-".into(), |r| format!("{r:+.2}"));
    format!(
        "{:>6}  {:>7}  {:>6}  {:>7}  {:>6}  {:>7}  {:>7.3}  {:>6.4}  {:>4.1}%  {:>6.3}  {:>5.2}{}",
        s.iteration,
        si(s.total_steps as f32),
        si(overall),
        length,
        goals,
        blue,
        s.policy.entropy,
        s.policy.approx_kl,
        s.policy.clip_frac * 100.0,
        s.value_loss,
        s.explained_variance,
        if saved { "  saved" } else { "" }
    )
}

/// Averages over the last iterations: speeds, what limits them, elapsed time, reward parts
fn summary(window: &[IterStats], elapsed: f32, total_steps: u64) -> String {
    let steps: f32 = window.iter().map(|s| s.steps as f32).sum();
    let sum = |f: fn(&IterStats) -> f32| window.iter().map(f).sum::<f32>();
    let (iter_t, collect_t, train_t) = (sum(|s| s.iter_secs), sum(|s| s.collect_secs), sum(|s| s.train_secs));
    let overall = steps / iter_t;
    let limit = if collect_t >= train_t { "collection" } else { "training" };
    let to_next_b = ((total_steps / 1_000_000_000 + 1) * 1_000_000_000 - total_steps) as f32 / overall;
    let mut out = format!(
        "  >> {} sps (collect {}, train {}, {limit}-bound) | {} elapsed | next 1B steps in {}",
        si(overall),
        si(steps / collect_t),
        si(steps / train_t),
        hms(elapsed),
        hms(to_next_b)
    );
    if let Some(last) = window.last().filter(|s| !s.reward_components.is_empty()) {
        let parts: Vec<String> = last.reward_components.iter().map(|(n, v)| format!("{n} {v:+.4}")).collect();
        out += &format!("\n  >> rewards per step: {}", parts.join("  "));
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| fail("usage: train <config.toml>"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let cfg: Config = toml::from_str(&text).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    if cfg.tick_skip == 0 || cfg.checkpoint_every == 0 || cfg.max_iterations == Some(0) {
        fail("tick_skip, checkpoint_every and max_iterations must be positive");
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
        reward: Box::new(build_reward(&cfg.rewards)),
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
    let stop = ckpt.join("STOP");
    let steps_per_iter = trainer.cfg.steps_per_iter * n_agents;
    startup.push(format!("seed {seed} ({seed_kind}; put `seed = {seed}` in the config to repeat this run)"));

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
                    "policy_dims": trainer.learner.policy.mlp.dims(), "value_dims": trainer.learner.value.mlp.dims(),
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
        let mut groups: Vec<String> = Vec::new();
        for g in &cfg.arenas {
            groups.push(format!("{}x {} {}v{}", g.count, g.mode, g.blue, g.orange));
        }
        let info = tui::RunInfo {
            config: path.clone(),
            gpu: gpu.name.clone(),
            arenas: groups.join(" + "),
            agents: n_agents,
            policy: format!("{:?}", trainer.learner.policy.mlp.dims()),
            value: format!("{:?}", trainer.learner.value.mlp.dims()),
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
        println!("  networks  policy {:?}, value {:?}", trainer.learner.policy.mlp.dims(), trainer.learner.value.mlp.dims());
        println!("  rollout   {} steps per iteration, {} epochs, overlap {}", si(steps_per_iter as f32), trainer.cfg.epochs, if trainer.cfg.overlap { "on" } else { "off" });
        for l in &startup {
            println!("  {l}");
        }
        println!("  output    {} (create a file named STOP there to save and exit)", ckpt.display());
        println!("  columns   ep len = mean episode length (game time), goals = blue-orange, blue = blue team mean return,");
        println!("            kl / clip = policy change per update, v loss / expl = value loss and explained variance");
        if trainer.cfg.overlap {
            println!("            speeds = work done this iteration; games, rewards and losses = the rollout trained on (collected the iteration before)");
        }
    }

    let started = std::time::Instant::now();
    let mut window: Vec<IterStats> = Vec::new();
    let mut rows = 0u64;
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
        let save_now = controls.save_now.swap(false, std::sync::atomic::Ordering::Relaxed);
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
        for note in &s.notes {
            match &ui {
                Some(ui) => ui.log(note.clone()),
                None => println!("  note: {note}"),
            }
        }
        match &ui {
            Some(ui) => {
                let _ = ui.tx.send(tui::Msg::Iter(Box::new(s), saved));
            }
            None => {
                if rows % HEADER_EVERY == 0 {
                    println!("{}", table_header());
                }
                println!("{}", table_row(&s, cfg.tick_skip, saved));
                rows += 1;
                window.push(s);
                if window.len() as u64 >= SUMMARY_EVERY {
                    println!("{}", summary(&window, started.elapsed().as_secs_f32(), trainer.total_steps));
                    window.clear();
                }
            }
        }
        if stopping {
            let _ = std::fs::remove_file(&stop);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewards_accept_a_weight_or_weight_with_shaping() {
        let r: Rewards = toml::from_str("opp_scale = 1.0
goal = 250
touch = [10.0, 0.3, 0.5]").unwrap();
        assert_eq!((r.goal.weight, r.goal.shaping), (250.0, None));
        assert_eq!((r.touch.weight, r.touch.shaping), (10.0, Some(TeamShaping::new(0.3, 0.5))));
        let err = toml::from_str::<Rewards>("touch = [10.0, 0.3]").err().expect("two numbers must be rejected").to_string();
        assert!(err.contains("[weight, team_spirit, opp_scale]"), "{err}");
    }
}
