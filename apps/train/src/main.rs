//! Trains a Rocket League policy with PPO.
//!
//!   train <config.toml>
//!
//! Saves a checkpoint every `checkpoint_every` iterations (and on exit via a STOP file in the
//! checkpoint folder), and appends one row per iteration to metrics.csv there.

use rlf_cuda::Gpu;
use rlf_env::reward::*;
use rlf_env::*;
use rlf_nn::Activation;
use rlf_ppo::{IterStats, PpoConfig, Trainer};
use serde::Deserialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default)]
    seed: u64,
    #[serde(default = "default_meshes")]
    meshes: String,
    checkpoint_dir: String,
    #[serde(default = "default_ckpt_every")]
    checkpoint_every: u64,
    #[serde(default = "yes")]
    resume: bool,
    #[serde(default = "default_tick_skip")]
    tick_skip: u32,
    #[serde(default)]
    threads: usize,
    arenas: Vec<ArenaGroup>,
    #[serde(default)]
    episodes: Episodes,
    #[serde(default)]
    rewards: Rewards,
    #[serde(default)]
    ppo: Ppo,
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
}

impl Default for Episodes {
    fn default() -> Self {
        Self { timeout_seconds: 300.0, no_touch_seconds: 30.0, kickoff_weight: 1.0, random_weight: 1.0 }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Rewards {
    team_spirit: f32,
    opp_scale: f32,
    goal: f32,
    touch: f32,
    touch_height_bonus: f32,
    vel_to_ball: f32,
    ball_to_goal: f32,
    face_ball: f32,
    speed: f32,
    save_boost: f32,
    boost_pickup: f32,
    demo: f32,
    air: f32,
}

impl Default for Rewards {
    fn default() -> Self {
        Self {
            team_spirit: 0.0,
            opp_scale: 1.0,
            goal: 10.0,
            touch: 0.5,
            touch_height_bonus: 0.0,
            vel_to_ball: 0.05,
            ball_to_goal: 0.1,
            face_ball: 0.01,
            speed: 0.0,
            save_boost: 0.0,
            boost_pickup: 0.0,
            demo: 0.0,
            air: 0.0,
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
    policy_hidden: Vec<usize>,
    value_hidden: Vec<usize>,
    activation: String,
    normalize_obs: bool,
    scale_rewards: bool,
    overlap: bool,
    pipeline: bool,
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
            policy_hidden: d.policy_hidden,
            value_hidden: d.value_hidden,
            activation: "relu".into(),
            normalize_obs: d.normalize_obs,
            scale_rewards: d.scale_rewards,
            overlap: d.overlap,
            pipeline: d.pipeline,
        }
    }
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

fn build_reward(r: &Rewards) -> CombinedReward {
    let mut parts: Vec<(Box<dyn RewardFn>, f32)> = Vec::new();
    let mut add = |w: f32, f: Box<dyn RewardFn>| {
        if w != 0.0 {
            parts.push((f, w));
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
    CombinedReward::new(parts).with_team_shaping(r.team_spirit, r.opp_scale)
}

fn parse_activation(s: &str) -> Activation {
    match s.to_ascii_lowercase().as_str() {
        "relu" => Activation::Relu,
        "leaky_relu" => Activation::LeakyRelu(0.01),
        "tanh" => Activation::Tanh,
        _ => fail(format!("unknown activation '{s}' (relu, leaky_relu, tanh)")),
    }
}

fn opt(v: Option<f32>, prec: usize) -> String {
    v.map_or("-".into(), |x| format!("{x:.prec$}"))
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

/// One compact block per iteration: speed, games, learning (and reward parts when given)
fn report(s: &IterStats, tick_skip: u32, max_epochs: usize, elapsed: f32, rewards: bool) -> String {
    let (collect, consume, overall) = speeds(s);
    let limit = if s.collect_secs >= s.train_secs { "collection" } else { "training" };
    let mut out = format!("-- it {} -- {} steps -- {} sps -- {} --\n", s.iteration, si(s.total_steps as f32), si(overall), hms(elapsed));
    out += &format!(
        "  speed     collect {:>5} sps ({:.2}s: env {:.2}s, nn {:.2}s)  consume {:>5} sps ({:.2}s)  overall {:>5} sps ({:.2}s, {limit}-bound)\n",
        si(collect),
        s.collect_secs,
        s.collect_env_secs,
        s.collect_infer_secs,
        si(consume),
        s.train_secs,
        si(overall),
        s.iter_secs
    );
    let length = s.mean_episode_length.map_or("-".into(), |l| format!("{:.1}s", l * tick_skip as f32 / 120.0));
    let blue = s.mean_blue_return.map_or("-".into(), |r| format!("{r:+.2}"));
    out += &format!(
        "  games     {} episodes, {} long, goals {}-{} (blue-orange), blue return {}\n",
        s.episodes, length, s.goals_blue, s.goals_orange, blue
    );
    out += &format!(
        "  learning  entropy {:.3}  kl {:.4}  clip {:.1}%  value loss {:.3}  explained {:.2}  epochs {}/{}",
        s.policy.entropy,
        s.policy.approx_kl,
        s.policy.clip_frac * 100.0,
        s.value_loss,
        s.explained_variance,
        s.epochs_run,
        max_epochs
    );
    if rewards && !s.reward_components.is_empty() {
        let parts: Vec<String> = s.reward_components.iter().map(|(n, v)| format!("{n} {v:+.4}")).collect();
        out += &format!("\n  rewards   {}  (mean per step, unweighted)", parts.join("  "));
    }
    out
}

fn append_csv(path: &Path, s: &IterStats) {
    let new = !path.exists();
    let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
    if new {
        let mut h = String::from("iteration,total_steps,sps,collect_sps,consume_sps,iter_secs,collect_secs,collect_env_secs,collect_nn_secs,collect_norm_secs,collect_gpu_secs,collect_sample_secs,train_secs,episodes,mean_return,blue_return,mean_length,goals_blue,goals_orange,policy_loss,entropy,approx_kl,clip_frac,value_loss,explained_variance,epochs");
        for (name, _) in &s.reward_components {
            h.push_str(&format!(",reward_{name}"));
        }
        let _ = writeln!(f, "{h}");
    }
    let (collect_sps, consume_sps, sps) = speeds(s);
    let mut row = format!(
        "{},{},{:.0},{:.0},{:.0},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        s.iteration,
        s.total_steps,
        sps,
        collect_sps,
        consume_sps,
        s.iter_secs,
        s.collect_secs,
        s.collect_env_secs,
        s.collect_infer_secs,
        s.collect_norm_secs,
        s.collect_gpu_secs,
        s.collect_sample_secs,
        s.train_secs,
        s.episodes,
        opt(s.mean_episode_return, 5),
        opt(s.mean_blue_return, 5),
        opt(s.mean_episode_length, 1),
        s.goals_blue,
        s.goals_orange,
        s.policy.loss,
        s.policy.entropy,
        s.policy.approx_kl,
        s.policy.clip_frac,
        s.value_loss,
        s.explained_variance,
        s.epochs_run
    );
    for (_, v) in &s.reward_components {
        row.push_str(&format!(",{v}"));
    }
    let _ = writeln!(f, "{row}");
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| fail("usage: train <config.toml>"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let cfg: Config = toml::from_str(&text).unwrap_or_else(|e| fail(format!("{path}: {e}")));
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
    let pool = EnvPool::new(&configs, components, &cfg.meshes, cfg.seed).unwrap_or_else(|e| fail(e));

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
        policy_hidden: p.policy_hidden.clone(),
        value_hidden: p.value_hidden.clone(),
        activation: parse_activation(&p.activation),
        normalize_obs: p.normalize_obs,
        scale_rewards: p.scale_rewards,
        normalize_advantages: true,
        overlap: p.overlap,
        pipeline: p.pipeline,
        seed: cfg.seed,
    };
    let gpu = Gpu::new(0).unwrap_or_else(|e| fail(format!("CUDA GPU required: {e}")));
    println!("rlf training ({path})");
    println!("  gpu       {}", gpu.name);
    println!("  arenas    {} ({} agents), obs {}, {} actions, tick skip {}", pool.num_envs(), pool.num_agents(), pool.obs_dim(), pool.num_actions(), cfg.tick_skip);
    let mut trainer = Trainer::new(pool, ppo, &gpu);

    let ckpt = PathBuf::from(&cfg.checkpoint_dir);
    if cfg.resume && ckpt.join("state.bin").exists() {
        trainer.load(&ckpt).unwrap_or_else(|e| fail(format!("resuming from {}: {e}", ckpt.display())));
        println!("  resumed   {} at iteration {} ({} steps)", ckpt.display(), trainer.iteration, si(trainer.total_steps as f32));
    }
    std::fs::create_dir_all(&ckpt).unwrap_or_else(|e| fail(e));
    let stop = ckpt.join("STOP");
    let csv = ckpt.join("metrics.csv");
    println!("  networks  policy {:?}, value {:?}", trainer.learner.policy.mlp.dims(), trainer.learner.value.mlp.dims());
    println!(
        "  rollout   {} steps per iteration, {} epochs, overlap {}",
        si((trainer.cfg.steps_per_iter * trainer.collector.env.num_agents()) as f32),
        trainer.cfg.epochs,
        if trainer.cfg.overlap { "on" } else { "off" }
    );
    println!("  output    {} (create a file named STOP there to save and exit)", ckpt.display());
    println!();

    let started = std::time::Instant::now();
    loop {
        let s = trainer.iterate();
        println!("{}", report(&s, cfg.tick_skip, trainer.cfg.epochs, started.elapsed().as_secs_f32(), s.iteration % 10 == 0));
        append_csv(&csv, &s);
        let stopping = stop.exists();
        if s.iteration % cfg.checkpoint_every == 0 || stopping {
            match trainer.save(&ckpt) {
                Ok(()) => println!("  saved     {}", ckpt.display()),
                Err(e) => eprintln!("  checkpoint FAILED: {e}"),
            }
        }
        if stopping {
            let _ = std::fs::remove_file(&stop);
            println!("STOP file found: saved and exiting");
            break;
        }
    }
}
