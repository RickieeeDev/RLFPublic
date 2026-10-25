//! Frozen-policy evaluation: paired, side-swapped 1v1 games with a fixed decision budget.
//! Checkpoints and their observation statistics are loaded once and never updated.

use rlf_common::Rng;
use rlf_cuda::{DeviceBuffer, Gpu};
use rlf_env::*;
use rlf_env::reward::GoalReward;
use rlf_ppo::checkpoint::{Policy, load_policy};
use rlf_ppo::dist::{argmax, log_softmax, sample};
use rlf_ppo::net::Infer;
use rlf_ppo::normalize::ObsNormalizer;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "eval <candidate-checkpoint> <opponent-checkpoint|random> [--pairs 64] [--seconds 60] [--tick-skip 6] [--seed 1] [--starts kickoff|mixed|random] [--no-touch-seconds 10] [--greedy] [--threads N] [--meshes collision_meshes] [--output result.toml]\nEach pair plays the same seeded arena twice with policy sides swapped. Time is a nominal decision budget; goal steps can end before all physics ticks run. Reports are created without overwriting existing files.";

struct Args {
    candidate: PathBuf,
    opponent: String,
    pairs: usize,
    seconds: f32,
    tick_skip: u32,
    seed: u64,
    starts: String,
    no_touch_seconds: f32,
    greedy: bool,
    threads: usize,
    meshes: String,
    output: Option<PathBuf>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self, String> {
        if raw.len() < 2 { return Err(USAGE.into()); }
        let mut a = Self { candidate: PathBuf::from(&raw[0]), opponent: raw[1].clone(), pairs: 64, seconds: 60.0, tick_skip: 6, seed: 1, starts: "mixed".into(), no_touch_seconds: 10.0, greedy: false, threads: 0, meshes: "collision_meshes".into(), output: None };
        let mut it = raw[2..].iter();
        while let Some(key) = it.next() {
            if key == "--greedy" { a.greedy = true; continue; }
            let val = it.next().ok_or_else(|| format!("missing value for {key}"))?;
            let bad = || format!("invalid value for {key}: {val}");
            match key.as_str() {
                "--pairs" => a.pairs = val.parse().map_err(|_| bad())?,
                "--seconds" => a.seconds = val.parse().map_err(|_| bad())?,
                "--tick-skip" => a.tick_skip = val.parse().map_err(|_| bad())?,
                "--seed" => a.seed = val.parse().map_err(|_| bad())?,
                "--starts" => a.starts = val.clone(),
                "--no-touch-seconds" => a.no_touch_seconds = val.parse().map_err(|_| bad())?,
                "--threads" => a.threads = val.parse().map_err(|_| bad())?,
                "--meshes" => a.meshes = val.clone(),
                "--output" => a.output = Some(val.into()),
                _ => return Err(format!("unknown option {key}\n{USAGE}")),
            }
        }
        if a.pairs == 0 || a.pairs > i32::MAX as usize / (2 * DefaultObs.obs_dim()) || a.tick_skip == 0 {
            return Err("pairs and tick-skip must be positive, and observation indexing must fit i32".into());
        }
        if !a.seconds.is_finite() || a.seconds <= 0.0 || !a.no_touch_seconds.is_finite() || a.no_touch_seconds < 0.0 {
            return Err("seconds must be positive and finite; no-touch-seconds must be finite and nonnegative (0 disables it)".into());
        }
        if !["kickoff", "mixed", "random"].contains(&a.starts.as_str()) { return Err("starts must be kickoff, mixed or random".into()); }
        if a.seed > i64::MAX as u64 { return Err("seed must fit a signed 64-bit TOML integer".into()); }
        for seconds in [a.seconds, a.no_touch_seconds] {
            if seconds * 120.0 / a.tick_skip as f32 >= u32::MAX as f32 { return Err("decision budget exceeds u32".into()); }
        }
        if a.output.as_ref().is_some_and(|p| p.exists()) { return Err("output already exists; choose a new report path".into()); }
        Ok(a)
    }

    fn decisions(&self) -> u32 { (self.seconds * 120.0 / self.tick_skip as f32).ceil() as u32 }
    fn no_touch_steps(&self) -> u32 { (self.no_touch_seconds * 120.0 / self.tick_skip as f32).ceil() as u32 }
}

#[derive(Clone, Serialize)]
struct PolicyInfo {
    source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    iteration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    training_steps: Option<u64>,
    dimensions: Vec<usize>,
    /// SHA256 of the loaded actor and its normalization, not of a mutable checkpoint path.
    #[serde(skip_serializing_if = "Option::is_none")]
    actor_normalization_sha256: Option<String>,
}

struct FrozenPolicy {
    info: PolicyInfo,
    norm: Option<ObsNormalizer>,
    infer: Infer,
    input: DeviceBuffer<f32>,
    observations: Vec<f32>,
    logp: Vec<f32>,
}

impl FrozenPolicy {
    fn load(dir: &Path, gpu: &Arc<Gpu>, pairs: usize) -> Result<Self, String> {
        let Policy { mlp, obs_norm, iteration, total_steps } = load_policy(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if mlp.in_dim() != DefaultObs.obs_dim() || mlp.out_dim() != DiscreteActions::new().num_actions() {
            return Err(format!("{}: policy dimensions do not match this environment", dir.display()));
        }
        let mut hash = Sha256::new();
        hash.update(rlf_nn::io::to_bytes(&mlp));
        hash.update([obs_norm.is_some() as u8]);
        if let Some(n) = &obs_norm {
            hash.update(n.stats.to_bytes());
            hash.update(n.clip.to_le_bytes());
            hash.update(n.eps.to_le_bytes());
        }
        let info = PolicyInfo {
            source: std::fs::canonicalize(dir).map_err(|e| e.to_string())?.display().to_string(),
            iteration: Some(iteration), training_steps: Some(total_steps), dimensions: mlp.dims().to_vec(),
            actor_normalization_sha256: Some(format!("{:x}", hash.finalize())),
        };
        Ok(Self { info, norm: obs_norm, infer: Infer::new(gpu, &mlp), input: DeviceBuffer::zeros(gpu, pairs * mlp.in_dim()), observations: vec![0.0; pairs * mlp.in_dim()], logp: vec![0.0; mlp.out_dim()] })
    }
}

enum Agent { Frozen(Box<FrozenPolicy>), Random }

impl Agent {
    fn info(&self) -> PolicyInfo {
        match self {
            Self::Frozen(p) => p.info.clone(),
            Self::Random => PolicyInfo { source: "uniform random legal actions".into(), iteration: None, training_steps: None, dimensions: Vec::new(), actor_normalization_sha256: None },
        }
    }

    fn act(&mut self, obs: &[f32], side: usize, rngs: &mut [Rng], actions: &mut [u32], greedy: bool) {
        let pairs = actions.len() / 2;
        match self {
            Self::Random => {
                static ACTIONS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let n = *ACTIONS.get_or_init(|| DiscreteActions::new().num_actions() as u64);
                for i in 0..pairs { actions[2 * i + side] = rngs[2 * i + side].below(n) as u32; }
            }
            Self::Frozen(p) => {
                let d = p.infer.mlp.in_dim();
                for i in 0..pairs { p.observations[i * d..(i + 1) * d].copy_from_slice(&obs[(2 * i + side) * d..(2 * i + side + 1) * d]); }
                if let Some(n) = &p.norm { n.apply_in_place(&mut p.observations); }
                p.input.upload(&p.observations);
                let logits = p.infer.forward(&p.input, pairs);
                for (i, row) in logits.chunks_exact(p.logp.len()).enumerate() {
                    assert!(row.iter().all(|v| v.is_finite()), "non-finite policy logits during evaluation");
                    actions[2 * i + side] = if greedy { argmax(row) } else {
                        log_softmax(row, &mut p.logp);
                        sample(&p.logp, &mut rngs[2 * i + side])
                    } as u32;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct GameResult {
    pair: usize,
    candidate_side: String,
    candidate_goals: u32,
    opponent_goals: u32,
    no_touch_resets: u32,
}

impl GameResult {
    fn record(&mut self, episode: &EpisodeInfo, candidate_side: Team) {
        match episode.scored_by {
            Some(team) if team == candidate_side => self.candidate_goals += 1,
            Some(_) => self.opponent_goals += 1,
            None if episode.truncated => self.no_touch_resets += 1,
            None => {}
        }
    }
}

#[derive(Debug, Serialize)]
struct Summary {
    games: usize,
    wins: usize,
    draws: usize,
    losses: usize,
    goals_for: u64,
    goals_against: u64,
    win_rate: f32,
    /// (wins + 0.5 * draws) / games; this is not the win rate.
    score: f32,
}

fn summarize(games: &[GameResult]) -> Summary {
    let wins = games.iter().filter(|g| g.candidate_goals > g.opponent_goals).count();
    let draws = games.iter().filter(|g| g.candidate_goals == g.opponent_goals).count();
    Summary { games: games.len(), wins, draws, losses: games.len() - wins - draws,
        goals_for: games.iter().map(|g| g.candidate_goals as u64).sum(), goals_against: games.iter().map(|g| g.opponent_goals as u64).sum(),
        win_rate: wins as f32 / games.len() as f32, score: (wins as f32 + 0.5 * draws as f32) / games.len() as f32 }
}

fn pool(args: &Args) -> std::io::Result<EnvPool> {
    let mut terminals: Vec<Box<dyn TerminalCondition>> = vec![Box::new(GoalScored)];
    if args.no_touch_steps() > 0 { terminals.push(Box::new(NoTouchTimeout::new(args.no_touch_steps()))); }
    let setter: Box<dyn StateSetter> = match args.starts.as_str() {
        "kickoff" => Box::new(KickoffSetter),
        "random" => Box::new(RandomSetter::default()),
        _ => Box::new(WeightedSetter::new(vec![(Box::new(KickoffSetter), 1.0), (Box::new(RandomSetter::default()), 1.0)])),
    };
    let components = EnvComponents { obs: Arc::new(DefaultObs), actions: Arc::new(DiscreteActions::new()), reward: Box::new(CombinedReward::new(vec![(Box::new(GoalReward::default()), 1.0)])), terminals, setter };
    EnvPool::new(&vec![EnvConfig { mode: GameMode::Soccar, blue: 1, orange: 1, tick_skip: args.tick_skip }; args.pairs], components, &args.meshes, args.seed)
}

fn play_leg(pool: &mut EnvPool, candidate: &mut Agent, opponent: &mut Agent, side: Team, seed: u64, steps: u32, greedy: bool) -> Vec<GameResult> {
    let mut buf = pool.new_buffers();
    pool.reset(&mut buf.obs);
    let mut rng = Rng::new(seed ^ 0x4556_414C_524E_47);
    // Common random numbers belong to physical sides, not policy identities. Both legs
    // replay the same seeded starts, physics RNG and per-car action streams.
    let mut rngs: Vec<_> = (0..pool.num_agents()).map(|i| rng.fork(i as u64)).collect();
    let mut actions = vec![0; pool.num_agents()];
    let mut games: Vec<_> = (0..pool.num_envs()).map(|i| GameResult { pair: i, candidate_side: if side == Team::Blue { "blue" } else { "orange" }.into(), candidate_goals: 0, opponent_goals: 0, no_touch_resets: 0 }).collect();
    let own = if side == Team::Blue { 0 } else { 1 };
    for _ in 0..steps {
        candidate.act(&buf.obs, own, &mut rngs, &mut actions, greedy);
        opponent.act(&buf.obs, 1 - own, &mut rngs, &mut actions, greedy);
        pool.step(&actions, &mut buf);
        for ep in &buf.episodes { games[ep.env].record(ep, side); }
    }
    games
}

#[derive(Serialize)]
struct Protocol {
    version: u32,
    environment: &'static str,
    seed: u64,
    pairs: usize,
    decisions_per_game: u32,
    tick_skip: u32,
    nominal_game_seconds: f32,
    no_touch_steps: u32,
    starts: String,
    policy_actions: &'static str,
    gemm_kc: String,
}

#[derive(Serialize)]
struct Report {
    protocol: Protocol,
    candidate: PolicyInfo,
    opponent: PolicyInfo,
    summary: Summary,
    elapsed_seconds: f32,
    games: Vec<GameResult>,
}

fn run() -> Result<(), String> {
    let raw: Vec<_> = std::env::args().skip(1).collect();
    if raw.iter().any(|x| x == "--help" || x == "-h") { println!("{USAGE}"); return Ok(()); }
    let args = Args::parse(&raw)?;
    if args.threads > 0 { rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global().map_err(|e| e.to_string())?; }
    let gpu = Gpu::new(0).map_err(|e| e.to_string())?;
    let mut candidate = Agent::Frozen(Box::new(FrozenPolicy::load(&args.candidate, &gpu, args.pairs)?));
    let mut opponent = if args.opponent == "random" { Agent::Random } else { Agent::Frozen(Box::new(FrozenPolicy::load(Path::new(&args.opponent), &gpu, args.pairs)?)) };
    println!("rlf eval: {} pairs / {} games, seed {}, {} checkpoint actions, starts {}, {} decisions/game, tick skip {}", args.pairs, 2 * args.pairs, args.seed, if args.greedy { "greedy" } else { "sampled" }, args.starts, args.decisions(), args.tick_skip);
    println!("  candidate {}", args.candidate.display());
    println!("  opponent  {}", args.opponent);
    let started = Instant::now();
    let mut games = Vec::with_capacity(2 * args.pairs);
    for side in [Team::Blue, Team::Orange] {
        let mut env = pool(&args).map_err(|e| e.to_string())?;
        let leg = play_leg(&mut env, &mut candidate, &mut opponent, side, args.seed, args.decisions(), args.greedy);
        let s = summarize(&leg);
        println!("candidate {side:?}: {} wins / {} draws / {} losses, goals {}-{}", s.wins, s.draws, s.losses, s.goals_for, s.goals_against);
        games.extend(leg);
    }
    let report = Report {
        protocol: Protocol { version: 1, environment: "RocketSim soccar 1v1", seed: args.seed, pairs: args.pairs, decisions_per_game: args.decisions(), tick_skip: args.tick_skip, nominal_game_seconds: args.decisions() as f32 * args.tick_skip as f32 / 120.0, no_touch_steps: args.no_touch_steps(), starts: args.starts, policy_actions: if args.greedy { "greedy" } else { "sampled" }, gemm_kc: std::env::var("RLF_GEMM_KC").unwrap_or_else(|_| "256".into()) },
        candidate: candidate.info(), opponent: opponent.info(), summary: summarize(&games), elapsed_seconds: started.elapsed().as_secs_f32(), games,
    };
    let s = &report.summary;
    println!("total: {} games, win rate {:.1}%, draw rate {:.1}%, score {:.1}% (draw = half), goals {}-{}, {:.2}s", s.games, 100.0 * s.win_rate, 100.0 * s.draws as f32 / s.games as f32, 100.0 * s.score, s.goals_for, s.goals_against, report.elapsed_seconds);
    if let Some(path) = args.output {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        let text = toml::to_string_pretty(&report).map_err(|e| e.to_string())?;
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        println!("report: {}", path.display());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("error: {e}"); std::process::exit(1); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_protocols() {
        for tail in [vec!["--pairs", "0"], vec!["--seconds", "NaN"], vec!["--seconds", "0"], vec!["--tick-skip", "0"], vec!["--no-touch-seconds", "-1"], vec!["--starts", "oops"], vec!["--unknown", "1"]] {
            let mut args = vec!["candidate".to_string(), "random".to_string()];
            args.extend(tail.into_iter().map(str::to_string));
            assert!(Args::parse(&args).is_err());
        }
        let args = Args::parse(&["candidate".into(), "random".into()]).unwrap();
        assert_eq!(args.decisions(), 1200);
        assert_eq!(args.no_touch_steps(), 200);
    }

    #[test]
    fn score_distinguishes_draws_from_wins_and_maps_both_sides() {
        let mut a = GameResult { pair: 0, candidate_side: "blue".into(), candidate_goals: 0, opponent_goals: 0, no_touch_resets: 0 };
        let mut b = a.clone();
        let e = EpisodeInfo { mode: GameMode::Soccar, env: 0, length: 2, mean_return: 0.0, blue_return: None, scored_by: Some(Team::Blue), truncated: false, partial: false };
        a.record(&e, Team::Blue); b.record(&e, Team::Orange);
        b.record(&EpisodeInfo { scored_by: None, truncated: true, ..e }, Team::Orange);
        let draw = GameResult { candidate_goals: 1, opponent_goals: 1, ..a.clone() };
        let s = summarize(&[a, b.clone(), draw]);
        assert_eq!((s.wins, s.draws, s.losses, s.goals_for, s.goals_against), (1, 1, 1, 2, 2));
        assert_eq!(s.score, 0.5);
        assert_eq!(b.no_touch_resets, 1);
    }

    #[test]
    fn paired_random_games_repeat_and_swap_scores() {
        let mut args = Args::parse(&["candidate".into(), "random".into()]).unwrap();
        args.pairs = 4;
        args.seconds = 2.0;
        args.meshes = concat!(env!("CARGO_MANIFEST_DIR"), "/../../collision_meshes").into();
        let run = |side| {
            #[derive(Clone)]
            struct BlueScores;
            impl StateSetter for BlueScores {
                fn reset(&mut self, arena: &mut rocketsim::Arena, _: &ModeInfo, rng: &mut Rng) {
                    arena.reset_to_random_kickoff(Some(rng.next_u64()));
                    arena.edit_ball_state(|b| {
                        b.phys.pos = rocketsim::Vec3A::new(0.0, 5000.0, 200.0);
                        b.phys.vel = rocketsim::Vec3A::new(0.0, 3000.0, 0.0);
                    });
                }
            }
            let components = EnvComponents { obs: Arc::new(DefaultObs), actions: Arc::new(DiscreteActions::new()), reward: Box::new(CombinedReward::new(vec![(Box::new(GoalReward::default()), 1.0)])), terminals: vec![Box::new(GoalScored)], setter: Box::new(BlueScores) };
            let mut p = EnvPool::new(&vec![EnvConfig::new(GameMode::Soccar, 1, 1); args.pairs], components, &args.meshes, args.seed).unwrap();
            play_leg(&mut p, &mut Agent::Random, &mut Agent::Random, side, args.seed, args.decisions(), false)
        };
        let (a, b) = (run(Team::Blue), run(Team::Orange));
        assert_eq!(a, run(Team::Blue));
        assert!(a.iter().all(|g| g.candidate_goals > 0));
        for (x, y) in a.iter().zip(&b) {
            assert_eq!((x.candidate_goals, x.opponent_goals, x.no_touch_resets), (y.opponent_goals, y.candidate_goals, y.no_touch_resets));
        }
    }
}
