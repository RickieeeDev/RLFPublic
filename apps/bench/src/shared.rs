//! Isolated shared/separate PPO comparison. Both architectures use this synchronous host-loss
//! reference, not the production GPU-resident, overlapped trainer. No checkpoint compatibility
//! is implied. Shared gradients are combined before one clipping/Adam step; separate networks
//! have independent clipping and Adam state.

use crate::shared_network::ActorCritic;
use rlf_common::{CompSum, Rng};
use rlf_cuda::Gpu;
use rlf_env::reward::{BallToGoalReward, FaceBallReward, GoalReward, TouchBallReward, VelocityToBallReward};
use rlf_env::{CombinedReward, DefaultObs, DiscreteActions, EnvComponents, EnvConfig, EnvPool, EpisodeInfo, GoalScored, KickoffSetter, NoTouchTimeout, RandomSetter, StepBuffers, Timeout, WeightedSetter};
use rlf_nn::Activation;
use rlf_ppo::{VecEnv, buffer::Rollout, cartpole::CartPole, dist::{argmax, log_softmax, sample}, loss::{policy_loss, value_loss}, normalize::{ObsNormalizer, RewardScaler}};
use rocketsim::{GameMode, Team};
use std::sync::Arc;
use std::time::Instant;

struct Config {
    shared: bool,
    soccar: bool,
    seeds: usize,
    first_seed: u64,
    iterations: usize,
    agents: usize,
    steps: usize,
    epochs: usize,
    minibatch: usize,
    hidden: Vec<usize>,
    lr: f32,
    value_coef: f32,
    gamma: f32,
    lambda: f32,
    clip: f32,
    entropy: f32,
    target_kl: f32,
    max_grad_norm: f32,
    team_size: usize,
    tick_skip: u32,
    timeout: u32,
    no_touch: u32,
    meshes: String,
    eval_steps: usize,
    eval_greedy: bool,
}

fn flag(args: &crate::Args, name: &str, default: u32) -> bool {
    match args.get(name, default) {
        0 => false,
        1 => true,
        _ => panic!("--{name} must be 0 or 1"),
    }
}

impl Config {
    fn new(args: &crate::Args) -> Self {
        let name: String = args.get("env", "cartpole".to_owned());
        let soccar = match name.as_str() {
            "cartpole" => false,
            "soccar" => true,
            _ => panic!("--env must be cartpole or soccar"),
        };
        let width: usize = args.get("width", 64);
        let depth: usize = args.get("depth", 2);
        assert!(width > 0 && depth > 0, "hidden width/depth must be positive");
        let cfg = Self {
            shared: flag(args, "shared", 1), soccar,
            seeds: args.get("seeds", 5), first_seed: args.get("seed", 1),
            iterations: args.get("iterations", 80), agents: args.get("agents", 64),
            steps: args.get("steps", 128), epochs: args.get("epochs", 8),
            minibatch: args.get("minibatch", 2048), hidden: vec![width; depth],
            lr: args.get("policy-lr", 1e-3), value_coef: args.get("value-coef", 1.0),
            gamma: args.get("gamma", 0.99), lambda: args.get("gae-lambda", 0.95),
            clip: args.get("clip", 0.2), entropy: args.get("entropy", if soccar { 0.01 } else { 0.0 }),
            target_kl: args.get("target-kl", 0.015), max_grad_norm: args.get("max-grad-norm", 0.5),
            team_size: args.get("team-size", 1), tick_skip: args.get("tick-skip", 8),
            timeout: args.get("timeout", if soccar { 3600 } else { 500 }),
            no_touch: args.get("no-touch-steps", 450), meshes: args.get("meshes", "collision_meshes".to_owned()),
            eval_steps: args.get("eval-steps", if soccar { 3600 } else { 500 }),
            eval_greedy: flag(args, "eval-greedy", 0),
        };
        assert!(cfg.seeds > 0 && cfg.iterations > 0 && cfg.agents > 0 && cfg.steps > 0 && cfg.epochs > 0 && cfg.minibatch > 0 && cfg.eval_steps > 0);
        assert!(cfg.timeout > 0 && cfg.no_touch > 0 && cfg.tick_skip > 0);
        assert!(cfg.lr.is_finite() && cfg.lr > 0.0);
        assert!(cfg.value_coef.is_finite() && cfg.value_coef >= 0.0);
        assert!(cfg.gamma.is_finite() && (0.0..=1.0).contains(&cfg.gamma));
        assert!(cfg.lambda.is_finite() && (0.0..=1.0).contains(&cfg.lambda));
        assert!(cfg.clip.is_finite() && cfg.clip > 0.0 && cfg.clip < 1.0);
        assert!(cfg.entropy.is_finite() && cfg.entropy >= 0.0);
        assert!(cfg.target_kl.is_finite() && cfg.target_kl > 0.0);
        assert!(cfg.max_grad_norm.is_finite() && cfg.max_grad_norm > 0.0);
        cfg.agents.checked_mul(cfg.steps).expect("rollout size overflow");
        cfg.first_seed.checked_add(cfg.seeds as u64 - 1).expect("seed range overflow");
        if soccar {
            let cars = cfg.team_size.checked_mul(2).expect("team size overflow");
            assert!(cars > 0 && cfg.agents % cars == 0, "Soccar agents must be a positive multiple of 2 * team-size");
        }
        cfg
    }

    fn arenas(&self) -> usize {
        if self.soccar { self.agents / (2 * self.team_size) } else { self.agents }
    }

    fn make_env(&self, seed: u64) -> Box<dyn VecEnv> {
        if !self.soccar {
            let mut env = CartPole::new(self.agents, seed);
            env.max_steps = self.timeout;
            return Box::new(env);
        }
        let reward = CombinedReward::new(vec![
            (Box::new(GoalReward::default()), 10.0),
            (Box::new(TouchBallReward::default()), 0.5),
            (Box::new(VelocityToBallReward), 0.05),
            (Box::new(BallToGoalReward), 0.1),
            (Box::new(FaceBallReward), 0.01),
        ]).with_team_shaping(0.0, 1.0);
        let components = EnvComponents {
            obs: Arc::new(DefaultObs), actions: Arc::new(DiscreteActions::new()), reward: Box::new(reward),
            terminals: vec![Box::new(GoalScored), Box::new(NoTouchTimeout::new(self.no_touch)), Box::new(Timeout::new(self.timeout))],
            setter: Box::new(WeightedSetter::new(vec![(Box::new(KickoffSetter), 1.0), (Box::new(RandomSetter::default()), 1.0)])),
        };
        let mut config = EnvConfig::new(GameMode::Soccar, self.team_size, self.team_size);
        config.tick_skip = self.tick_skip;
        Box::new(EnvPool::new(&vec![config; self.arenas()], components, &self.meshes, seed).expect("Soccar environment / collision meshes"))
    }
}

fn finite(name: &str, values: &[f32]) {
    assert!(values.iter().all(|v| v.is_finite()), "nonfinite {name}; aborting experiment");
}

#[derive(Default)]
struct Episodes {
    count: u64,
    lengths: CompSum,
    returns: CompSum,
    blue_returns: CompSum,
    blue_count: u64,
    blue_goals: u64,
    orange_goals: u64,
    truncated: u64,
}

impl Episodes {
    fn add(&mut self, e: &EpisodeInfo) {
        assert!(!e.partial, "reference experiment must not include warm-up episodes");
        finite("episode return", &[e.mean_return]);
        self.count += 1;
        self.lengths.add(e.length as f32);
        self.returns.add(e.mean_return);
        if let Some(r) = e.blue_return {
            finite("blue episode return", &[r]);
            self.blue_returns.add(r);
            self.blue_count += 1;
        }
        match e.scored_by {
            Some(Team::Blue) => self.blue_goals += 1,
            Some(Team::Orange) => self.orange_goals += 1,
            None => {}
        }
        self.truncated += u64::from(e.truncated);
    }

    fn print(&self, label: &str) {
        if self.count == 0 {
            println!("    {label}: episodes=0; mean length/return unavailable; goals blue=0 orange=0");
            return;
        }
        println!("    {label}: episodes={} mean_length={:.2} mean_raw_return={:.5} truncated={} goals blue={} orange={}",
            self.count, self.lengths.value() / self.count as f32, self.returns.value() / self.count as f32,
            self.truncated, self.blue_goals, self.orange_goals);
        if self.blue_count > 0 {
            println!("    {label}: mean_blue_raw_return={:.5} (all-agent return can cancel with zero-sum shaping)", self.blue_returns.value() / self.blue_count as f32);
        }
    }
}

/// Capture only actual timeout states with the statistics used for their preceding action.
/// True termination wins if both flags are set; never inspect invalid final_obs on other rows.
fn pack_truncations(buf: &StepBuffers, norm: &ObsNormalizer, dim: usize, rows: &mut Vec<usize>, obs: &mut Vec<f32>) {
    rows.clear();
    obs.clear();
    for i in 0..buf.rewards.len() {
        assert!(buf.terminated[i] <= 1 && buf.truncated[i] <= 1, "nonbinary environment done flag");
        if buf.truncated[i] == 1 && buf.terminated[i] == 0 {
            rows.push(i);
            obs.extend_from_slice(&buf.final_obs[i * dim..(i + 1) * dim]);
        }
    }
    finite("timeout observations", obs);
    norm.apply_in_place(obs);
    finite("normalized timeout observations", obs);
}

/// Evaluate one complete, newly reset episode per arena, with an explicit finite decision cap.
/// Continuing arenas are censored, not assigned invented returns; extra auto-reset episodes are
/// excluded to avoid overweighting short episodes. Stats and network parameters remain frozen.
fn evaluate(cfg: &Config, network: &mut ActorCritic, norm: &ObsNormalizer, seed: u64) -> Episodes {
    let env_seed = seed ^ 0xE7A1_0000_0000_0000;
    let action_seed = seed ^ 0xE7A2_0000_0000_0000;
    let mut env = cfg.make_env(env_seed);
    let (n, dim, actions) = (env.num_agents(), env.obs_dim(), env.num_actions());
    let mut buf = env.new_buffers();
    env.reset(&mut buf.obs);
    let mut obs = vec![0.0; n * dim];
    let mut logits = vec![0.0; n * actions];
    let mut values = vec![0.0; n];
    let mut chosen = vec![0; n];
    let mut lp = vec![0.0; actions];
    let mut seen = vec![false; cfg.arenas()];
    let mut rng = Rng::new(action_seed);
    let mut episodes = Episodes::default();
    let start = Instant::now();
    let mut decisions = 0;
    for _ in 0..cfg.eval_steps {
        finite("held-out observations", &buf.obs);
        norm.apply(&buf.obs, &mut obs);
        finite("held-out normalized observations", &obs);
        network.forward(&obs, n, &mut logits, &mut values);
        finite("held-out logits", &logits);
        finite("held-out values", &values);
        for (i, row) in logits.chunks_exact(actions).enumerate() {
            log_softmax(row, &mut lp);
            finite("held-out log probabilities", &lp);
            chosen[i] = if cfg.eval_greedy { argmax(&lp) } else { sample(&lp, &mut rng) } as u32;
        }
        env.step(&chosen, &mut buf);
        finite("held-out rewards", &buf.rewards);
        decisions += 1;
        for episode in &buf.episodes {
            assert!(episode.env < seen.len(), "invalid episode arena index");
            if !seen[episode.env] {
                episodes.add(episode);
                seen[episode.env] = true;
            }
        }
        if episodes.count as usize == seen.len() { break; }
    }
    println!("  held-out: env_seed={env_seed} action_seed={action_seed} greedy={} frozen_obs_stats=true raw_rewards=true interactions={} seconds={:.3} censored_arenas={} decision_cap={}",
        cfg.eval_greedy, decisions as u64 * n as u64, start.elapsed().as_secs_f32(), seen.len() - episodes.count as usize, cfg.eval_steps);
    episodes.print("held-out first episodes");
    episodes
}

/// Network-only comparison with identical input/output transfers in both architectures.
/// Fixed output gradients isolate forward/backward/Adam cost from the host PPO loss loop.
fn measure(cfg: &Config, gpu: &Arc<Gpu>, reps: usize) {
    assert!(reps > 0, "--reps must be positive");
    let (dim, actions) = if cfg.soccar {
        (rlf_env::ObsBuilder::obs_dim(&DefaultObs), rlf_env::ActionParser::num_actions(&DiscreteActions::new()))
    } else {
        (4, 2)
    };
    let rows = cfg.minibatch;
    let mut network = ActorCritic::new(gpu, dim, &cfg.hidden, actions, Activation::Tanh, cfg.lr, cfg.shared, cfg.first_seed);
    let mut rng = Rng::new(cfg.first_seed);
    let input: Vec<f32> = (0..rows * dim).map(|_| rng.range_f32(-1.0, 1.0)).collect();
    let policy_grad: Vec<f32> = (0..rows * actions).map(|_| rng.range_f32(-1.0, 1.0) / rows as f32).collect();
    let value_grad: Vec<f32> = (0..rows).map(|_| rng.range_f32(-1.0, 1.0) / rows as f32).collect();
    let mut logits = vec![0.0; rows * actions];
    let mut values = vec![0.0; rows];
    let mut update = || {
        network.forward(&input, rows, &mut logits, &mut values);
        network.step(&policy_grad, &value_grad, cfg.value_coef, cfg.max_grad_norm);
    };
    for _ in 0..3 { update(); }
    gpu.sync();
    let start = Instant::now();
    for _ in 0..reps { update(); }
    gpu.sync();
    let seconds = start.elapsed().as_secs_f32();
    println!("  network-only: shared={} parameters={} rows={rows} repetitions={reps} ms_per_update={:.3} samples_per_second={:.0}; includes host transfers, excludes environment and PPO loss; not learning quality",
        cfg.shared, network.num_params(), seconds * 1000.0 / reps as f32, rows as f32 * reps as f32 / seconds);
}

pub fn run(args: &crate::Args) {
    let cfg = Config::new(args);
    let gpu = Gpu::new(0).expect("CUDA GPU");
    println!("shared experiment: synchronous host-loss reference; not production SPS; full FP32; shared={}", cfg.shared);
    println!("  shared = one trunk/output matrix, joint clipping + one Adam; separate = two networks, independent clipping + Adam; both stop ALL updates on KL");
    println!("  env={} seeds={}..={} iterations={} agents={} steps={} epochs={} minibatch={} hidden={:?}",
        if cfg.soccar { "soccar" } else { "cartpole" }, cfg.first_seed, cfg.first_seed + (cfg.seeds as u64 - 1),
        cfg.iterations, cfg.agents, cfg.steps, cfg.epochs, cfg.minibatch, cfg.hidden);
    println!("  activation=tanh policy_and_value_lr={} value_coef={} gamma={} lambda={} clip={} entropy={} target_kl={} max_grad_norm={} obs_norm=true reward_RMS_scaling=true timeout={}",
        cfg.lr, cfg.value_coef, cfg.gamma, cfg.lambda, cfg.clip, cfg.entropy, cfg.target_kl, cfg.max_grad_norm, cfg.timeout);
    if cfg.soccar {
        println!("  Soccar: {}v{} arenas={} tick_skip={} no_touch={} meshes={} warmup=none; identical settings for either architecture, NOT a matched production configuration", cfg.team_size, cfg.team_size, cfg.arenas(), cfg.tick_skip, cfg.no_touch, cfg.meshes);
        println!("  obs=DefaultObs actions=DiscreteActions setters=Kickoff:1,Random:1 rewards=Goal:10,Touch:0.5,VelocityToBall:0.05,BallToGoal:0.1,FaceBall:0.01 team_spirit=0 zero_sum=1; held-out self-play screens behavior, not opponent win rate");
    }
    if flag(args, "measure-only", 0) {
        measure(&cfg, &gpu, args.get("reps", 20));
        return;
    }
    let mut total_interactions = 0u64;
    let mut total_seconds = 0.0f32;
    let mut held_out_returns = CompSum::default();
    let mut evaluated_seeds = 0usize;
    for seed in cfg.first_seed..=cfg.first_seed + (cfg.seeds as u64 - 1) {
        let mut env = cfg.make_env(seed);
        let (n, dim, actions) = (env.num_agents(), env.obs_dim(), env.num_actions());
        let mut network = ActorCritic::new(&gpu, dim, &cfg.hidden, actions, Activation::Tanh, cfg.lr, cfg.shared, seed);
        println!("  seed={seed} parameters={} obs_dim={dim} actions={actions}", network.num_params());
        let mut norm = ObsNormalizer::new(dim);
        let mut reward_scale = RewardScaler::new(n, cfg.gamma);
        let mut buf = env.new_buffers();
        env.reset(&mut buf.obs);
        let size = cfg.steps * n;
        let mb = cfg.minibatch.min(size);
        let mut rollout = Rollout::new(cfg.steps, n);
        let mut observations = vec![0.0; size * dim];
        let mut old_actions = vec![0; size];
        let mut old_logp = vec![0.0; size];
        let mut logits = vec![0.0; n * actions];
        let mut values = vec![0.0; n];
        let mut lp = vec![0.0; actions];
        let mut trunc_rows = Vec::with_capacity(n);
        let mut trunc_obs = Vec::with_capacity(n * dim);
        let mut last_obs = vec![0.0; n * dim];
        let mut order: Vec<usize> = (0..size).collect();
        let mut mb_obs = vec![0.0; mb * dim];
        let mut mb_actions = vec![0; mb];
        let mut mb_logp = vec![0.0; mb];
        let mut mb_adv = vec![0.0; mb];
        let mut mb_returns = vec![0.0; mb];
        let mut mb_logits = vec![0.0; mb * actions];
        let mut mb_values = vec![0.0; mb];
        let mut d_logits = vec![0.0; mb * actions];
        let mut d_values = vec![0.0; mb];
        let mut action_rng = Rng::new(seed ^ 0xAC71_0000_0000_0000);
        let mut shuffle_rng = Rng::new(seed ^ 0x5A11_0000_0000_0000);
        let mut episodes = Episodes::default();
        let (mut updates, mut stops, mut interactions) = (0usize, 0usize, 0u64);
        let start = Instant::now();
        for iteration in 1..=cfg.iterations {
            let collect_start = Instant::now();
            for t in 0..cfg.steps {
                let base = t * n;
                finite("observations", &buf.obs);
                norm.update(&buf.obs, n);
                for feature in 0..dim {
                    finite("observation normalization statistics", &[norm.stats.mean(feature), norm.stats.var(feature)]);
                }
                let obs = &mut observations[base * dim..(base + n) * dim];
                norm.apply(&buf.obs, obs);
                finite("normalized observations", obs);
                network.forward(obs, n, &mut logits, &mut values);
                finite("collection logits", &logits);
                finite("collection values", &values);
                rollout.values[base..base + n].copy_from_slice(&values);
                for (i, row) in logits.chunks_exact(actions).enumerate() {
                    log_softmax(row, &mut lp);
                    finite("collection log probabilities", &lp);
                    let action = sample(&lp, &mut action_rng);
                    old_actions[base + i] = action as u32;
                    old_logp[base + i] = lp[action];
                }
                env.step(&old_actions[base..base + n], &mut buf);
                interactions += n as u64;
                finite("environment rewards", &buf.rewards);
                for episode in &buf.episodes { episodes.add(episode); }
                let rewards = &mut rollout.rewards[base..base + n];
                rewards.copy_from_slice(&buf.rewards);
                for i in 0..n {
                    rollout.dones[base + i] = u8::from(buf.terminated[i] != 0 || buf.truncated[i] != 0);
                }
                reward_scale.scale(rewards, |i| rollout.dones[base + i] != 0);
                finite("reward normalization statistics", &[reward_scale.stats.mean(0), reward_scale.stats.var(0)]);
                finite("scaled rewards", rewards);
                // Normalization has not seen the reset/next observations yet. Snapshot timeout
                // states now, rather than normalizing them later with end-of-rollout statistics.
                pack_truncations(&buf, &norm, dim, &mut trunc_rows, &mut trunc_obs);
                let count = trunc_rows.len();
                if count > 0 {
                    network.forward(&trunc_obs, count, &mut logits[..count * actions], &mut values[..count]);
                    finite("timeout values", &values[..count]);
                    for (j, &i) in trunc_rows.iter().enumerate() {
                        rewards[i] = cfg.gamma.mul_add(values[j], rewards[i]);
                    }
                }
                finite("bootstrapped rewards", rewards);
            }
            finite("last observations", &buf.obs);
            norm.apply(&buf.obs, &mut last_obs);
            finite("normalized last observations", &last_obs);
            network.forward(&last_obs, n, &mut logits, &mut values);
            finite("last values", &values);
            rollout.compute_gae(&values, cfg.gamma, cfg.lambda);
            finite("returns", &rollout.returns);
            finite("advantages", &rollout.advantages);
            rollout.normalize_advantages();
            finite("normalized advantages", &rollout.advantages);
            let collect_seconds = collect_start.elapsed().as_secs_f32();
            let learn_start = Instant::now();
            let before = updates;
            let mut max_kl = 0.0f32;
            let mut stopped = false;
            'epochs: for _ in 0..cfg.epochs {
                shuffle_rng.shuffle(&mut order);
                for indices in order.chunks(mb) {
                    let rows = indices.len();
                    for (j, &i) in indices.iter().enumerate() {
                        mb_obs[j * dim..(j + 1) * dim].copy_from_slice(&observations[i * dim..(i + 1) * dim]);
                        mb_actions[j] = old_actions[i];
                        mb_logp[j] = old_logp[i];
                        mb_adv[j] = rollout.advantages[i];
                        mb_returns[j] = rollout.returns[i];
                    }
                    // This forward owns the saved backward input. Never insert a bootstrap or
                    // evaluation forward between here and step().
                    network.forward(&mb_obs[..rows * dim], rows, &mut mb_logits[..rows * actions], &mut mb_values[..rows]);
                    finite("minibatch logits", &mb_logits[..rows * actions]);
                    finite("minibatch values", &mb_values[..rows]);
                    let policy = policy_loss(&mb_logits[..rows * actions], actions, &mb_actions[..rows], &mb_logp[..rows], &mb_adv[..rows], cfg.clip, cfg.entropy, &mut d_logits[..rows * actions]);
                    let value = value_loss(&mb_values[..rows], &mb_returns[..rows], &mut d_values[..rows]);
                    finite("loss statistics", &[policy.loss, policy.entropy, policy.approx_kl, policy.clip_frac, value]);
                    finite("policy output gradients", &d_logits[..rows * actions]);
                    finite("value output gradients", &d_values[..rows]);
                    max_kl = max_kl.max(policy.approx_kl);
                    if policy.approx_kl > cfg.target_kl {
                        stopped = true;
                        stops += 1;
                        break 'epochs;
                    }
                    network.step(&d_logits[..rows * actions], &d_values[..rows], cfg.value_coef, cfg.max_grad_norm);
                    updates += 1;
                }
            }
            gpu.sync();
            println!("  seed={seed} iteration={iteration} interactions={interactions} seconds={:.3} collection_s={collect_seconds:.3} learning_s={:.3} completed_updates={updates} iteration_updates={} kl_stops={stops} stopped={stopped} max_checked_kl={max_kl:.6}",
                start.elapsed().as_secs_f32(), learn_start.elapsed().as_secs_f32(), updates - before);
            episodes.print("training cumulative");
            for (name, mean) in env.reward_stats() {
                finite("reward component", &[mean]);
                println!("    raw_component {name}={mean:.6}");
            }
        }
        let elapsed = start.elapsed().as_secs_f32();
        total_interactions += interactions;
        total_seconds += elapsed;
        println!("  training seed={seed}: interactions={interactions} seconds={elapsed:.3} completed_updates={updates} kl_stops={stops} reference_interactions_per_second={:.1}", interactions as f32 / elapsed);
        let held_out = evaluate(&cfg, &mut network, &norm, seed);
        if held_out.count > 0 {
            held_out_returns.add(held_out.returns.value() / held_out.count as f32);
            evaluated_seeds += 1;
        }
    }
    println!("shared experiment total: training_interactions={total_interactions} training_seconds={total_seconds:.3} reference_interactions_per_second={:.1} (not production SPS; setup and held-out evaluation excluded)", total_interactions as f32 / total_seconds);
    if evaluated_seeds > 0 {
        println!("  equal-seed mean held-out raw return={:.5}; seeds_with_completed_eval={evaluated_seeds}/{}", held_out_returns.value() / evaluated_seeds as f32, cfg.seeds);
    } else {
        println!("  no held-out episode finished within the cap; held-out mean return unavailable");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_snapshot_uses_historical_stats_and_terminal_wins() {
        let mut norm = ObsNormalizer::new(1);
        norm.update(&[0.0, 2.0], 2);
        let buf = StepBuffers {
            obs: vec![-100.0; 3], final_obs: vec![3.0, f32::NAN, f32::NAN],
            rewards: vec![1.0; 3], terminated: vec![0, 1, 0], truncated: vec![1, 1, 0], episodes: Vec::new(),
        };
        let mut rows = Vec::with_capacity(3);
        let mut obs = Vec::with_capacity(3);
        let mut expected = [0.0];
        norm.apply(&[3.0], &mut expected);
        pack_truncations(&buf, &norm, 1, &mut rows, &mut obs);
        assert_eq!(rows, [0]);
        assert_eq!(obs, expected);
        norm.update(&buf.obs, 3);
        assert_eq!(obs, expected, "the snapshot cannot change with later statistics");
        let mut rollout = Rollout::new(1, 3);
        rollout.rewards.fill(1.0);
        rollout.rewards[rows[0]] += 0.9 * obs[0];
        rollout.dones.copy_from_slice(&[1, 1, 0]);
        rollout.compute_gae(&[100.0; 3], 0.9, 0.95);
        assert_eq!(rollout.returns[0], 1.0 + 0.9 * expected[0]);
        assert_eq!(rollout.returns[1], 1.0, "termination must never bootstrap");
        assert_eq!(rollout.returns[2], 91.0, "ongoing transitions use the last value");
    }

    #[test]
    #[should_panic(expected = "nonbinary environment done flag")]
    fn rejects_invalid_environment_flags() {
        let buf = StepBuffers {
            obs: vec![0.0], final_obs: vec![0.0], rewards: vec![0.0],
            terminated: vec![2], truncated: vec![0], episodes: Vec::new(),
        };
        pack_truncations(&buf, &ObsNormalizer::new(1), 1, &mut Vec::new(), &mut Vec::new());
    }
}
