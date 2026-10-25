//! Many arenas stepped in parallel, with auto-reset.
//!
//! Agents are numbered env by env, in each arena's car order (Blue cars first, then Orange).
//! Arenas can mix modes and team sizes.

use crate::mode::{ModeInfo, init_meshes};
use crate::reward::{RewardFn, RewardStats};
use crate::setter::StateSetter;
use crate::terminal::{Done, TerminalCondition};
use crate::{ActionParser, GameState, ObsBuilder};
use rayon::prelude::*;
use rlf_common::{CompSum, Rng};
use rocketsim::{Arena, ArenaConfig, CarBodyConfig, GameMode, Team};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct EnvConfig {
    pub mode: GameMode,
    pub blue: usize,
    pub orange: usize,
    /// Physics ticks (120 Hz) per decision
    pub tick_skip: u32,
}

impl EnvConfig {
    pub fn new(mode: GameMode, blue: usize, orange: usize) -> Self {
        Self { mode, blue, orange, tick_skip: 8 }
    }

    pub fn num_cars(&self) -> usize {
        self.blue + self.orange
    }
}

/// Prototypes cloned into every arena (rewards, terminals and setters keep per-episode state)
pub struct EnvComponents {
    pub obs: Arc<dyn ObsBuilder>,
    pub actions: Arc<dyn ActionParser>,
    pub reward: Box<dyn RewardFn>,
    pub terminals: Vec<Box<dyn TerminalCondition>>,
    pub setter: Box<dyn StateSetter>,
}

#[derive(Clone, Copy, Debug)]
pub struct EpisodeInfo {
    pub mode: GameMode,
    pub env: usize,
    pub length: u32,
    /// Mean undiscounted return over the arena's agents (0 by construction with zero-sum rewards)
    pub mean_return: f32,
    /// Mean undiscounted return of the Blue agents (None in an arena without Blue cars)
    pub blue_return: Option<f32>,
    pub scored_by: Option<Team>,
    pub truncated: bool,
    /// Started during warm-up: return/length include decisions outside the training run.
    /// The end event is still counted, but training return/length summaries exclude it.
    pub partial: bool,
}

/// Per-step outputs, sized for every agent of the pool
pub struct StepBuffers {
    /// Observation after the step (after the reset, for agents whose episode ended)
    pub obs: Vec<f32>,
    /// Observation of the final state, valid only where `truncated` is set (for value bootstrapping)
    pub final_obs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub terminated: Vec<u8>,
    pub truncated: Vec<u8>,
    /// Episodes that ended on the last step
    pub episodes: Vec<EpisodeInfo>,
}

/// Actual simulation work performed before collecting the first training rollout.
#[derive(Clone, Debug, Default)]
pub struct StartupStats {
    pub offsets: Vec<u32>,
    pub arena_steps: u64,
    pub agent_steps: u64,
}

#[derive(Clone, Copy)]
struct StartupStagger {
    horizon: u32,
    stride: u32,
    seed: u64,
}

struct Env {
    arena: Arena,
    info: Arc<ModeInfo>,
    cfg: EnvConfig,
    state: GameState,
    reward: Box<dyn RewardFn>,
    terminals: Vec<Box<dyn TerminalCondition>>,
    setter: Box<dyn StateSetter>,
    rng: Rng,
    length: u32,
    returns: Vec<CompSum>,
    finished: Option<EpisodeInfo>,
    /// Only episodes that started after warm-up contribute to return/length means.
    full_episode: bool,
}

/// One env's slices of the output buffers
struct EnvOut<'a> {
    obs: &'a mut [f32],
    final_obs: &'a mut [f32],
    rewards: &'a mut [f32],
    terminated: &'a mut [u8],
    truncated: &'a mut [u8],
    actions: &'a [u32],
}

fn split_by<'a, T>(mut buf: &'a mut [T], sizes: impl Iterator<Item = usize>) -> Vec<&'a mut [T]> {
    let mut out = Vec::new();
    for n in sizes {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut(n);
        out.push(head);
        buf = tail;
    }
    out
}

pub struct EnvPool {
    envs: Vec<Env>,
    obs: Arc<dyn ObsBuilder>,
    actions: Arc<dyn ActionParser>,
    num_agents: usize,
    stats: RewardStats,
    startup_stagger: Option<StartupStagger>,
    startup_stats: StartupStats,
}

impl Env {
    fn reset(&mut self) {
        self.setter.reset(&mut self.arena, &self.info, &mut self.rng);
        self.state.refresh(&self.arena);
        self.state.clear_events();
        self.state.last_touch = None;
        self.reward.reset(&self.state, &self.info);
        for t in &mut self.terminals {
            t.reset(&self.state);
        }
        self.length = 0;
        self.returns.iter_mut().for_each(|r| *r = CompSum::default());
        self.full_episode = true;
    }

    fn write_obs(&self, obs: &dyn ObsBuilder, out: &mut [f32]) {
        let d = obs.obs_dim();
        for (car, o) in out.chunks_exact_mut(d).enumerate() {
            obs.build(&self.state, &self.info, car, o);
        }
    }

    fn step(&mut self, obs: &dyn ObsBuilder, actions: &dyn ActionParser, out: EnvOut) {
        for (car, &a) in out.actions.iter().enumerate() {
            let controls = actions.parse(a, &self.state, car);
            self.arena.set_car_controls(car, controls);
        }

        self.state.clear_events();
        let mut scored = false;
        for _ in 0..self.cfg.tick_skip {
            for e in self.arena.step_tick() {
                self.state.record(e);
            }
            if self.arena.is_ball_scored() {
                scored = true;
                break;
            }
        }
        self.state.refresh(&self.arena);
        if scored {
            // The ball ends on the side of the team that conceded (Blue defends -Y)
            self.state.goal_scored_by = Some(if self.state.ball.pos.y > 0.0 { Team::Blue } else { Team::Orange });
        }

        self.reward.compute(&self.state, &self.info, out.rewards);
        self.length += 1;
        for (r, &v) in self.returns.iter_mut().zip(out.rewards.iter()) {
            r.add(v);
        }

        // Every condition sees every step (counters stay in sync); Terminated wins over Truncated
        let mut done = None;
        for t in &mut self.terminals {
            match t.check(&self.state) {
                Some(Done::Terminated) => done = Some(Done::Terminated),
                Some(Done::Truncated) if done.is_none() => done = Some(Done::Truncated),
                _ => {}
            }
        }

        out.terminated.fill((done == Some(Done::Terminated)) as u8);
        out.truncated.fill((done == Some(Done::Truncated)) as u8);
        self.finished = None;
        if let Some(d) = done {
            if d == Done::Truncated {
                self.write_obs(obs, out.final_obs);
            }
            let (mut total, mut blue) = (CompSum::default(), CompSum::default());
            for (r, car) in self.returns.iter().zip(&self.state.cars) {
                total.add_comp(*r);
                if car.team == Team::Blue {
                    blue.add_comp(*r);
                }
            }
            self.finished = Some(EpisodeInfo {
                mode: self.cfg.mode,
                env: 0,
                length: self.length,
                mean_return: total.value() / self.returns.len().max(1) as f32,
                blue_return: (self.cfg.blue > 0).then(|| blue.value() / self.cfg.blue as f32),
                scored_by: self.state.goal_scored_by,
                truncated: d == Done::Truncated,
                partial: !self.full_episode,
            });
            self.reset();
        }
        self.write_obs(obs, out.obs);
    }
}

impl EnvPool {
    /// Builds the arenas (loading collision meshes if needed). Call `reset` to initialize
    /// their observations and perform any configured startup warm-up.
    pub fn new(configs: &[EnvConfig], components: EnvComponents, mesh_dir: impl AsRef<Path>, seed: u64) -> std::io::Result<Self> {
        let modes: Vec<GameMode> = configs.iter().map(|c| c.mode).collect();
        init_meshes(mesh_dir, &modes)?;
        let mut seeder = Rng::new(seed);
        let mut infos: Vec<(GameMode, Arc<ModeInfo>)> = Vec::new();
        let mut envs = Vec::with_capacity(configs.len());
        for (i, cfg) in configs.iter().enumerate() {
            assert!(cfg.num_cars() > 0 && cfg.blue <= 3 && cfg.orange <= 3, "1-3 cars per team (got {}v{})", cfg.blue, cfg.orange);
            assert!(cfg.tick_skip > 0);
            let mut rng = seeder.fork(i as u64);
            // Without a seed, RocketSim seeds the arena RNG (demo respawns etc.) from entropy
            let mut arena = Arena::new_with_config(ArenaConfig::new(cfg.mode).with_rng_seed(rng.next_u64()));
            for _ in 0..cfg.blue {
                arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
            }
            for _ in 0..cfg.orange {
                arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
            }
            let info = match infos.iter().find(|(m, _)| *m == cfg.mode) {
                Some((_, info)) => info.clone(),
                None => {
                    let info = Arc::new(ModeInfo::new(&arena));
                    infos.push((cfg.mode, info.clone()));
                    info
                }
            };
            let state = GameState::new(&arena);
            envs.push(Env {
                arena,
                info,
                cfg: *cfg,
                state,
                reward: components.reward.clone_box(),
                terminals: components.terminals.iter().map(|t| t.clone_box()).collect(),
                setter: components.setter.clone_box(),
                rng,
                length: 0,
                returns: vec![CompSum::default(); cfg.num_cars()],
                finished: None,
                full_episode: true,
            });
        }
        let num_agents = configs.iter().map(|c| c.num_cars()).sum();
        Ok(Self { envs, obs: components.obs, actions: components.actions, num_agents, stats: RewardStats::default(), startup_stagger: None, startup_stats: StartupStats::default() })
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }
    pub fn num_agents(&self) -> usize {
        self.num_agents
    }
    pub fn obs_dim(&self) -> usize {
        self.obs.obs_dim()
    }
    pub fn num_actions(&self) -> usize {
        self.actions.num_actions()
    }

    pub fn new_buffers(&self) -> StepBuffers {
        let (n, d) = (self.num_agents, self.obs_dim());
        StepBuffers {
            obs: vec![0.0; n * d],
            final_obs: vec![0.0; n * d],
            rewards: vec![0.0; n],
            terminated: vec![0; n],
            truncated: vec![0; n],
            episodes: Vec::new(),
        }
    }

    /// Staggers only the next explicit pool reset with seeded, legal random actions.
    /// Balanced shuffled cohorts advance by 0, stride, ... decisions, strictly below horizon.
    /// Real steps update physics, rewards and terminal conditions; no episode clocks are faked.
    pub fn stagger_next_reset(&mut self, horizon: u32, stride: u32, seed: u64) {
        assert!(horizon > 0 && stride > 0, "stagger horizon and stride must be positive");
        self.startup_stagger = Some(StartupStagger { horizon, stride, seed });
    }

    pub fn startup_stats(&self) -> &StartupStats {
        &self.startup_stats
    }

    /// Resets every arena and writes the first observations into `obs`. Any requested startup
    /// warm-up is consumed here; ordinary episode auto-resets always remain unchanged.
    pub fn reset(&mut self, obs: &mut [f32]) {
        let d = self.obs_dim();
        assert_eq!(obs.len(), self.num_agents * d);
        let warmup = self.startup_stagger.take();
        let mut offsets = vec![0; self.envs.len()];
        if let Some(s) = warmup {
            let groups = s.horizon.div_ceil(s.stride) as usize;
            for (i, offset) in offsets.iter_mut().enumerate() { *offset = (i % groups) as u32 * s.stride; }
            Rng::new(s.seed).shuffle(&mut offsets);
        }
        self.startup_stats = StartupStats {
            arena_steps: offsets.iter().map(|&n| n as u64).sum(),
            agent_steps: offsets.iter().zip(&self.envs).map(|(&n, e)| n as u64 * e.cfg.num_cars() as u64).sum(),
            offsets: offsets.clone(),
        };
        let (ob, ac) = (&*self.obs, &*self.actions);
        let slices = split_by(obs, self.envs.iter().map(|e| e.cfg.num_cars() * d));
        self.envs.par_iter_mut().zip(slices).enumerate().for_each(|(i, (env, o))| {
            env.reset();
            if offsets[i] > 0 {
                let n = env.cfg.num_cars();
                // Separate from environment reset RNG and policy action RNG. Scheduling does
                // not affect either stream, and each arena has its own warm-up stream.
                let mut rng = Rng::new(warmup.unwrap().seed ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
                let mut actions = vec![0; n];
                let mut fin = vec![0.0; n * d];
                let mut rewards = vec![0.0; n];
                let mut term = vec![0; n];
                let mut trunc = vec![0; n];
                for _ in 0..offsets[i] {
                    for a in &mut actions { *a = rng.below(ac.num_actions() as u64) as u32; }
                    env.step(ob, ac, EnvOut { obs: o, final_obs: &mut fin, rewards: &mut rewards, terminated: &mut term, truncated: &mut trunc, actions: &actions });
                }
                env.finished = None;
                env.full_episode = env.length == 0;
                // Keep per-episode reward state, but discard warm-up component statistics.
                env.reward.drain_stats(&mut RewardStats::default());
            }
            env.write_obs(ob, o);
        });
    }

    /// Applies one action per agent, advances every arena by its tick skip, and fills `buf`
    pub fn step(&mut self, actions: &[u32], buf: &mut StepBuffers) {
        assert_eq!(actions.len(), self.num_agents);
        let all = self.envs.len();
        self.step_envs(0..all, actions, buf);
    }

    /// First agent of each env, plus the total agent count at the end
    pub fn agent_offsets(&self) -> Vec<usize> {
        let mut offs = Vec::with_capacity(self.envs.len() + 1);
        let mut a = 0;
        for e in &self.envs {
            offs.push(a);
            a += e.cfg.num_cars();
        }
        offs.push(a);
        offs
    }

    /// Steps only envs `range`. `actions` are those envs' agents' actions; only their slices of
    /// `buf` are written, and `buf.episodes` lists only their finished episodes.
    pub fn step_envs(&mut self, range: std::ops::Range<usize>, actions: &[u32], buf: &mut StepBuffers) {
        let d = self.obs_dim();
        let na = self.actions.num_actions() as u32;
        assert!(actions.iter().all(|&a| a < na), "action out of range");
        let offs = self.agent_offsets();
        let (a0, a1) = (offs[range.start], offs[range.end]);
        assert_eq!(actions.len(), a1 - a0, "actions for envs {range:?}");

        let cars: Vec<usize> = self.envs[range.clone()].iter().map(|e| e.cfg.num_cars()).collect();
        let mut outs: Vec<EnvOut> = {
            let obs = split_by(&mut buf.obs[a0 * d..a1 * d], cars.iter().map(|&c| c * d));
            let fin = split_by(&mut buf.final_obs[a0 * d..a1 * d], cars.iter().map(|&c| c * d));
            let rew = split_by(&mut buf.rewards[a0..a1], cars.iter().copied());
            let term = split_by(&mut buf.terminated[a0..a1], cars.iter().copied());
            let trunc = split_by(&mut buf.truncated[a0..a1], cars.iter().copied());
            let mut act = Vec::with_capacity(cars.len());
            let mut rest = actions;
            for &c in &cars {
                let (h, t) = rest.split_at(c);
                act.push(h);
                rest = t;
            }
            obs.into_iter()
                .zip(fin)
                .zip(rew)
                .zip(term)
                .zip(trunc)
                .zip(act)
                .map(|(((((obs, final_obs), rewards), terminated), truncated), actions)| EnvOut { obs, final_obs, rewards, terminated, truncated, actions })
                .collect()
        };

        let (ob, ac) = (&*self.obs, &*self.actions);
        self.envs[range.clone()].par_iter_mut().zip(outs.par_drain(..)).for_each(|(env, out)| env.step(ob, ac, out));

        buf.episodes.clear();
        for (i, env) in self.envs.iter_mut().enumerate().skip(range.start).take(range.len()) {
            if let Some(mut ep) = env.finished.take() {
                ep.env = i;
                buf.episodes.push(ep);
            }
        }
    }

    /// Mean raw value of every reward component since the last call
    pub fn drain_reward_stats(&mut self) -> RewardStats {
        for env in &mut self.envs {
            env.reward.drain_stats(&mut self.stats);
        }
        std::mem::take(&mut self.stats)
    }

    /// The current state of one arena (for viewers and debugging)
    pub fn state(&self, env: usize) -> &GameState {
        &self.envs[env].state
    }

    pub fn arena(&self, env: usize) -> &Arena {
        &self.envs[env].arena
    }
}
