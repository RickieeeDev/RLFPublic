//! Classic cart-pole balancing (Barto, Sutton & Anderson 1983), vectorized: a small, well-known
//! task to validate the PPO implementation before training on Rocket League.

use crate::VecEnv;
use rlf_common::Rng;
use rlf_env::{EpisodeInfo, GameMode, StepBuffers};

const GRAVITY: f32 = 9.8;
const CART_MASS: f32 = 1.0;
const POLE_MASS: f32 = 0.1;
const TOTAL_MASS: f32 = CART_MASS + POLE_MASS;
const HALF_LENGTH: f32 = 0.5;
const POLE_MOMENT: f32 = POLE_MASS * HALF_LENGTH;
const FORCE: f32 = 10.0;
const DT: f32 = 0.02;
const X_LIMIT: f32 = 2.4;
const THETA_LIMIT: f32 = 12.0 * std::f32::consts::PI / 180.0;

pub struct CartPole {
    /// Per env: x, x_dot, theta, theta_dot
    state: Vec<[f32; 4]>,
    steps: Vec<u32>,
    pub max_steps: u32,
    rng: Rng,
}

impl CartPole {
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self { state: vec![[0.0; 4]; num_envs], steps: vec![0; num_envs], max_steps: 500, rng: Rng::new(seed) }
    }

    fn reset_one(&mut self, i: usize) {
        for v in &mut self.state[i] {
            *v = self.rng.range_f32(-0.05, 0.05);
        }
        self.steps[i] = 0;
    }
}

impl VecEnv for CartPole {
    fn num_agents(&self) -> usize {
        self.state.len()
    }
    fn obs_dim(&self) -> usize {
        4
    }
    fn num_actions(&self) -> usize {
        2
    }
    fn new_buffers(&self) -> StepBuffers {
        let n = self.state.len();
        StepBuffers { obs: vec![0.0; n * 4], final_obs: vec![0.0; n * 4], rewards: vec![0.0; n], terminated: vec![0; n], truncated: vec![0; n], episodes: Vec::new() }
    }

    fn reset(&mut self, obs: &mut [f32]) {
        for i in 0..self.state.len() {
            self.reset_one(i);
            obs[i * 4..i * 4 + 4].copy_from_slice(&self.state[i]);
        }
    }

    fn step(&mut self, actions: &[u32], buf: &mut StepBuffers) {
        let n = self.state.len();
        self.step_range(0, n, actions, buf);
    }

    fn split_point(&self) -> Option<usize> {
        (self.state.len() >= 2).then_some(self.state.len() / 2)
    }

    fn step_range(&mut self, start: usize, end: usize, actions: &[u32], buf: &mut StepBuffers) {
        assert_eq!(actions.len(), end - start);
        buf.episodes.clear();
        for i in start..end {
            let action = actions[i - start];
            let [x, x_dot, theta, theta_dot] = self.state[i];
            let force = if action == 1 { FORCE } else { -FORCE };
            let (sin, cos) = theta.sin_cos();
            let temp = (force + POLE_MOMENT * theta_dot * theta_dot * sin) / TOTAL_MASS;
            let theta_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4.0 / 3.0 - POLE_MASS * cos * cos / TOTAL_MASS));
            let x_acc = temp - POLE_MOMENT * theta_acc * cos / TOTAL_MASS;
            // Explicit Euler, as in the original formulation
            self.state[i] = [x + DT * x_dot, x_dot + DT * x_acc, theta + DT * theta_dot, theta_dot + DT * theta_acc];
            self.steps[i] += 1;

            let s = self.state[i];
            let terminated = s[0].abs() > X_LIMIT || s[2].abs() > THETA_LIMIT;
            let truncated = !terminated && self.steps[i] >= self.max_steps;
            buf.rewards[i] = 1.0;
            buf.terminated[i] = terminated as u8;
            buf.truncated[i] = truncated as u8;
            if terminated || truncated {
                if truncated {
                    buf.final_obs[i * 4..i * 4 + 4].copy_from_slice(&s);
                }
                buf.episodes.push(EpisodeInfo { mode: GameMode::TheVoid, env: i, length: self.steps[i], mean_return: self.steps[i] as f32, blue_return: None, scored_by: None, truncated, partial: false });
                self.reset_one(i);
            }
            buf.obs[i * 4..i * 4 + 4].copy_from_slice(&self.state[i]);
        }
    }
}
