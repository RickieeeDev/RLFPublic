//! Interface between the trainer and a batch of environments.

use rlf_env::{EnvPool, StepBuffers};

/// A batch of environments stepped together, with auto-reset. The same contract as `EnvPool`:
/// after `step`, `buf.obs` holds the next observations (fresh ones for agents whose episode
/// ended), and `buf.final_obs` the last observation of truncated episodes.
pub trait VecEnv {
    fn num_agents(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn num_actions(&self) -> usize;
    fn new_buffers(&self) -> StepBuffers;
    fn reset(&mut self, obs: &mut [f32]);
    fn step(&mut self, actions: &[u32], buf: &mut StepBuffers);
    /// Mean raw value of each reward component since the last call
    fn reward_stats(&mut self) -> Vec<(String, f32)> {
        Vec::new()
    }

    /// An agent index splitting the batch into two parts that can be stepped separately with
    /// `step_range` (so the CPU can step one part while the GPU works on the other). None if
    /// partial stepping is not supported.
    fn split_point(&self) -> Option<usize> {
        None
    }

    /// Steps agents `start..end` only, where the range is `0..split_point()` or
    /// `split_point()..num_agents()`. Writes only their slices of `buf`; `buf.episodes` lists
    /// only their finished episodes.
    fn step_range(&mut self, _start: usize, _end: usize, _actions: &[u32], _buf: &mut StepBuffers) {
        unimplemented!("this VecEnv does not support partial stepping")
    }
}

impl VecEnv for EnvPool {
    fn num_agents(&self) -> usize {
        EnvPool::num_agents(self)
    }
    fn obs_dim(&self) -> usize {
        EnvPool::obs_dim(self)
    }
    fn num_actions(&self) -> usize {
        EnvPool::num_actions(self)
    }
    fn new_buffers(&self) -> StepBuffers {
        EnvPool::new_buffers(self)
    }
    fn reset(&mut self, obs: &mut [f32]) {
        EnvPool::reset(self, obs)
    }
    fn step(&mut self, actions: &[u32], buf: &mut StepBuffers) {
        EnvPool::step(self, actions, buf)
    }
    fn reward_stats(&mut self) -> Vec<(String, f32)> {
        self.drain_reward_stats().means().into_iter().map(|(n, v)| (n.to_string(), v)).collect()
    }

    fn split_point(&self) -> Option<usize> {
        // Split between envs, as close to half the agents as possible
        let offs = self.agent_offsets();
        let half = EnvPool::num_agents(self) / 2;
        let k = offs.iter().position(|&a| a >= half)?;
        let split = offs[k];
        (split > 0 && split < EnvPool::num_agents(self)).then_some(split)
    }

    fn step_range(&mut self, start: usize, end: usize, actions: &[u32], buf: &mut StepBuffers) {
        let offs = self.agent_offsets();
        let e0 = offs.iter().position(|&a| a == start).expect("range must start at an env boundary");
        let e1 = offs.iter().position(|&a| a == end).expect("range must end at an env boundary");
        self.step_envs(e0..e1, actions, buf);
    }
}
