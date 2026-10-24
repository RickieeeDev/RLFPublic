//! Rewards: composable components, combined with weights and team/zero-sum shaping.

use crate::mode::{ModeInfo, opponent};
use crate::GameState;
use rlf_common::CompSum;
use rocketsim::{Team, consts};

pub trait RewardFn: RewardClone + Send {
    fn name(&self) -> &str;
    /// Called after every episode reset
    fn reset(&mut self, _state: &GameState, _info: &ModeInfo) {}
    /// Writes one reward per car into `out`
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]);
    /// Per-component logging hook (only `CombinedReward` has components)
    fn drain_stats(&mut self, _into: &mut RewardStats) {}
}

pub trait RewardClone {
    fn clone_box(&self) -> Box<dyn RewardFn>;
}

impl<T: RewardFn + Clone + 'static> RewardClone for T {
    fn clone_box(&self) -> Box<dyn RewardFn> {
        Box::new(self.clone())
    }
}

/// Running mean of each component's raw (unweighted) value per agent step
#[derive(Clone, Debug, Default)]
pub struct RewardStats {
    pub entries: Vec<(String, CompSum, u64)>,
}

impl RewardStats {
    pub fn add(&mut self, name: &str, sum: CompSum, count: u64) {
        match self.entries.iter_mut().find(|e| e.0 == name) {
            Some(e) => {
                e.1.add_comp(sum);
                e.2 += count;
            }
            None => self.entries.push((name.to_string(), sum, count)),
        }
    }

    pub fn means(&self) -> Vec<(&str, f32)> {
        self.entries.iter().map(|(n, s, c)| (n.as_str(), if *c == 0 { 0.0 } else { s.value() / *c as f32 })).collect()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Σ weight · component, then team shaping:
/// r_i ← (1 − team_spirit) · r_i + team_spirit · mean(own team) − opp_scale · mean(opponents).
/// opp_scale = 1 makes the game zero-sum between teams.
pub struct CombinedReward {
    parts: Vec<(Box<dyn RewardFn>, f32)>,
    pub team_spirit: f32,
    pub opp_scale: f32,
    scratch: Vec<f32>,
    total: Vec<f32>,
    stats: Vec<(CompSum, u64)>,
}

impl Clone for CombinedReward {
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.iter().map(|(r, w)| (r.clone_box(), *w)).collect(),
            team_spirit: self.team_spirit,
            opp_scale: self.opp_scale,
            scratch: Vec::new(),
            total: Vec::new(),
            stats: vec![(CompSum::default(), 0); self.parts.len()],
        }
    }
}

impl CombinedReward {
    pub fn new(parts: Vec<(Box<dyn RewardFn>, f32)>) -> Self {
        let n = parts.len();
        Self { parts, team_spirit: 0.0, opp_scale: 0.0, scratch: Vec::new(), total: Vec::new(), stats: vec![(CompSum::default(), 0); n] }
    }

    pub fn with_team_shaping(mut self, team_spirit: f32, opp_scale: f32) -> Self {
        self.team_spirit = team_spirit;
        self.opp_scale = opp_scale;
        self
    }
}

impl RewardFn for CombinedReward {
    fn name(&self) -> &str {
        "combined"
    }

    fn reset(&mut self, state: &GameState, info: &ModeInfo) {
        for (r, _) in &mut self.parts {
            r.reset(state, info);
        }
    }

    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        let n = state.num_cars();
        self.total.clear();
        self.total.resize(n, 0.0);
        self.scratch.resize(n, 0.0);
        for (k, (r, w)) in self.parts.iter_mut().enumerate() {
            self.scratch.fill(0.0);
            r.compute(state, info, &mut self.scratch);
            let (sum, count) = &mut self.stats[k];
            for (t, &v) in self.total.iter_mut().zip(&self.scratch) {
                *t = w.mul_add(v, *t);
                sum.add(v);
            }
            *count += n as u64;
        }

        if self.team_spirit == 0.0 && self.opp_scale == 0.0 {
            out.copy_from_slice(&self.total);
            return;
        }
        let team_mean = |team: Team| {
            let (mut s, mut c) = (CompSum::default(), 0u32);
            for (car, &r) in state.cars.iter().zip(&self.total) {
                if car.team == team {
                    s.add(r);
                    c += 1;
                }
            }
            if c == 0 { None } else { Some(s.value() / c as f32) }
        };
        let means = [team_mean(Team::Blue), team_mean(Team::Orange)];
        for (i, car) in state.cars.iter().enumerate() {
            let own = means[car.team as usize].unwrap_or(0.0);
            let opp = means[opponent(car.team) as usize].unwrap_or(0.0);
            let shaped = (1.0 - self.team_spirit).mul_add(self.total[i], self.team_spirit * own);
            out[i] = (-self.opp_scale).mul_add(opp, shaped);
        }
    }

    fn drain_stats(&mut self, into: &mut RewardStats) {
        for ((r, _), (sum, count)) in self.parts.iter().zip(&mut self.stats) {
            into.add(r.name(), *sum, *count);
            *sum = CompSum::default();
            *count = 0;
        }
    }
}

// ---- Components ----

/// +1 when the car's team scores, −concede_scale when it concedes
#[derive(Clone, Debug)]
pub struct GoalReward {
    pub concede_scale: f32,
}

impl Default for GoalReward {
    fn default() -> Self {
        Self { concede_scale: 1.0 }
    }
}

impl RewardFn for GoalReward {
    fn name(&self) -> &str {
        "goal"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        if let Some(scorer) = state.goal_scored_by {
            for (o, c) in out.iter_mut().zip(&state.cars) {
                *o = if c.team == scorer { 1.0 } else { -self.concede_scale };
            }
        }
    }
}

/// 1 per step the car touches the ball, plus `height_bonus` × ball height (0 at rest, 1 at ceiling)
#[derive(Clone, Debug, Default)]
pub struct TouchBallReward {
    pub height_bonus: f32,
}

impl RewardFn for TouchBallReward {
    fn name(&self) -> &str {
        "touch"
    }
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        let rest_z = info.floor_z + consts::ball::get_radius(state.mode);
        let h = ((state.ball.pos.z - rest_z) / (info.extent.z - rest_z)).clamp(0.0, 1.0);
        for (o, c) in out.iter_mut().zip(&state.cars) {
            if c.touched_ball {
                *o = self.height_bonus.mul_add(h, 1.0);
            }
        }
    }
}

/// Car velocity toward the ball / max car speed, in [−1, 1]
#[derive(Clone, Debug, Default)]
pub struct VelocityToBallReward;

impl RewardFn for VelocityToBallReward {
    fn name(&self) -> &str {
        "vel_to_ball"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            if !c.is_demoed {
                let dir = (state.ball.pos - c.pos).normalize_or_zero();
                *o = c.vel.dot(dir) / consts::car::MAX_SPEED;
            }
        }
    }
}

/// Ball velocity toward the goal the car's team attacks / max ball speed, in [−1, 1]
#[derive(Clone, Debug, Default)]
pub struct BallToGoalReward;

impl RewardFn for BallToGoalReward {
    fn name(&self) -> &str {
        "ball_to_goal"
    }
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        let per_team = [Team::Blue, Team::Orange].map(|t| {
            let dir = (info.opp_goal(t) - state.ball.pos).normalize_or_zero();
            state.ball.vel.dot(dir) / consts::ball::MAX_SPEED
        });
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = per_team[c.team as usize];
        }
    }
}

/// Cosine between the car's nose and the direction to the ball
#[derive(Clone, Debug, Default)]
pub struct FaceBallReward;

impl RewardFn for FaceBallReward {
    fn name(&self) -> &str {
        "face_ball"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            if !c.is_demoed {
                *o = c.forward.dot((state.ball.pos - c.pos).normalize_or_zero());
            }
        }
    }
}

/// Speed / max car speed
#[derive(Clone, Debug, Default)]
pub struct SpeedReward;

impl RewardFn for SpeedReward {
    fn name(&self) -> &str {
        "speed"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = c.vel.length() / consts::car::MAX_SPEED;
        }
    }
}

/// √(boost / 100): values keeping some boost, with diminishing returns
#[derive(Clone, Debug, Default)]
pub struct SaveBoostReward;

impl RewardFn for SaveBoostReward {
    fn name(&self) -> &str {
        "save_boost"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = (c.boost / 100.0).sqrt();
        }
    }
}

/// Boost gained this step / 100 (pickups only, spending is not penalized)
#[derive(Clone, Debug, Default)]
pub struct BoostPickupReward {
    prev: Vec<f32>,
}

impl RewardFn for BoostPickupReward {
    fn name(&self) -> &str {
        "boost_pickup"
    }
    fn reset(&mut self, state: &GameState, _: &ModeInfo) {
        self.prev = state.cars.iter().map(|c| c.boost).collect();
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        self.prev.resize(state.num_cars(), 0.0);
        for ((o, c), p) in out.iter_mut().zip(&state.cars).zip(&mut self.prev) {
            *o = (c.boost - *p).max(0.0) / 100.0;
            *p = c.boost;
        }
    }
}

/// +1 per demo inflicted, −victim_scale when demoed
#[derive(Clone, Debug)]
pub struct DemoReward {
    pub victim_scale: f32,
}

impl Default for DemoReward {
    fn default() -> Self {
        Self { victim_scale: 1.0 }
    }
}

impl RewardFn for DemoReward {
    fn name(&self) -> &str {
        "demo"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = c.demos_inflicted as f32 - if c.got_demoed { self.victim_scale } else { 0.0 };
        }
    }
}

/// 1 while the car is airborne (and not demoed)
#[derive(Clone, Debug, Default)]
pub struct AirReward;

impl RewardFn for AirReward {
    fn name(&self) -> &str {
        "air"
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = (!c.on_ground && !c.is_demoed) as u8 as f32;
        }
    }
}
