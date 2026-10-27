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

/// Team shaping of one reward component, per car i:
/// r_i ← (1 − team_spirit) · r_i + team_spirit · mean(own team) − opp_scale · mean(opponents).
/// team_spirit = 1 shares the reward equally within the team; opp_scale = 1 makes the component
/// zero-sum between teams (what one team gains, the other loses).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TeamShaping {
    pub team_spirit: f32,
    pub opp_scale: f32,
}

impl TeamShaping {
    pub fn new(team_spirit: f32, opp_scale: f32) -> Self {
        Self { team_spirit, opp_scale }
    }

    fn is_identity(self) -> bool {
        self.team_spirit == 0.0 && self.opp_scale == 0.0
    }
}

struct Part {
    reward: Box<dyn RewardFn>,
    weight: f32,
    /// None: the combined reward's default shaping
    shaping: Option<TeamShaping>,
}

/// Σ weight · shaped component. Each component is team-shaped on its own (see `TeamShaping`):
/// with its own shaping if it has one, else with the default. The shaping is linear, so giving
/// every component the same shaping equals shaping the weighted total.
pub struct CombinedReward {
    parts: Vec<Part>,
    pub default_shaping: TeamShaping,
    scratch: Vec<f32>,
    total: Vec<f32>,
    stats: Vec<(CompSum, u64)>,
    /// With `with_breakdown`: per component, each car's contribution to the last computed reward
    /// (component-major: `breakdown[k * cars + car]`); empty otherwise (training)
    breakdown: Option<Vec<f32>>,
}

impl Clone for CombinedReward {
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.iter().map(|p| Part { reward: p.reward.clone_box(), weight: p.weight, shaping: p.shaping }).collect(),
            default_shaping: self.default_shaping,
            scratch: Vec::new(),
            total: Vec::new(),
            stats: vec![(CompSum::default(), 0); self.parts.len()],
            breakdown: self.breakdown.as_ref().map(|_| Vec::new()),
        }
    }
}

impl CombinedReward {
    /// Components with weights, all using the default shaping (none until `with_team_shaping`)
    pub fn new(parts: Vec<(Box<dyn RewardFn>, f32)>) -> Self {
        let mut c = Self { parts: Vec::new(), default_shaping: TeamShaping::default(), scratch: Vec::new(), total: Vec::new(), stats: Vec::new(), breakdown: None };
        for (reward, weight) in parts {
            c = c.with_part(reward, weight, None);
        }
        c
    }

    /// Keeps each component's contribution to the last computed reward (see `breakdown`), e.g. for
    /// display. Off by default: training doesn't pay for it.
    pub fn with_breakdown(mut self) -> Self {
        self.breakdown = Some(Vec::new());
        self
    }

    /// Per component (in order): its name and each car's contribution to the last computed reward,
    /// weight × its (team-shaped) value. Summed over the components they give the step reward (up
    /// to f32 rounding: the reward itself is accumulated with fused multiply-adds). Empty without
    /// `with_breakdown`.
    pub fn breakdown(&self) -> Vec<(&str, &[f32])> {
        let Some(b) = &self.breakdown else { return Vec::new() };
        let cars = if self.parts.is_empty() { 0 } else { b.len() / self.parts.len() };
        self.parts.iter().enumerate().map(|(k, p)| (p.reward.name(), &b[k * cars..(k + 1) * cars])).collect()
    }

    /// Sets the default shaping (for components without their own)
    pub fn with_team_shaping(mut self, team_spirit: f32, opp_scale: f32) -> Self {
        self.default_shaping = TeamShaping::new(team_spirit, opp_scale);
        self
    }

    /// Adds a component; `shaping` None uses the default shaping
    pub fn with_part(mut self, reward: Box<dyn RewardFn>, weight: f32, shaping: Option<TeamShaping>) -> Self {
        self.parts.push(Part { reward, weight, shaping });
        self.stats.push((CompSum::default(), 0));
        self
    }
}

impl RewardFn for CombinedReward {
    fn name(&self) -> &str {
        "combined"
    }

    fn reset(&mut self, state: &GameState, info: &ModeInfo) {
        for p in &mut self.parts {
            p.reward.reset(state, info);
        }
    }

    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        let n = state.num_cars();
        self.total.clear();
        self.total.resize(n, 0.0);
        self.scratch.resize(n, 0.0);
        if let Some(b) = &mut self.breakdown {
            b.clear();
            b.resize(self.parts.len() * n, 0.0);
        }
        for (k, p) in self.parts.iter_mut().enumerate() {
            self.scratch.fill(0.0);
            p.reward.compute(state, info, &mut self.scratch);
            let (sum, count) = &mut self.stats[k];
            for &v in &self.scratch {
                sum.add(v);
            }
            *count += n as u64;

            let sh = p.shaping.unwrap_or(self.default_shaping);
            if sh.is_identity() {
                for (t, &v) in self.total.iter_mut().zip(&self.scratch) {
                    *t = p.weight.mul_add(v, *t);
                }
                if let Some(b) = &mut self.breakdown {
                    for (o, &v) in b[k * n..(k + 1) * n].iter_mut().zip(&self.scratch) {
                        *o = p.weight * v;
                    }
                }
                continue;
            }
            let scratch = &self.scratch;
            let team_mean = |team: Team| {
                let (mut s, mut c) = (CompSum::default(), 0u32);
                for (car, &v) in state.cars.iter().zip(scratch) {
                    if car.team == team {
                        s.add(v);
                        c += 1;
                    }
                }
                if c == 0 { None } else { Some(s.value() / c as f32) }
            };
            let means = [team_mean(Team::Blue), team_mean(Team::Orange)];
            for (i, car) in state.cars.iter().enumerate() {
                let own = means[car.team as usize].unwrap_or(0.0);
                let opp = means[opponent(car.team) as usize].unwrap_or(0.0);
                let shaped = (1.0 - sh.team_spirit).mul_add(scratch[i], sh.team_spirit * own);
                let shaped = (-sh.opp_scale).mul_add(opp, shaped);
                self.total[i] = p.weight.mul_add(shaped, self.total[i]);
                if let Some(b) = &mut self.breakdown {
                    b[k * n + i] = p.weight * shaped;
                }
            }
        }
        out.copy_from_slice(&self.total);
    }

    fn drain_stats(&mut self, into: &mut RewardStats) {
        for (p, (sum, count)) in self.parts.iter().zip(&mut self.stats) {
            into.add(p.reward.name(), *sum, *count);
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

/// Boost gained this step / 100 (pickups only, spending is not penalized). Only steps with a pad
/// pickup event count, so the boost a demoed car respawns with is not rewarded.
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
            if c.boost_pickups > 0 {
                *o = (c.boost - *p).max(0.0) / 100.0;
            }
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
