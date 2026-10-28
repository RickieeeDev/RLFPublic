//! Rewards: composable components, combined with weights and team/zero-sum shaping.

use crate::mode::{ModeInfo, opponent};
use crate::{CarData, GameState};
use rlf_common::CompSum;
use rocketsim::{Team, Vec3A, consts};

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

/// After a kickoff, on the first step with a touch: 1 for each car that touched, −penalty_scale
/// for the cars of a team that didn't touch (they lost the kickoff). Once per episode. An episode
/// is a kickoff when every car starts at rest (random starts give cars speed). Cars touching on
/// the same step all get the 1: a step's touches aren't ordered, so it's a tie.
#[derive(Clone, Debug)]
pub struct KickoffReward {
    pub penalty_scale: f32,
    pending: bool,
}

impl Default for KickoffReward {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl KickoffReward {
    pub fn new(penalty_scale: f32) -> Self {
        Self { penalty_scale, pending: false }
    }
}

impl RewardFn for KickoffReward {
    fn name(&self) -> &str {
        "kickoff"
    }
    fn reset(&mut self, state: &GameState, _: &ModeInfo) {
        self.pending = state.cars.iter().all(|c| c.vel == Vec3A::ZERO && c.ang_vel == Vec3A::ZERO);
    }
    fn compute(&mut self, state: &GameState, _: &ModeInfo, out: &mut [f32]) {
        if !self.pending || !state.cars.iter().any(|c| c.touched_ball) {
            return;
        }
        self.pending = false;
        let team_touched = [Team::Blue, Team::Orange].map(|t| state.cars.iter().any(|c| c.team == t && c.touched_ball));
        for (o, c) in out.iter_mut().zip(&state.cars) {
            *o = if c.touched_ball {
                1.0
            } else if !team_touched[c.team as usize] {
                -self.penalty_scale
            } else {
                0.0
            };
        }
    }
}

// Air dribble thresholds (seconds, uu, uu/s)
/// Contact-free time before a touch counts as a new tap
const AD_MIN_GAP: f32 = 0.2;
/// Longest time between taps of one dribble
const AD_MAX_GAP: f32 = 1.0;
/// Unbroken contact this long ends the dribble
const AD_GLUE_END: f32 = 0.3;
/// Speed the ball must leave the car with on a tap
const AD_BOUNCE_SPEED: f32 = 300.0;
/// Ball height above resting for a tap to count
const AD_MIN_HEIGHT: f32 = 200.0;
/// Taps beyond this don't pay more
const AD_MAX_CHAIN: u32 = 5;
/// World-bounce detection: slack to a wall plane, and velocity loss into it that gravity doesn't explain
const AD_WALL_MARGIN: f32 = 20.0;
const AD_WALL_DV: f32 = 250.0;

fn secs_to_ticks(s: f32) -> u64 {
    (s * consts::TICK_RATE).round() as u64
}

#[derive(Clone, Debug, Default)]
struct Dribble {
    /// Taps in the current dribble, 0 if none
    taps: u32,
    last_tap: u64,
    last_touch: Option<u64>,
    touched_prev: bool,
    contact_start: u64,
    roll_sum: f32,
    roll_steps: u32,
}

impl Dribble {
    fn end(&mut self) {
        self.taps = 0;
        self.roll_sum = 0.0;
        self.roll_steps = 0;
    }
}

/// Air dribbles made of separate taps. A tap is an airborne touch of a ball at least
/// `AD_MIN_HEIGHT` up, in front of / above the nose, after `AD_MIN_GAP` without contact, that
/// sends the ball away from the car at `AD_BOUNCE_SPEED` or more. Tap k ≥ 2 of a dribble pays
/// (1 + height_bonus · h) · min(k − 1, AD_MAX_CHAIN) · (1 + roll_bonus · roll), h the ball height
/// (0 at rest, 1 at the ceiling) and roll the mean |spin about the nose| / max spin since the last
/// tap. A goal from the dribble pays finish_bonus · min(k − 1, AD_MAX_CHAIN). Airborne contact
/// that lasts across steps (glueing) costs glue_penalty per second, and ends the dribble after
/// `AD_GLUE_END`. The dribble ends when the car lands, another car touches the ball, the ball gets
/// low or bounces off the world, a touch is not a tap, or `AD_MAX_GAP` passes without a tap.
#[derive(Clone, Debug)]
pub struct AirDribbleReward {
    pub roll_bonus: f32,
    pub height_bonus: f32,
    pub finish_bonus: f32,
    pub glue_penalty: f32,
    cars: Vec<Dribble>,
    prev_tick: u64,
    prev_ball_pos: Vec3A,
    prev_ball_vel: Vec3A,
}

impl Default for AirDribbleReward {
    fn default() -> Self {
        Self::new(0.5, 0.0, 2.0, 1.0)
    }
}

impl AirDribbleReward {
    pub fn new(roll_bonus: f32, height_bonus: f32, finish_bonus: f32, glue_penalty: f32) -> Self {
        Self { roll_bonus, height_bonus, finish_bonus, glue_penalty, cars: Vec::new(), prev_tick: 0, prev_ball_pos: Vec3A::ZERO, prev_ball_vel: Vec3A::ZERO }
    }

    /// Whether the ball bounced off a wall, the floor or the ceiling during the last `dt` seconds:
    /// it was headed for one of the field's bounding planes, could have reached it, and lost more
    /// speed toward it than gravity explains. Curved walls and corners are approximated by the
    /// planes.
    fn ball_hit_world(&self, vel: Vec3A, info: &ModeInfo, r: f32, dt: f32) -> bool {
        let (p, v) = (self.prev_ball_pos, self.prev_ball_vel);
        let expected = v + Vec3A::Z * (consts::GRAVITY_Z * dt);
        let e = info.extent;
        let planes = [(0, 1.0, e.x - r), (0, -1.0, e.x - r), (1, 1.0, e.y - r), (1, -1.0, e.y - r), (2, 1.0, e.z - r), (2, -1.0, -(info.floor_z + r))];
        planes.iter().any(|&(a, s, limit): &(usize, f32, f32)| {
            let reach = (s * v[a]).max(0.0).mul_add(dt, s * p[a]);
            reach >= limit - AD_WALL_MARGIN && s * (expected[a] - vel[a]) > AD_WALL_DV
        })
    }
}

impl RewardFn for AirDribbleReward {
    fn name(&self) -> &str {
        "air_dribble"
    }
    fn reset(&mut self, state: &GameState, _: &ModeInfo) {
        self.cars = vec![Dribble::default(); state.num_cars()];
        self.prev_tick = state.tick;
        self.prev_ball_pos = state.ball.pos;
        self.prev_ball_vel = state.ball.vel;
    }
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        self.cars.resize(state.num_cars(), Dribble::default());
        let ball = &state.ball;
        let r = consts::ball::get_radius(state.mode);
        let rest_z = info.floor_z + r;
        let dt = state.tick.saturating_sub(self.prev_tick) as f32 * consts::TICK_TIME;
        let touchers = state.cars.iter().filter(|c| c.touched_ball).count();
        let ball_high = ball.pos.z - rest_z >= AD_MIN_HEIGHT;
        // With a touch this step the velocity change is the touch's
        let ball_free = ball_high && (touchers > 0 || !self.ball_hit_world(ball.vel, info, r, dt));
        let h = ((ball.pos.z - rest_z) / (info.extent.z - rest_z)).clamp(0.0, 1.0);
        let tick = state.tick;

        for (i, ((o, c), d)) in out.iter_mut().zip(&state.cars).zip(&mut self.cars).enumerate() {
            let chain_scale = |taps: u32| (taps - 1).min(AD_MAX_CHAIN) as f32;
            let mut v = 0.0;
            if d.taps >= 2 && state.goal_scored_by == Some(c.team) && state.last_touch == Some(i) {
                v += self.finish_bonus * chain_scale(d.taps);
            }
            let airborne = !c.on_ground && !c.is_demoed;
            let contested = touchers > c.touched_ball as usize;
            if d.taps > 0 && (!airborne || !ball_free || contested || tick - d.last_tap > secs_to_ticks(AD_MAX_GAP)) {
                d.end();
            }
            if d.taps > 0 {
                d.roll_sum += (c.ang_vel.dot(c.forward).abs() / consts::car::MAX_ANG_SPEED).min(1.0);
                d.roll_steps += 1;
            }

            if c.touched_ball {
                if d.touched_prev {
                    if airborne && ball_high {
                        v -= self.glue_penalty * dt;
                        if tick - d.contact_start >= secs_to_ticks(AD_GLUE_END) {
                            d.end();
                        }
                    }
                } else {
                    d.contact_start = tick;
                    let gap_ok = d.last_touch.is_none_or(|t| tick - t >= secs_to_ticks(AD_MIN_GAP));
                    let to_ball = (ball.pos - c.pos).normalize_or_zero();
                    let separation = (ball.vel - c.vel).dot(to_ball);
                    let tap = airborne && ball_high && !contested && gap_ok && separation >= AD_BOUNCE_SPEED && to_ball.dot(c.forward) > 0.0 && to_ball.dot(c.up) > -0.2;
                    if tap {
                        d.taps += 1;
                        if d.taps >= 2 {
                            let roll = if d.roll_steps == 0 { 0.0 } else { d.roll_sum / d.roll_steps as f32 };
                            v += self.height_bonus.mul_add(h, 1.0) * chain_scale(d.taps) * self.roll_bonus.mul_add(roll, 1.0);
                        }
                        d.last_tap = tick;
                        d.roll_sum = 0.0;
                        d.roll_steps = 0;
                    } else {
                        d.end();
                    }
                }
                d.last_touch = Some(tick);
            }
            d.touched_prev = c.touched_ball;
            *o = v;
        }
        self.prev_tick = tick;
        self.prev_ball_pos = ball.pos;
        self.prev_ball_vel = ball.vel;
    }
}

// Team spacing thresholds on a Soccar-sized field (uu, s, uu/s); distances scale with the mode's
// field length
const SOCCAR_HALF_LENGTH: f32 = 5120.0;
/// Teammates closer than this are clumped
const TS_CLUMP_DIST: f32 = 1500.0;
/// A car reaching the ball within this time, driving at it, is committing
const TS_COMMIT_TIME: f32 = 1.0;
const TS_COMMIT_SPEED: f32 = 300.0;
/// How far the most goal-side car may be ahead of the ball before coverage is fully lost
const TS_COVER_DIST: f32 = 1500.0;

/// Team spacing: penalties (≤ 0) for the three ways teammates get in each other's way. Each part
/// is in [0, 1] before its scale; cars without an alive teammate (1v1, demoed) get 0.
/// - clump: (1 − d / TS_CLUMP_DIST)² for the nearest alive teammate at distance d
/// - double commit: driving at the ball (≥ TS_COMMIT_SPEED, arrival t < TS_COMMIT_TIME) while a
///   teammate also is and arrives sooner: 1 − t / TS_COMMIT_TIME. The first man is never
///   penalized, so the challenge itself stays free; only the second man is told to back off.
/// - coverage: no alive teammate is goal-side of the ball (between it and the own goal). With g
///   how far the most goal-side car is ahead of the ball: min(1, g / TS_COVER_DIST) × threat²,
///   threat being the ball's position from the opponent back wall (0) to the own (1), so pushing
///   up on offense costs little and leaving the net open on defense costs a lot. Given to every
///   alive teammate but the one nearest the ball (the challenger), whose job isn't to be back.
///
/// Distances scale with the field length, so the reward means the same in every mode.
#[derive(Clone, Debug)]
pub struct TeamSpacingReward {
    pub clump_scale: f32,
    pub double_commit_scale: f32,
    pub coverage_scale: f32,
}

impl Default for TeamSpacingReward {
    fn default() -> Self {
        Self { clump_scale: 0.5, double_commit_scale: 1.0, coverage_scale: 1.0 }
    }
}

/// Time for a car to reach the ball at its current speed toward it, if it is committing
fn commit_time(c: &CarData, ball: Vec3A) -> Option<f32> {
    let to_ball = ball - c.pos;
    let dist = to_ball.length();
    let approach = if dist > 0.0 { c.vel.dot(to_ball) / dist } else { f32::INFINITY };
    if approach < TS_COMMIT_SPEED {
        return None;
    }
    let t = dist / approach;
    (t < TS_COMMIT_TIME).then_some(t)
}

impl RewardFn for TeamSpacingReward {
    fn name(&self) -> &str {
        "team_spacing"
    }
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        let scale = info.extent.y / SOCCAR_HALF_LENGTH;
        let (clump_dist, cover_dist) = (TS_CLUMP_DIST * scale, TS_COVER_DIST * scale);
        let ball = state.ball.pos;
        let alive = |c: &CarData| !c.is_demoed;

        // Per team: alive cars, the most goal-side margin, the car nearest the ball
        let mut alive_count = [0usize; 2];
        let mut goal_side = [f32::NEG_INFINITY; 2];
        let mut nearest: [Option<(usize, f32)>; 2] = [None; 2];
        for (i, c) in state.cars.iter().enumerate().filter(|(_, c)| alive(c)) {
            let t = c.team as usize;
            let side = info.own_goal(c.team).y.signum();
            alive_count[t] += 1;
            goal_side[t] = goal_side[t].max((c.pos.y - ball.y) * side);
            let d = c.pos.distance_squared(ball);
            if nearest[t].is_none_or(|(_, nd)| d < nd) {
                nearest[t] = Some((i, d));
            }
        }

        for (i, (o, c)) in out.iter_mut().zip(&state.cars).enumerate() {
            let t = c.team as usize;
            if !alive(c) || alive_count[t] < 2 {
                continue;
            }
            let mates = || state.cars.iter().enumerate().filter(move |&(j, m)| j != i && m.team == c.team && alive(m));

            let nearest_mate = mates().map(|(_, m)| c.pos.distance(m.pos)).fold(f32::INFINITY, f32::min);
            let clump = if nearest_mate < clump_dist { (1.0 - nearest_mate / clump_dist).powi(2) } else { 0.0 };

            let double_commit = match commit_time(c, ball) {
                Some(ti) => {
                    let mate_first = mates().any(|(j, m)| commit_time(m, ball).is_some_and(|tj| tj < ti || (tj == ti && j < i)));
                    if mate_first { 1.0 - ti / TS_COMMIT_TIME } else { 0.0 }
                }
                None => 0.0,
            };

            let coverage = if goal_side[t] < 0.0 && nearest[t].map(|(j, _)| j) != Some(i) {
                let side = info.own_goal(c.team).y.signum();
                let threat = ((ball.y * side / info.extent.y + 1.0) * 0.5).clamp(0.0, 1.0);
                (-goal_side[t] / cover_dist).min(1.0) * threat * threat
            } else {
                0.0
            };

            *o = -(self.clump_scale * clump + self.double_commit_scale * double_commit + self.coverage_scale * coverage);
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
