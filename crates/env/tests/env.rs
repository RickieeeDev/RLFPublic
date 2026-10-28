//! Environment layer tests. They need the soccar collision meshes in <workspace>/collision_meshes.

use rlf_common::Rng;
use rlf_env::reward::{BallToGoalReward, FaceBallReward, GoalReward, TouchBallReward, VelocityToBallReward};
use rlf_env::*;
use rocketsim::{Arena, Vec3A};
use std::sync::Arc;

const MESHES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../collision_meshes");
const SOCCAR_FAMILY: [GameMode; 3] = [GameMode::Soccar, GameMode::Heatseeker, GameMode::Snowday];

fn components(reward: Box<dyn RewardFn>, terminals: Vec<Box<dyn TerminalCondition>>, setter: Box<dyn StateSetter>) -> EnvComponents {
    EnvComponents { obs: Arc::new(DefaultObs), actions: Arc::new(DiscreteActions::new()), reward, terminals, setter }
}

fn default_components() -> EnvComponents {
    let reward = CombinedReward::new(vec![
        (Box::new(GoalReward::default()), 10.0),
        (Box::new(TouchBallReward::default()), 0.5),
        (Box::new(VelocityToBallReward), 0.05),
        (Box::new(BallToGoalReward), 0.1),
    ]);
    components(Box::new(reward), vec![Box::new(GoalScored), Box::new(Timeout::new(300))], Box::new(KickoffSetter))
}

#[derive(Clone)]
struct ConstantReward;
impl RewardFn for ConstantReward {
    fn name(&self) -> &str { "constant" }
    fn compute(&mut self, _: &GameState, _: &ModeInfo, out: &mut [f32]) { out.fill(1.0); }
}

struct PassiveActions;
impl ActionParser for PassiveActions {
    fn num_actions(&self) -> usize { 1 }
    fn parse(&self, _: u32, _: &GameState, _: usize) -> rocketsim::CarControls { rocketsim::CarControls::default() }
}

#[test]
fn staggered_startup_advances_real_state_and_preserves_episode_semantics() {
    for (horizon, stride, timeout) in [(8, 2, 8), (13, 4, 3)] {
        let make = || {
            let mut c = components(Box::new(CombinedReward::new(vec![(Box::new(ConstantReward), 1.0)])), vec![Box::new(Timeout::new(timeout))], Box::new(KickoffSetter));
            c.actions = Arc::new(PassiveActions);
            EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 1, 1); 8], c, MESHES, 51).unwrap()
        };
        let (mut pool, mut manual) = (make(), make());
        let (mut buf, mut reference) = (pool.new_buffers(), manual.new_buffers());
        pool.stagger_next_reset(horizon, stride, 73);
        pool.reset(&mut buf.obs);
        manual.reset(&mut reference.obs);
        let offsets = pool.startup_stats().offsets.clone();
        assert_eq!(pool.startup_stats().arena_steps, offsets.iter().map(|&n| n as u64).sum::<u64>());
        assert_eq!(pool.startup_stats().agent_steps, 2 * pool.startup_stats().arena_steps);
        assert!(offsets.iter().all(|&n| n < horizon && n % stride == 0));
        for (i, &steps) in offsets.iter().enumerate() {
            for _ in 0..steps { manual.step_envs(i..i + 1, &[0, 0], &mut reference); }
        }
        assert_eq!(buf.obs, reference.obs, "warm-up must really advance the simulator");
        assert!(pool.drain_reward_stats().entries.iter().all(|(_, _, count)| *count == 0), "warm-up leaked into reward statistics");
        let mut first_period = Vec::new();
        for t in 1..=2 * timeout {
            pool.step(&[0; 16], &mut buf);
            for (i, &offset) in offsets.iter().enumerate() {
                let due = (offset + t) % timeout == 0;
                assert_eq!(buf.truncated[2 * i], due as u8, "env {i}, step {t}");
                assert_eq!(buf.terminated[2 * i], 0);
            }
            for ep in &buf.episodes {
                assert_eq!(ep.length, timeout);
                assert_eq!(ep.mean_return, timeout as f32);
                let age = offsets[ep.env] % timeout;
                assert_eq!(ep.partial, age > 0 && t == timeout - age, "tag the initial partial episode without hiding its reset");
            }
            if t <= timeout { first_period.push(buf.truncated.iter().filter(|&&d| d != 0).count()); }
        }
        if horizon == 8 { assert_eq!(first_period, [0, 4, 0, 4, 0, 4, 0, 4]); }
        // Staggering is consumed once, not re-applied on future explicit resets.
        pool.reset(&mut buf.obs);
        assert_eq!(pool.startup_stats().arena_steps, 0);
        for t in 1..=timeout {
            pool.step(&[0; 16], &mut buf);
            assert!(buf.truncated.iter().all(|&d| d == (t == timeout) as u8));
        }
    }
}

#[test]
fn staggered_startup_is_reproducible_across_worker_counts() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            let mut p = EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 1, 1); 8], default_components(), MESHES, 19).unwrap();
            p.stagger_next_reset(32, 4, 71);
            let mut b = p.new_buffers();
            p.reset(&mut b.obs);
            (p.startup_stats().offsets.clone(), b.obs)
        })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn action_table_is_valid_and_unique() {
    let a = DiscreteActions::new();
    let t = a.table();
    println!("{} discrete actions", t.len());
    for (i, x) in t.iter().enumerate() {
        for v in [x.throttle, x.steer, x.pitch, x.yaw, x.roll] {
            assert!((-1.0..=1.0).contains(&v));
        }
        for y in &t[i + 1..] {
            let same = x.throttle == y.throttle && x.steer == y.steer && x.pitch == y.pitch && x.yaw == y.yaw && x.roll == y.roll && x.jump == y.jump && x.boost == y.boost && x.handbrake == y.handbrake;
            assert!(!same, "duplicate action {x:?}");
        }
    }
}

#[test]
fn pad_mirror_is_an_involution() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let info = ModeInfo::new(&Arena::new(GameMode::Soccar));
    assert_eq!(info.num_pads(), 34);
    for i in 0..info.num_pads() {
        let j = info.pad_mirror[i];
        assert_eq!(info.pad_mirror[j], i);
        assert!((info.pad_pos[j] - mirror(info.pad_pos[i])).length() < 1.0);
        assert_eq!(info.pad_is_big[i], info.pad_is_big[j]);
    }
}

#[test]
fn goal_targets_are_mirrored() {
    init_meshes(MESHES, &SOCCAR_FAMILY).unwrap();
    for mode in SOCCAR_FAMILY {
        let info = ModeInfo::new(&Arena::new(mode));
        assert!(info.own_goal(Team::Blue).y < 0.0 && info.opp_goal(Team::Blue).y > 0.0);
        assert_eq!(info.own_goal(Team::Orange), mirror(info.own_goal(Team::Blue)));
    }
}

/// Kickoff spawns with the ball at rest in the center (Heatseeker's kickoff ball is off-center,
/// which is not symmetric), so the whole field is point-symmetric
#[derive(Clone)]
struct CenteredKickoff;

impl StateSetter for CenteredKickoff {
    fn reset(&mut self, arena: &mut Arena, _: &ModeInfo, rng: &mut Rng) {
        arena.reset_to_random_kickoff(Some(rng.next_u64()));
        arena.edit_ball_state(|b| {
            b.phys.pos = Vec3A::new(0.0, 0.0, b.phys.pos.z);
            b.phys.vel = Vec3A::ZERO;
            b.phys.ang_vel = Vec3A::ZERO;
            b.hs_info.y_target_dir = 0;
        });
    }
}

/// On a symmetric field, Blue car i (in its view) must see exactly what Orange car i sees in its
/// mirrored view. This checks every mirrored quantity at once.
#[test]
fn kickoff_observations_are_team_symmetric() {
    init_meshes(MESHES, &SOCCAR_FAMILY).unwrap();
    for mode in SOCCAR_FAMILY {
        for size in 1..=3 {
            let comps = components(default_components().reward, vec![Box::new(GoalScored)], Box::new(CenteredKickoff));
            let mut pool = EnvPool::new(&[EnvConfig::new(mode, size, size)], comps, MESHES, 3).unwrap();
            let d = pool.obs_dim();
            let mut obs = vec![0.0; pool.num_agents() * d];
            pool.reset(&mut obs);
            for i in 0..size {
                let blue = &obs[i * d..(i + 1) * d];
                let orange = &obs[(size + i) * d..(size + i + 1) * d];
                for k in 0..d {
                    assert!((blue[k] - orange[k]).abs() < 1e-5, "{mode:?} {size}v{size} car {i}: obs[{k}] blue {} vs orange {}", blue[k], orange[k]);
                }
            }
        }
    }
}

#[derive(Clone)]
struct BallIntoGoal {
    /// +1: ball heads into the +Y (Orange) goal, so Blue scores
    side: f32,
}

impl StateSetter for BallIntoGoal {
    fn reset(&mut self, arena: &mut Arena, _: &ModeInfo, rng: &mut Rng) {
        arena.reset_to_random_kickoff(Some(rng.next_u64()));
        let side = self.side;
        arena.edit_ball_state(|b| {
            b.phys.pos = Vec3A::new(0.0, 5000.0 * side, 200.0);
            b.phys.vel = Vec3A::new(0.0, 3000.0 * side, 0.0);
        });
    }
}

#[test]
fn goal_is_detected_and_attributed() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    for (side, scorer) in [(1.0, Team::Blue), (-1.0, Team::Orange)] {
        let comps = components(Box::new(GoalReward::default()), vec![Box::new(GoalScored), Box::new(Timeout::new(100))], Box::new(BallIntoGoal { side }));
        let mut pool = EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 2, 2)], comps, MESHES, 1).unwrap();
        let mut buf = pool.new_buffers();
        pool.reset(&mut buf.obs);
        let actions = vec![0u32; pool.num_agents()];
        let mut steps = 0;
        while buf.episodes.is_empty() {
            pool.step(&actions, &mut buf);
            steps += 1;
            assert!(steps < 20, "no goal");
        }
        let ep = buf.episodes[0];
        assert_eq!(ep.scored_by, Some(scorer));
        assert!(!ep.truncated);
        for (i, &r) in buf.rewards.iter().enumerate() {
            let team = if i < 2 { Team::Blue } else { Team::Orange };
            assert_eq!(r, if team == scorer { 1.0 } else { -1.0 });
            assert_eq!(buf.terminated[i], 1);
            assert_eq!(buf.truncated[i], 0);
        }
        // Auto-reset put the ball back out of the goal
        assert!(pool.state(0).ball.pos.y.abs() < 5100.0 && pool.state(0).goal_scored_by.is_none());
    }
}

#[test]
fn timeout_truncates_with_final_obs() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let comps = components(Box::new(GoalReward::default()), vec![Box::new(GoalScored), Box::new(Timeout::new(5))], Box::new(KickoffSetter));
    let mut pool = EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 1, 1)], comps, MESHES, 1).unwrap();
    let mut buf = pool.new_buffers();
    pool.reset(&mut buf.obs);
    let actions = vec![2u32; 2];
    for step in 1..=5 {
        let before = buf.obs.clone();
        pool.step(&actions, &mut buf);
        let done = step == 5;
        assert_eq!(buf.truncated[0], done as u8, "step {step}");
        assert_eq!(buf.terminated[0], 0);
        if done {
            assert_eq!(buf.episodes.len(), 1);
            assert_eq!(buf.episodes[0].length, 5);
            // The final obs is the moved-on state, the new obs is a fresh kickoff
            assert_ne!(buf.final_obs, buf.obs);
            assert_ne!(buf.final_obs, before);
        }
    }
}

#[test]
fn same_seed_is_bit_identical() {
    init_meshes(MESHES, &SOCCAR_FAMILY).unwrap();
    let configs = [EnvConfig::new(GameMode::Soccar, 1, 1), EnvConfig::new(GameMode::Heatseeker, 2, 2), EnvConfig::new(GameMode::Snowday, 3, 3)];
    let run = || {
        let comps = components(default_components().reward, vec![Box::new(GoalScored), Box::new(Timeout::new(40))], Box::new(WeightedSetter::new(vec![(Box::new(KickoffSetter), 1.0), (Box::new(RandomSetter::default()), 1.0)])));
        let mut pool = EnvPool::new(&configs, comps, MESHES, 77).unwrap();
        let mut buf = pool.new_buffers();
        pool.reset(&mut buf.obs);
        let mut rng = Rng::new(5);
        let mut trace = Vec::new();
        for _ in 0..100 {
            let actions: Vec<u32> = (0..pool.num_agents()).map(|_| rng.below(pool.num_actions() as u64) as u32).collect();
            pool.step(&actions, &mut buf);
            trace.extend(buf.obs.iter().map(|x| x.to_bits()));
            trace.extend(buf.rewards.iter().map(|x| x.to_bits()));
        }
        trace
    };
    assert!(run() == run(), "two runs with the same seed diverged");
}

#[test]
fn zero_sum_shaping_sums_to_zero() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let reward = CombinedReward::new(vec![(Box::new(VelocityToBallReward), 1.0), (Box::new(BallToGoalReward), 1.0)]).with_team_shaping(0.3, 1.0);
    let comps = components(Box::new(reward), vec![Box::new(Timeout::new(50))], Box::new(RandomSetter::default()));
    let mut pool = EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 3, 3)], comps, MESHES, 9).unwrap();
    let mut buf = pool.new_buffers();
    pool.reset(&mut buf.obs);
    let mut rng = Rng::new(1);
    for _ in 0..50 {
        let actions: Vec<u32> = (0..6).map(|_| rng.below(pool.num_actions() as u64) as u32).collect();
        pool.step(&actions, &mut buf);
        let total: f32 = buf.rewards.iter().sum();
        let scale: f32 = buf.rewards.iter().map(|r| r.abs()).sum::<f32>().max(1e-6);
        assert!(total.abs() <= 1e-5 * scale, "sum {total}");
    }
    let stats = pool.drain_reward_stats();
    assert_eq!(stats.means().len(), 2);
}

/// Random play in every available mode and team size: finite, bounded observations
#[test]
fn random_play_gives_finite_obs_everywhere() {
    let mut modes = SOCCAR_FAMILY.to_vec();
    for m in [GameMode::Hoops, GameMode::Dropshot] {
        if init_meshes(MESHES, &[m]).is_ok() {
            modes.push(m);
        } else {
            println!("skipping {m:?}: no collision meshes");
        }
    }
    init_meshes(MESHES, &modes).unwrap();
    let configs: Vec<EnvConfig> = modes.iter().flat_map(|&m| [EnvConfig::new(m, 1, 1), EnvConfig::new(m, 2, 2), EnvConfig::new(m, 3, 3), EnvConfig::new(m, 1, 0)]).collect();
    let comps = components(default_components().reward, vec![Box::new(GoalScored), Box::new(NoTouchTimeout::new(60)), Box::new(Timeout::new(200))], Box::new(WeightedSetter::new(vec![(Box::new(KickoffSetter), 1.0), (Box::new(RandomSetter::default()), 1.0)])));
    let mut pool = EnvPool::new(&configs, comps, MESHES, 11).unwrap();
    let mut buf = pool.new_buffers();
    pool.reset(&mut buf.obs);
    let mut rng = Rng::new(2);
    let mut episodes = 0;
    let mut goals = 0;
    for _ in 0..1000 {
        let actions: Vec<u32> = (0..pool.num_agents()).map(|_| rng.below(pool.num_actions() as u64) as u32).collect();
        pool.step(&actions, &mut buf);
        assert!(buf.obs.iter().all(|x| x.is_finite() && x.abs() < 50.0), "bad obs value");
        assert!(buf.rewards.iter().all(|x| x.is_finite()));
        episodes += buf.episodes.len();
        goals += buf.episodes.iter().filter(|e| e.scored_by.is_some()).count();
    }
    println!("{} agents, obs dim {}, {episodes} episodes, {goals} goals", pool.num_agents(), pool.obs_dim());
    assert!(episodes > 0);
}

/// Each component's own shaping: (A zero-sum with team spirit) + (B unshaped) equals the two
/// rewards run separately, step for step (same seed and actions, so the same states)
#[test]
fn per_component_shaping_equals_separate_rewards() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let shaped = TeamShaping::new(0.3, 0.5);
    let run = |reward: CombinedReward| {
        let comps = components(Box::new(reward), vec![Box::new(Timeout::new(40))], Box::new(RandomSetter::default()));
        let mut pool = EnvPool::new(&[EnvConfig::new(GameMode::Soccar, 2, 2)], comps, MESHES, 5).unwrap();
        let mut buf = pool.new_buffers();
        pool.reset(&mut buf.obs);
        let mut rng = Rng::new(4);
        let mut out = Vec::new();
        for _ in 0..40 {
            let actions: Vec<u32> = (0..4).map(|_| rng.below(pool.num_actions() as u64) as u32).collect();
            pool.step(&actions, &mut buf);
            out.extend_from_slice(&buf.rewards);
        }
        out
    };
    let mixed = run(CombinedReward::new(Vec::new()).with_part(Box::new(VelocityToBallReward), 2.0, Some(shaped)).with_part(Box::new(FaceBallReward), 0.5, None));
    let a = run(CombinedReward::new(vec![(Box::new(VelocityToBallReward), 2.0)]).with_team_shaping(0.3, 0.5));
    let b = run(CombinedReward::new(vec![(Box::new(FaceBallReward), 0.5)]));
    for (k, ((m, x), y)) in mixed.iter().zip(&a).zip(&b).enumerate() {
        assert!((m - (x + y)).abs() <= 1e-6 * (1.0 + m.abs()), "step/agent {k}: {m} vs {x} + {y}");
    }
    // The shaped part really is shaped: unshaped A differs
    let plain = run(CombinedReward::new(vec![(Box::new(VelocityToBallReward), 2.0)]));
    assert!(plain.iter().zip(&a).any(|(p, s)| (p - s).abs() > 1e-3));
}

/// `ModeInfo::for_mode` (no arena, used by the RLBot bot) equals the info of a real arena
#[test]
fn mode_info_without_an_arena_matches_the_arena() {
    for mode in MODES {
        if init_meshes(MESHES, &[mode]).is_err() {
            println!("skipping {mode:?}: no collision meshes");
            continue;
        }
        let arena = Arena::new_with_config(rocketsim::ArenaConfig::new(mode));
        let (a, b) = (ModeInfo::new(&arena), ModeInfo::for_mode(mode));
        assert_eq!(a.pad_pos, b.pad_pos, "{mode:?}");
        assert_eq!(a.pad_is_big, b.pad_is_big, "{mode:?}");
        assert_eq!(a.pad_mirror, b.pad_mirror, "{mode:?}");
        assert_eq!((a.extent, a.floor_z), (b.extent, b.floor_z), "{mode:?}");
    }
}

/// The per-component breakdown (for display) adds up to the step reward, with and without team
/// shaping, and costs nothing unless asked for
#[test]
fn reward_breakdown_adds_up_to_the_step_reward() {
    use rlf_env::reward_config::{RewardConfig, RewardSpec};
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let mut cfg = RewardConfig { opp_scale: 0.0, air: RewardSpec::weight(0.5), boost_pickup: RewardSpec::weight(2.0), ..RewardConfig::default() };
    cfg.touch = RewardSpec { weight: 5.0, shaping: Some(TeamShaping::new(0.3, 0.5)) };
    let mut reward = cfg.build().with_breakdown();
    assert!(cfg.build().breakdown().is_empty());

    let mut arena = Arena::new_with_config(rocketsim::ArenaConfig::new(GameMode::Soccar).with_rng_seed(3));
    for team in [Team::Blue, Team::Blue, Team::Orange, Team::Orange] {
        arena.add_car(team, rocketsim::CarBodyConfig::OCTANE);
    }
    arena.reset_to_random_kickoff(Some(4));
    let info = ModeInfo::new(&arena);
    let mut state = GameState::new(&arena);
    reward.reset(&state, &info);
    let actions = DiscreteActions::new();
    let mut rng = Rng::new(5);
    let mut out = vec![0.0f32; 4];
    for _ in 0..200 {
        for car in 0..4 {
            arena.set_car_controls(car, actions.parse(rng.below(actions.num_actions() as u64) as u32, &state, car));
        }
        for _ in 0..8 {
            for e in arena.step_tick() {
                state.record(e);
            }
        }
        state.refresh(&arena);
        reward.compute(&state, &info, &mut out);
        state.clear_events();
        let parts = reward.breakdown();
        assert_eq!(parts.len(), 7, "goal, touch, vel_to_ball, ball_to_goal, face_ball, boost_pickup, air");
        for car in 0..4 {
            let sum: f32 = parts.iter().map(|(_, v)| v[car]).sum();
            let scale: f32 = parts.iter().map(|(_, v)| v[car].abs()).sum();
            assert!((sum - out[car]).abs() <= 1e-5 * (1.0 + scale), "car {car}: parts {sum} vs reward {}", out[car]);
        }
    }
}

/// The kickoff reward goes to the first car(s) to touch the ball after a kickoff and the penalty
/// to the team that didn't touch, once, and never after a random start
#[test]
fn kickoff_reward_goes_to_the_first_toucher_once() {
    use rlf_env::reward::KickoffReward;
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    for (random_start, seed) in [(false, 1), (false, 2), (false, 3), (true, 4)] {
        let mut arena = Arena::new_with_config(rocketsim::ArenaConfig::new(GameMode::Soccar).with_rng_seed(seed));
        for team in [Team::Blue, Team::Orange] {
            arena.add_car(team, rocketsim::CarBodyConfig::OCTANE);
        }
        let info = ModeInfo::new(&arena);
        let mut rng = Rng::new(seed);
        if random_start {
            RandomSetter::default().reset(&mut arena, &info, &mut rng);
        } else {
            KickoffSetter.reset(&mut arena, &info, &mut rng);
        }
        let mut state = GameState::new(&arena);
        let mut reward = KickoffReward::default();
        reward.reset(&state, &info);
        // Blue drives at the ball, orange stays put: blue touches first
        arena.set_car_controls(0, rocketsim::CarControls { throttle: 1.0, boost: true, ..Default::default() });
        let (mut total, mut touched) = ([0.0f32; 2], false);
        for _ in 0..300 {
            let ball = state.ball.pos;
            let c = &state.cars[0];
            let steer = c.right.dot((ball - c.pos).normalize_or_zero()).clamp(-1.0, 1.0);
            arena.set_car_controls(0, rocketsim::CarControls { throttle: 1.0, boost: true, steer, ..Default::default() });
            state.clear_events();
            for _ in 0..8 {
                for e in arena.step_tick() {
                    state.record(e);
                }
            }
            state.refresh(&arena);
            let mut out = [0.0f32; 2];
            reward.compute(&state, &info, &mut out);
            if !touched && state.cars.iter().any(|c| c.touched_ball) {
                touched = true;
                let expect = if random_start { vec![0.0; 2] } else { vec![1.0, -1.0] };
                assert_eq!(out.to_vec(), expect, "seed {seed}: the first touch step");
            }
            total[0] += out[0];
            total[1] += out[1];
        }
        assert!(touched, "seed {seed}: blue never reached the ball");
        assert_eq!(total, if random_start { [0.0, 0.0] } else { [1.0, -1.0] }, "seed {seed}: blue wins the kickoff, orange is penalized");
    }
}

/// Scripted 1v1 soccar steps for the air dribble reward: blue airborne mid-field, nose 45° up,
/// the ball just above the nose
struct DribbleScript {
    state: GameState,
    info: ModeInfo,
    reward: rlf_env::reward::AirDribbleReward,
}

const DRIBBLE_DT: f32 = 8.0 / 120.0;

impl DribbleScript {
    fn new() -> Self {
        let forward = Vec3A::new(0.0, 1.0, 1.0).normalize();
        let car = |team, pos| CarData {
            team,
            pos,
            vel: Vec3A::ZERO,
            ang_vel: Vec3A::ZERO,
            forward,
            right: Vec3A::X,
            up: Vec3A::new(0.0, -1.0, 1.0).normalize(),
            boost: 50.0,
            on_ground: false,
            has_flip_or_jump: false,
            is_demoed: false,
            is_supersonic: false,
            controls: Default::default(),
            touched_ball: false,
            demos_inflicted: 0,
            got_demoed: false,
            bumps_inflicted: 0,
            boost_pickups: 0,
        };
        let blue = Vec3A::new(0.0, 0.0, 700.0);
        let state = GameState {
            mode: GameMode::Soccar,
            tick: 1000,
            cars: vec![car(Team::Blue, blue), car(Team::Orange, Vec3A::new(0.0, 3000.0, 17.0))],
            ball: BallData { pos: blue + Vec3A::new(0.0, 0.6, 0.8) * 150.0, vel: Vec3A::ZERO, ang_vel: Vec3A::ZERO, hs_target_dir: 0.0, ds_charge: 0, ds_target_dir: 0.0 },
            pads_active: Vec::new(),
            pad_cooldowns: Vec::new(),
            tiles: Vec::new(),
            goal_scored_by: None,
            last_touch: None,
        };
        let info = ModeInfo::for_mode(GameMode::Soccar);
        let mut reward = rlf_env::reward::AirDribbleReward::new(0.5, 0.0, 2.0, 1.0);
        reward.reset(&state, &info);
        Self { state, info, reward }
    }

    /// One step of 8 ticks: `f` sets up the step's state; the ball rests unless it changes that
    fn step(&mut self, f: impl FnOnce(&mut GameState)) -> [f32; 2] {
        self.state.tick += 8;
        self.state.clear_events();
        self.state.ball.vel = Vec3A::ZERO;
        f(&mut self.state);
        let mut out = [0.0; 2];
        self.reward.compute(&self.state, &self.info, &mut out);
        out
    }

    /// Blue taps the ball away at `speed` (relative, along car → ball)
    fn tap(&mut self, speed: f32) -> f32 {
        self.step(|s| {
            s.cars[0].touched_ball = true;
            s.last_touch = Some(0);
            s.ball.vel = s.cars[0].vel + (s.ball.pos - s.cars[0].pos).normalize() * speed;
        })[0]
    }

    fn idle(&mut self, steps: usize) -> f32 {
        (0..steps).map(|_| self.step(|_| {})[0]).sum()
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + b.abs())
}

#[test]
fn air_dribble_pays_taps_and_grows_with_the_chain() {
    let mut s = DribbleScript::new();
    assert_eq!(s.tap(500.0), 0.0, "the first tap starts the dribble");
    assert_eq!(s.idle(3), 0.0);
    assert!(close(s.tap(500.0), 1.0), "second tap");
    s.idle(3);
    assert!(close(s.tap(500.0), 2.0), "third tap");
    // Chain growth stops at AD_MAX_CHAIN (5)
    let mut last = 0.0;
    for _ in 0..6 {
        s.idle(3);
        last = s.tap(500.0);
    }
    assert!(close(last, 5.0), "capped: {last}");
}

#[test]
fn air_dribble_roll_raises_tap_pay_but_pays_nothing_alone() {
    let mut s = DribbleScript::new();
    s.state.cars[0].ang_vel = s.state.cars[0].forward * 5.5;
    assert_eq!(s.idle(20), 0.0, "spinning without taps");
    s.tap(500.0);
    s.idle(3);
    assert!(close(s.tap(500.0), 1.5), "full roll since the last tap: × (1 + roll_bonus)");
}

#[test]
fn air_dribble_glueing_is_penalized_and_never_pays() {
    let mut s = DribbleScript::new();
    let mut total = 0.0;
    for _ in 0..30 {
        // Ball held on the nose, moving with the car
        total += s.step(|st| {
            st.cars[0].touched_ball = true;
            st.cars[0].vel = Vec3A::new(0.0, 500.0, 500.0);
            st.ball.vel = st.cars[0].vel;
        })[0];
    }
    assert!(close(total, -29.0 * DRIBBLE_DT), "glue penalty per second of held contact: {total}");
}

#[test]
fn air_dribble_rejects_weak_early_and_misplaced_touches() {
    let mut s = DribbleScript::new();
    s.tap(500.0);
    s.idle(3);
    assert_eq!(s.tap(100.0), 0.0, "too soft: no bounce");
    s.idle(3);
    assert_eq!(s.tap(500.0), 0.0, "the soft touch ended the dribble: this tap starts a new one");
    s.idle(1);
    assert_eq!(s.tap(500.0), 0.0, "too soon after the last contact");

    let mut s = DribbleScript::new();
    s.tap(500.0);
    s.idle(3);
    s.state.ball.pos = s.state.cars[0].pos - s.state.cars[0].forward * 150.0;
    assert_eq!(s.tap(500.0), 0.0, "ball behind the car");
}

#[test]
fn air_dribble_ends_on_landing_contest_timeout_and_world_bounce() {
    type Breaker = fn(&mut DribbleScript);
    let breakers: [(&str, Breaker); 4] = [
        ("landing", |s| {
            s.step(|st| st.cars[0].on_ground = true);
            s.state.cars[0].on_ground = false;
        }),
        ("opponent touch", |s| {
            s.step(|st| st.cars[1].touched_ball = true);
        }),
        ("timeout", |s| {
            s.idle(16);
        }),
        ("wall bounce", |s| {
            // Ball flying into the +X wall, then coming back off it
            s.state.ball.pos = Vec3A::new(4096.0 - 91.25 - 30.0, 0.0, 855.0);
            s.step(|st| st.ball.vel = Vec3A::new(1000.0, 0.0, 0.0));
            s.step(|st| st.ball.vel = Vec3A::new(-600.0, 0.0, 0.0));
            s.state.ball.pos = s.state.cars[0].pos + Vec3A::new(0.0, 0.6, 0.8) * 150.0;
        }),
    ];
    for (what, breaker) in breakers {
        let mut s = DribbleScript::new();
        s.tap(500.0);
        s.idle(3);
        assert!(close(s.tap(500.0), 1.0), "{what}: second tap");
        s.idle(1);
        breaker(&mut s);
        s.idle(3);
        assert_eq!(s.tap(500.0), 0.0, "{what} ends the dribble");
        s.idle(3);
        assert!(close(s.tap(500.0), 1.0), "{what}: a new dribble's second tap");
    }
    // Control: a ball drifting near the wall without bouncing doesn't end it
    let mut s = DribbleScript::new();
    s.tap(500.0);
    s.idle(3);
    s.state.ball.pos.x = 4096.0 - 91.25 - 30.0;
    s.step(|st| st.ball.vel = Vec3A::new(1000.0, 0.0, 0.0));
    s.step(|st| st.ball.vel = Vec3A::new(1000.0, 0.0, -43.0));
    s.state.ball.pos = s.state.cars[0].pos + Vec3A::new(0.0, 0.6, 0.8) * 150.0;
    assert!(close(s.tap(500.0), 1.0), "no bounce, dribble still on");
}

#[test]
fn air_dribble_goal_pays_the_finish_bonus() {
    let mut s = DribbleScript::new();
    s.tap(500.0);
    s.idle(3);
    s.tap(500.0);
    s.idle(3);
    s.tap(500.0);
    let out = s.step(|st| st.goal_scored_by = Some(Team::Blue));
    assert!(close(out[0], 2.0 * 2.0) && out[1] == 0.0, "finish_bonus × chain scale: {out:?}");
}

/// Ally and opponent slots are filled nearest first
#[test]
fn other_car_slots_are_nearest_first() {
    init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
    let mut arena = Arena::new_with_config(rocketsim::ArenaConfig::new(GameMode::Soccar).with_rng_seed(1));
    for team in [Team::Blue, Team::Blue, Team::Blue, Team::Orange, Team::Orange, Team::Orange] {
        arena.add_car(team, rocketsim::CarBodyConfig::OCTANE);
    }
    let info = ModeInfo::new(&arena);
    let mut rng = Rng::new(2);
    let obs = DefaultObs;
    let d = obs.obs_dim();
    // 2 ally slots then 3 opponent slots of 27 at the end; relative position after flag + car (21)
    let slot_dist = |o: &[f32], k: usize| {
        let s = d - 5 * 27 + k * 27 + 21;
        Vec3A::new(o[s], o[s + 1], o[s + 2]).length()
    };
    let mut o = vec![0.0; d];
    for _ in 0..20 {
        RandomSetter::default().reset(&mut arena, &info, &mut rng);
        let state = GameState::new(&arena);
        for car in 0..6 {
            obs.build(&state, &info, car, &mut o);
            assert!(slot_dist(&o, 0) <= slot_dist(&o, 1), "allies");
            assert!(slot_dist(&o, 2) <= slot_dist(&o, 3) && slot_dist(&o, 3) <= slot_dist(&o, 4), "opponents");
        }
    }
}

// ---- Team spacing (hand-built states, no meshes) ----

fn spacing_car(team: Team, x: f32, y: f32, vel: Vec3A) -> CarData {
    CarData {
        team,
        pos: Vec3A::new(x, y, 17.0),
        vel,
        ang_vel: Vec3A::ZERO,
        forward: Vec3A::Y,
        right: Vec3A::X,
        up: Vec3A::Z,
        boost: 33.0,
        on_ground: true,
        has_flip_or_jump: true,
        is_demoed: false,
        is_supersonic: false,
        controls: Default::default(),
        touched_ball: false,
        demos_inflicted: 0,
        got_demoed: false,
        bumps_inflicted: 0,
        boost_pickups: 0,
    }
}

fn spacing_state(mode: GameMode, cars: Vec<CarData>, ball: Vec3A) -> GameState {
    GameState {
        mode,
        tick: 0,
        cars,
        ball: BallData { pos: ball, vel: Vec3A::ZERO, ang_vel: Vec3A::ZERO, hs_target_dir: 0.0, ds_charge: 0, ds_target_dir: 0.0 },
        pads_active: Vec::new(),
        pad_cooldowns: Vec::new(),
        tiles: Vec::new(),
        goal_scored_by: None,
        last_touch: None,
    }
}

fn spacing(reward: rlf_env::reward::TeamSpacingReward, state: &GameState) -> Vec<f32> {
    let mut r = reward;
    let mut out = vec![0.0; state.num_cars()];
    r.compute(state, &ModeInfo::for_mode(state.mode), &mut out);
    out
}

fn spacing_parts(clump: f32, double_commit: f32, coverage: f32) -> rlf_env::reward::TeamSpacingReward {
    rlf_env::reward::TeamSpacingReward { clump_scale: clump, double_commit_scale: double_commit, coverage_scale: coverage }
}

const BALL: Vec3A = Vec3A::new(0.0, 0.0, 93.0);

/// Orange well spread and goal-side, so only blue's spacing is under test
fn calm_orange() -> [CarData; 2] {
    [spacing_car(Team::Orange, -1500.0, 3000.0, Vec3A::ZERO), spacing_car(Team::Orange, 1500.0, 4500.0, Vec3A::ZERO)]
}

#[test]
fn team_spacing_is_zero_without_teammates_and_for_good_rotations() {
    let all = rlf_env::reward::TeamSpacingReward::default();
    // 1v1: both driving at the ball, nobody goal-side: no teammates, nothing to space
    let duel = spacing_state(GameMode::Soccar, vec![spacing_car(Team::Blue, 0.0, -400.0, Vec3A::Y * 1500.0), spacing_car(Team::Orange, 0.0, 400.0, Vec3A::Y * -1500.0)], BALL);
    assert_eq!(spacing(all.clone(), &duel), vec![0.0; 2]);
    // 2v2: blue first man challenges, second man waits back goal-side
    let mut cars = vec![spacing_car(Team::Blue, 0.0, -500.0, Vec3A::Y * 1000.0), spacing_car(Team::Blue, 0.0, -3500.0, Vec3A::ZERO)];
    cars.extend(calm_orange());
    assert_eq!(spacing(all, &spacing_state(GameMode::Soccar, cars, BALL)), vec![0.0; 4]);
}

#[test]
fn team_spacing_penalizes_clumped_teammates_both() {
    let mut cars = vec![spacing_car(Team::Blue, 0.0, -2000.0, Vec3A::ZERO), spacing_car(Team::Blue, 300.0, -2000.0, Vec3A::ZERO)];
    cars.extend(calm_orange());
    let out = spacing(spacing_parts(1.0, 0.0, 0.0), &spacing_state(GameMode::Soccar, cars.clone(), BALL));
    let want = -(1.0f32 - 300.0 / 1500.0).powi(2);
    assert!(close(out[0], want) && close(out[1], want) && out[2] == 0.0 && out[3] == 0.0, "{out:?}");

    // A demoed teammate isn't there: no clump, and the demoed car gets nothing
    cars[1].is_demoed = true;
    assert_eq!(spacing(spacing_parts(1.0, 1.0, 1.0), &spacing_state(GameMode::Soccar, cars, BALL)), vec![0.0; 4]);
}

#[test]
fn team_spacing_penalizes_only_the_second_man_of_a_double_commit() {
    // Both drive straight at the ball; A arrives first
    let at_ball = |x: f32, y: f32, speed: f32| {
        let dir = (BALL - Vec3A::new(x, y, 17.0)).normalize();
        spacing_car(Team::Blue, x, y, dir * speed)
    };
    let mut cars = vec![at_ball(0.0, -500.0, 1000.0), at_ball(-900.0, -900.0, 1500.0)];
    cars.extend(calm_orange());
    let t_b = (BALL - cars[1].pos).length() / 1500.0;
    assert!(t_b < 1.0 && (BALL - cars[0].pos).length() / 1000.0 < t_b);
    let out = spacing(spacing_parts(0.0, 1.0, 0.0), &spacing_state(GameMode::Soccar, cars.clone(), BALL));
    assert!(out[0] == 0.0 && close(out[1], -(1.0 - t_b)), "{out:?}");

    // Driving away, or too slowly, or too far to arrive within 1 s, isn't a commit
    for vel in [cars[1].vel * -1.0, cars[1].vel.normalize() * 250.0] {
        let mut c = cars.clone();
        c[1].vel = vel;
        assert_eq!(spacing(spacing_parts(0.0, 1.0, 0.0), &spacing_state(GameMode::Soccar, c, BALL))[1], 0.0);
    }
}

#[test]
fn team_spacing_coverage_hits_the_support_car_and_grows_with_the_threat() {
    // Ball in blue's half, both blue cars upfield of it: nobody between ball and goal
    let ball = Vec3A::new(0.0, -2000.0, 93.0);
    let mut cars = vec![spacing_car(Team::Blue, 0.0, -1500.0, Vec3A::ZERO), spacing_car(Team::Blue, 2500.0, 0.0, Vec3A::ZERO)];
    cars.extend(calm_orange());
    let out = spacing(spacing_parts(0.0, 0.0, 1.0), &spacing_state(GameMode::Soccar, cars.clone(), ball));
    // Most goal-side car is 500 ahead of the ball; threat = (2000 / 5120 + 1) / 2
    let threat = (2000.0f32 / 5120.0 + 1.0) / 2.0;
    let want = -(500.0 / 1500.0) * threat * threat;
    assert!(out[0] == 0.0 && close(out[1], want) && out[2] == 0.0 && out[3] == 0.0, "challenger free, support penalized: {out:?}");

    // The same shape in the opponent's half costs less
    let far: Vec<CarData> = cars.iter().map(|c| if c.team == Team::Blue { CarData { pos: c.pos + Vec3A::Y * 4000.0, ..*c } } else { *c }).collect();
    let far_ball = ball + Vec3A::Y * 4000.0;
    let out_far = spacing(spacing_parts(0.0, 0.0, 1.0), &spacing_state(GameMode::Soccar, far, far_ball));
    assert!(out_far[1] < 0.0 && out_far[1] > out[1], "offense {} vs defense {}", out_far[1], out[1]);
}

#[test]
fn team_spacing_is_team_symmetric_and_scales_with_the_field() {
    // Mirroring the field and swapping teams gives each car its mirror's reward
    let cars = vec![
        spacing_car(Team::Blue, 300.0, -1700.0, Vec3A::new(200.0, 1200.0, 0.0)),
        spacing_car(Team::Blue, -500.0, -1200.0, Vec3A::new(-100.0, 900.0, 0.0)),
        spacing_car(Team::Orange, 1000.0, 1500.0, Vec3A::new(0.0, -1400.0, 0.0)),
        spacing_car(Team::Orange, 1600.0, 900.0, Vec3A::new(-300.0, -800.0, 0.0)),
    ];
    let ball = Vec3A::new(400.0, -2100.0, 93.0);
    let mirrored: Vec<CarData> = cars
        .iter()
        .map(|c| CarData { team: if c.team == Team::Blue { Team::Orange } else { Team::Blue }, pos: mirror(c.pos), vel: mirror(c.vel), ..*c })
        .collect();
    let all = rlf_env::reward::TeamSpacingReward::default();
    let a = spacing(all.clone(), &spacing_state(GameMode::Soccar, cars.clone(), ball));
    let b = spacing(all.clone(), &spacing_state(GameMode::Soccar, mirrored, mirror(ball)));
    assert!(a.iter().any(|&v| v < 0.0), "the test state should exercise the reward: {a:?}");
    for (x, y) in a.iter().zip(&b) {
        assert!(close(*x, *y), "{a:?} vs {b:?}");
    }

    // 1200 apart is (slightly) clumped on a Soccar field, not on the smaller Hoops one
    let pair = |mode| {
        let cars = vec![spacing_car(Team::Blue, 0.0, -1000.0, Vec3A::ZERO), spacing_car(Team::Blue, 1200.0, -1000.0, Vec3A::ZERO), spacing_car(Team::Orange, 0.0, 2000.0, Vec3A::ZERO)];
        spacing(spacing_parts(1.0, 0.0, 0.0), &spacing_state(mode, cars, BALL))[0]
    };
    assert!(close(pair(GameMode::Soccar), -(1.0f32 - 1200.0 / 1500.0).powi(2)));
    assert_eq!(pair(GameMode::Hoops), 0.0);
}
