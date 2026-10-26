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
