//! RLBot game packets → the `GameState` the policy was trained on (RocketSim's conventions).
//!
//! Most quantities map directly (same units and axes). The rest:
//! - orientation: RLBot's pitch/yaw/roll → forward / right / up, with right = up × forward like
//!   RocketSim's rotation matrix columns;
//! - "can still jump or flip": derived from the air state, jump/dodge flags and the dodge timer,
//!   matching RocketSim's `has_flip_or_jump`;
//! - boost pads and Dropshot tiles: RLBot's lists are matched to RocketSim's order by position;
//! - Heatseeker / Dropshot target side: not in the packet, so it follows the last ball touch since
//!   the last kickoff, like RocketSim sets it on every touch (Dropshot: until tiles get damaged);
//! - Dropshot charge: RLBot's 0/1/2 is RocketSim's 1/2/3, which is 1 in every other mode.

use rlbot::flat::{AirState, ControllerState, FieldInfo, GameMode as RlMode, GamePacket, MatchPhase, PlayerInfo, Rotator, TileDamageLevel, Vector3};
use rlf_env::{BallData, CarData, GameState, ModeInfo, dropshot_tile_pos};
use rocketsim::{CarControls, GameMode, Team, Vec3A, consts};

const TILES: usize = consts::dropshot::NUM_TILES_PER_TEAM;
/// Largest horizontal distance (uu) at which an RLBot pad / tile counts as RocketSim's
const PAD_MATCH_DIST: f32 = 150.0;
const TILE_MATCH_DIST: f32 = consts::dropshot::TILE_WIDTH_X * 0.4;

/// The RocketSim mode to play an RLBot match as, and a warning if it isn't one the policy knows
pub fn game_mode(mode: RlMode) -> (GameMode, Option<String>) {
    match mode {
        RlMode::Soccar => (GameMode::Soccar, None),
        RlMode::Hoops => (GameMode::Hoops, None),
        RlMode::Dropshot => (GameMode::Dropshot, None),
        RlMode::Snowday => (GameMode::Snowday, None),
        RlMode::Heatseeker => (GameMode::Heatseeker, None),
        other => (GameMode::Soccar, Some(format!("game mode {other:?} isn't one the policy was trained on, playing it as soccar"))),
    }
}

#[inline]
pub fn vec3(v: Vector3) -> Vec3A {
    Vec3A::new(v.x, v.y, v.z)
}

/// (forward, right, up) of an Unreal rotator, in RocketSim's convention (right = up × forward)
pub fn orientation(r: Rotator) -> (Vec3A, Vec3A, Vec3A) {
    let (sp, cp) = r.pitch.sin_cos();
    let (sy, cy) = r.yaw.sin_cos();
    let (sr, cr) = r.roll.sin_cos();
    let forward = Vec3A::new(cp * cy, cp * sy, sp);
    let right = Vec3A::new(cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr);
    let up = Vec3A::new(-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr);
    (forward, right, up)
}

pub fn controls(c: CarControls) -> ControllerState {
    ControllerState {
        throttle: c.throttle,
        steer: c.steer,
        pitch: c.pitch,
        yaw: c.yaw,
        roll: c.roll,
        jump: c.jump,
        boost: c.boost,
        handbrake: c.handbrake,
        use_item: false,
    }
}

fn car_controls(c: &ControllerState) -> CarControls {
    CarControls { throttle: c.throttle, steer: c.steer, pitch: c.pitch, yaw: c.yaw, roll: c.roll, jump: c.jump, boost: c.boost, handbrake: c.handbrake }
}

/// RocketSim's `has_flip_or_jump`: on the ground, or airborne without a dodge or double jump yet
/// and within the double-jump window after a jump (no window after falling off a surface, or
/// after touching a wall/ceiling with the wheels: a flip reset)
pub fn has_flip_or_jump(p: &PlayerInfo) -> bool {
    p.air_state == AirState::OnGround || (!p.has_dodged && !p.has_double_jumped && (!p.has_jumped || p.dodge_timeout > 0.0))
}

fn team(t: u32) -> Team {
    if t == 0 { Team::Blue } else { Team::Orange }
}

/// Index of the point in `targets` closest to `p` horizontally, if within `max_dist`
fn nearest(targets: &[Vec3A], p: Vec3A, max_dist: f32) -> Option<usize> {
    let (best, d) = targets
        .iter()
        .enumerate()
        .map(|(i, q)| (i, (q.truncate() - p.truncate()).length()))
        .fold((0, f32::INFINITY), |b, c| if c.1 < b.1 { c } else { b });
    (d <= max_dist).then_some(best)
}

/// Where each of RLBot's boost pads and tiles is in RocketSim's order
pub struct FieldMap {
    pub info: ModeInfo,
    /// RLBot pad i → RocketSim pad
    pad_of: Vec<Option<usize>>,
    /// RLBot tile i → (team, RocketSim tile)
    tile_of: Vec<Option<(usize, usize)>>,
    /// Things that didn't match (the policy then sees those pads as active / tiles as intact)
    pub warnings: Vec<String>,
}

impl FieldMap {
    pub fn new(mode: GameMode, field: &FieldInfo) -> Self {
        let info = ModeInfo::for_mode(mode);
        let mut warnings = Vec::new();
        let pad_of: Vec<Option<usize>> = field.boost_pads.iter().map(|p| nearest(&info.pad_pos, vec3(p.location), PAD_MATCH_DIST)).collect();
        let matched_pads = count_distinct(pad_of.iter().flatten().copied(), info.num_pads());
        if matched_pads != info.num_pads() {
            warnings.push(format!("matched {matched_pads} of {} boost pads ({} in the game)", info.num_pads(), field.boost_pads.len()));
        }

        let mut tile_of = Vec::new();
        if mode == GameMode::Dropshot {
            let all: Vec<Vec3A> = [Team::Blue, Team::Orange].iter().flat_map(|&t| (0..TILES).map(move |i| dropshot_tile_pos(t, i))).collect();
            tile_of = field.tiles.iter().map(|t| nearest(&all, vec3(t.location), TILE_MATCH_DIST).map(|k| (k / TILES, k % TILES))).collect();
            let matched = count_distinct(tile_of.iter().flatten().map(|&(t, i)| t * TILES + i), 2 * TILES);
            if matched != 2 * TILES {
                warnings.push(format!("matched {matched} of {} dropshot tiles ({} in the game)", 2 * TILES, field.tiles.len()));
            }
        }
        Self { info, pad_of, tile_of, warnings }
    }
}

fn count_distinct(items: impl Iterator<Item = usize>, n: usize) -> usize {
    let mut seen = vec![false; n];
    items.filter(|&i| !std::mem::replace(&mut seen[i], true)).count()
}

/// Turns packets into `GameState`s, tracking what the packet doesn't say (target sides)
pub struct Converter {
    pub map: FieldMap,
    state: GameState,
    /// Game time of the last kickoff countdown (or goal): touches before it don't count
    reset_time: f32,
    /// Game time tiles were last damaged (Dropshot: the target side resets then)
    tile_damage_time: f32,
    prev_tiles: Vec<f32>,
}

impl Converter {
    pub fn new(mode: GameMode, field: &FieldInfo) -> Self {
        let map = FieldMap::new(mode, field);
        let n = map.info.num_pads();
        let state = GameState {
            mode,
            tick: 0,
            cars: Vec::new(),
            ball: BallData { pos: Vec3A::ZERO, vel: Vec3A::ZERO, ang_vel: Vec3A::ZERO, hs_target_dir: 0.0, ds_charge: 1, ds_target_dir: 0.0 },
            pads_active: vec![true; n],
            pad_cooldowns: vec![0.0; n],
            tiles: if mode == GameMode::Dropshot { vec![[0.0; TILES]; 2] } else { Vec::new() },
            goal_scored_by: None,
            last_touch: None,
        };
        Self { map, state, reset_time: f32::NEG_INFINITY, tile_damage_time: f32::NEG_INFINITY, prev_tiles: Vec::new() }
    }

    /// The state for this packet, and the field it is on. `own` is the car this agent drives and
    /// `own_controls` the controls it is holding (the observation includes them, as in training).
    pub fn update(&mut self, packet: &GamePacket, own: usize, own_controls: CarControls) -> (&GameState, &ModeInfo) {
        let now = packet.match_info.seconds_elapsed;
        if matches!(packet.match_info.match_phase, MatchPhase::Inactive | MatchPhase::Countdown | MatchPhase::GoalScored | MatchPhase::Replay) {
            self.reset_time = now;
        }
        let s = &mut self.state;
        s.tick = packet.match_info.frame_num as u64;

        s.cars.clear();
        for (j, p) in packet.players.iter().enumerate() {
            let (forward, right, up) = orientation(p.physics.rotation);
            s.cars.push(CarData {
                team: team(p.team),
                pos: vec3(p.physics.location),
                vel: vec3(p.physics.velocity),
                ang_vel: vec3(p.physics.angular_velocity),
                forward,
                right,
                up,
                boost: p.boost,
                on_ground: p.air_state == AirState::OnGround,
                has_flip_or_jump: has_flip_or_jump(p),
                // -1 while not demolished
                is_demoed: p.demolished_timeout >= 0.0,
                is_supersonic: p.is_supersonic,
                controls: if j == own { own_controls } else { car_controls(&p.last_input) },
                touched_ball: false,
                demos_inflicted: 0,
                got_demoed: false,
                bumps_inflicted: 0,
                boost_pickups: 0,
            });
        }

        for (i, p) in packet.boost_pads.iter().enumerate() {
            if let Some(Some(k)) = self.map.pad_of.get(i) {
                s.pads_active[*k] = p.is_active;
            }
        }

        if s.mode == GameMode::Dropshot {
            for (i, t) in packet.tiles.iter().enumerate() {
                if let Some(Some((team, k))) = self.map.tile_of.get(i) {
                    s.tiles[*team][*k] = match t {
                        TileDamageLevel::Start => 0.0,
                        TileDamageLevel::Damaged => 0.5,
                        TileDamageLevel::Broken => 1.0,
                    };
                }
            }
            let flat: Vec<f32> = s.tiles.iter().flatten().copied().collect();
            if self.prev_tiles.len() == flat.len() && flat.iter().zip(&self.prev_tiles).any(|(a, b)| a > b) {
                self.tile_damage_time = now;
            }
            self.prev_tiles = flat;
        }

        // Team of the latest touch since the last reset: the side RocketSim's ball targets
        let last_touch = packet
            .players
            .iter()
            .filter_map(|p| p.latest_touch.as_ref().map(|t| (t.game_seconds, p.team)))
            .fold(None, |best: Option<(f32, u32)>, t| if best.is_none_or(|b| t.0 > b.0) { Some(t) } else { best });
        let target_since = |since: f32| last_touch.filter(|&(at, _)| at > since).map_or(0.0, |(_, t)| if t == 0 { 1.0 } else { -1.0 });

        if let Some(b) = packet.balls.first() {
            s.ball.pos = vec3(b.physics.location);
            s.ball.vel = vec3(b.physics.velocity);
            s.ball.ang_vel = vec3(b.physics.angular_velocity);
        }
        s.ball.hs_target_dir = if s.mode == GameMode::Heatseeker { target_since(self.reset_time) } else { 0.0 };
        (s.ball.ds_charge, s.ball.ds_target_dir) = if s.mode == GameMode::Dropshot {
            let charge = packet.balls.first().map_or(0, |b| b.charge_level.clamp(0, 2));
            ((charge + 1) as u8, target_since(self.reset_time.max(self.tile_damage_time)))
        } else {
            (1, 0.0)
        };
        (&self.state, &self.map.info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlbot::flat::{BallInfo, BoostPad, BoostPadState, CollisionShape, MatchInfo, Physics, SphereShape, Tile};
    use rlf_common::Rng;
    use rlf_env::*;
    use std::sync::Arc;

    const MESHES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../collision_meshes");

    fn v(p: Vec3A) -> Vector3 {
        Vector3 { x: p.x, y: p.y, z: p.z }
    }

    /// Unreal rotator of a RocketSim orientation (the inverse of `orientation`)
    fn rotator(c: &CarData) -> Rotator {
        Rotator { pitch: c.forward.z.clamp(-1.0, 1.0).asin(), yaw: c.forward.y.atan2(c.forward.x), roll: (-c.right.z).atan2(c.up.z) }
    }

    #[test]
    fn orientation_axes() {
        let (f, r, u) = orientation(Rotator::default());
        assert_eq!((f, r, u), (Vec3A::X, Vec3A::Y, Vec3A::Z));
        // Yaw turns +X toward +Y, pitch raises the nose, positive roll lowers the right side
        let (f, ..) = orientation(Rotator { yaw: std::f32::consts::FRAC_PI_2, ..Default::default() });
        assert!((f - Vec3A::Y).length() < 1e-6);
        let (f, ..) = orientation(Rotator { pitch: 0.3, ..Default::default() });
        assert!(f.z > 0.0);
        let (_, r, _) = orientation(Rotator { roll: 0.3, ..Default::default() });
        assert!(r.z < 0.0);
        let mut rng = Rng::new(1);
        for _ in 0..1000 {
            let rot = Rotator { pitch: rng.range_f32(-1.5, 1.5), yaw: rng.range_f32(-3.1, 3.1), roll: rng.range_f32(-3.1, 3.1) };
            let (f, r, u) = orientation(rot);
            assert!((r - u.cross(f)).length() < 1e-5, "right must be up x forward like RocketSim's");
            assert!((f.length() - 1.0).abs() < 1e-5 && f.dot(u).abs() < 1e-5);
        }
    }

    #[test]
    fn tile_positions_are_symmetric_and_distinct() {
        for i in 0..TILES {
            let (b, o) = (dropshot_tile_pos(Team::Blue, i), dropshot_tile_pos(Team::Orange, i));
            assert!((b + o).length() < 1e-3, "orange tiles are blue's rotated 180 degrees");
            assert!(b.y < 0.0);
            for j in 0..i {
                assert!((b - dropshot_tile_pos(Team::Blue, j)).length() > consts::dropshot::TILE_WIDTH_X * 0.9);
            }
        }
    }

    /// The real check: play random games in RocketSim, write each state out as an RLBot packet
    /// (with the pads and players in a different order), convert it back, and compare the
    /// observations the policy would get, for every car, in every mode with meshes.
    #[test]
    fn packets_convert_to_the_training_observation() {
        let mut modes = vec![GameMode::Soccar, GameMode::Heatseeker, GameMode::Snowday];
        for m in [GameMode::Hoops, GameMode::Dropshot] {
            if init_meshes(MESHES, &[m]).is_ok() {
                modes.push(m);
            }
        }
        init_meshes(MESHES, &modes).unwrap();
        let obs = DefaultObs;
        let d = obs.obs_dim();
        let mut rng = Rng::new(7);
        for &mode in &modes {
            let comps = EnvComponents {
                obs: Arc::new(DefaultObs),
                actions: Arc::new(DiscreteActions::new()),
                reward: Box::new(CombinedReward::new(Vec::new())),
                terminals: vec![Box::new(Timeout::new(300))],
                setter: Box::new(RandomSetter::default()),
            };
            let mut pool = EnvPool::new(&[EnvConfig::new(mode, 2, 2)], comps, MESHES, 3).unwrap();
            let mut buf = pool.new_buffers();
            pool.reset(&mut buf.obs);
            let info = ModeInfo::for_mode(mode);

            // The game lists pads in some other order, at slightly different heights
            let mut order: Vec<usize> = (0..info.num_pads()).collect();
            order.reverse();
            let field = FieldInfo {
                boost_pads: order.iter().map(|&k| BoostPad { location: v(info.pad_pos[k] + Vec3A::new(0.0, 0.0, -2.0)), is_full_boost: info.pad_is_big[k] }).collect(),
                tiles: if mode == GameMode::Dropshot {
                    [Team::Orange, Team::Blue].iter().flat_map(|&t| (0..TILES).rev().map(move |i| Tile { location: v(dropshot_tile_pos(t, i)), team: t as u32 })).collect()
                } else {
                    Vec::new()
                },
                ..Default::default()
            };
            let mut conv = Converter::new(mode, &field);
            assert!(conv.map.warnings.is_empty(), "{mode:?}: {:?}", conv.map.warnings);

            let mut compared = 0;
            for _ in 0..150 {
                let actions: Vec<u32> = (0..4).map(|_| rng.below(pool.num_actions() as u64) as u32).collect();
                pool.step(&actions, &mut buf);
                let st = pool.state(0);
                let packet = GamePacket {
                    players: st
                        .cars
                        .iter()
                        .map(|c| PlayerInfo {
                            physics: Physics { location: v(c.pos), rotation: rotator(c), velocity: v(c.vel), angular_velocity: v(c.ang_vel) },
                            air_state: if c.on_ground { AirState::OnGround } else { AirState::InAir },
                            // A flip still available in the air: like after falling off a surface
                            has_jumped: !c.has_flip_or_jump,
                            has_dodged: !c.has_flip_or_jump,
                            dodge_timeout: -1.0,
                            demolished_timeout: if c.is_demoed { 2.0 } else { -1.0 },
                            is_supersonic: c.is_supersonic,
                            team: c.team as u32,
                            boost: c.boost,
                            last_input: controls(c.controls),
                            ..Default::default()
                        })
                        .collect(),
                    boost_pads: order.iter().map(|&k| BoostPadState { is_active: st.pads_active[k], timer: 0.0 }).collect(),
                    balls: vec![BallInfo {
                        physics: Physics { location: v(st.ball.pos), rotation: Rotator::default(), velocity: v(st.ball.vel), angular_velocity: v(st.ball.ang_vel) },
                        shape: CollisionShape::SphereShape(Box::new(SphereShape { diameter: 182.5 })),
                        charge_level: if mode == GameMode::Dropshot { st.ball.ds_charge as i32 - 1 } else { -1 },
                        target_speed: 0.0,
                    }],
                    tiles: if mode == GameMode::Dropshot {
                        [1usize, 0]
                            .iter()
                            .flat_map(|&t| {
                                (0..TILES).rev().map(move |i| match st.tiles[t][i] {
                                    x if x == 0.0 => TileDamageLevel::Start,
                                    x if x == 0.5 => TileDamageLevel::Damaged,
                                    _ => TileDamageLevel::Broken,
                                })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                    match_info: Box::new(MatchInfo { match_phase: MatchPhase::Active, ..Default::default() }),
                    ..Default::default()
                };
                for car in 0..st.num_cars() {
                    let mut want = vec![0.0f32; d];
                    obs.build(st, &info, car, &mut want);
                    let (got_state, got_info) = conv.update(&packet, car, st.cars[car].controls);
                    let mut got = vec![0.0f32; d];
                    obs.build(got_state, got_info, car, &mut got);
                    // The target sides come from touch tracking (not in this packet): compare the rest
                    for k in [5 + 9, 5 + 9 + 2] {
                        want[k] = 0.0;
                        got[k] = 0.0;
                    }
                    for (k, (a, b)) in want.iter().zip(&got).enumerate() {
                        assert!((a - b).abs() <= 2e-5 * (1.0 + a.abs()), "{mode:?} car {car} obs[{k}]: {a} vs {b}");
                    }
                    compared += 1;
                }
            }
            assert!(compared > 0);
        }
    }
}
