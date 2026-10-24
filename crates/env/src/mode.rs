//! Per-game-mode geometry: field bounds, goal targets, boost pads and their mirror pairs.

use rocketsim::{Arena, GameMode, Team, Vec3A, consts};
use std::io;
use std::path::Path;

/// Modes a policy can play, in one-hot order
pub const MODES: [GameMode; 5] = [GameMode::Soccar, GameMode::Hoops, GameMode::Heatseeker, GameMode::Snowday, GameMode::Dropshot];

pub fn mode_index(mode: GameMode) -> usize {
    MODES.iter().position(|&m| m == mode).unwrap_or(0)
}

pub fn parse_mode(s: &str) -> Option<GameMode> {
    Some(match s.to_ascii_lowercase().as_str() {
        "soccar" => GameMode::Soccar,
        "hoops" => GameMode::Hoops,
        "heatseeker" => GameMode::Heatseeker,
        "snowday" => GameMode::Snowday,
        "dropshot" => GameMode::Dropshot,
        "void" | "thevoid" => GameMode::TheVoid,
        _ => return None,
    })
}

/// Collision-mesh subfolder a mode needs (None for TheVoid)
pub fn mesh_folder(mode: GameMode) -> Option<&'static str> {
    match mode {
        GameMode::TheVoid => None,
        GameMode::Hoops => Some("hoops"),
        GameMode::Dropshot => Some("dropshot"),
        _ => Some("soccar"),
    }
}

/// Loads collision meshes once per process, after checking every requested mode has its folder
/// (RocketSim would otherwise panic later, when the arena is created).
pub fn init_meshes(dir: impl AsRef<Path>, modes: &[GameMode]) -> io::Result<()> {
    let dir = dir.as_ref();
    let mut needed = false;
    for &mode in modes {
        if let Some(sub) = mesh_folder(mode) {
            needed = true;
            if !dir.join(sub).is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("{mode:?} needs collision meshes in '{}' (dump them with RLArenaCollisionDumper)", dir.join(sub).display()),
                ));
            }
        }
    }
    if needed && !rocketsim::is_initialized() {
        rocketsim::init(dir, true)?;
    }
    Ok(())
}

/// Rotation by 180° about Z: maps the field onto itself with the teams swapped
#[inline(always)]
pub fn mirror(v: Vec3A) -> Vec3A {
    Vec3A::new(-v.x, -v.y, v.z)
}

#[derive(Clone, Debug)]
pub struct ModeInfo {
    pub mode: GameMode,
    /// Half extents of the field (x, y) and the ceiling height
    pub extent: Vec3A,
    pub floor_z: f32,
    /// Fraction of the extents that random spawns stay within (keeps them off curved/angled walls)
    pub spawn_scale: f32,
    pub pad_pos: Vec<Vec3A>,
    pub pad_is_big: Vec<bool>,
    /// pad_mirror[i] is the pad at mirror(pad_pos[i])
    pub pad_mirror: Vec<usize>,
    /// Target point of the goal on the +Y side; the -Y goal is its mirror
    goal_pos_y: Vec3A,
}

impl ModeInfo {
    pub fn new(arena: &Arena) -> Self {
        let mode = arena.game_mode();
        let aabb = consts::arena::get_aabb(mode);
        let extent = Vec3A::new(aabb.max.x, aabb.max.y, aabb.max.z);
        let configs = arena.get_all_boost_pad_configs();
        let pad_pos: Vec<Vec3A> = configs.iter().map(|c| c.pos).collect();
        let pad_is_big = configs.iter().map(|c| c.is_big).collect();
        let pad_mirror = pad_pos
            .iter()
            .map(|&p| {
                let target = mirror(p);
                let (j, d) = pad_pos
                    .iter()
                    .enumerate()
                    .map(|(j, &q)| (j, (q - target).length()))
                    .fold((0, f32::INFINITY), |best, cur| if cur.1 < best.1 { cur } else { best });
                assert!(d < 1.0, "boost pad layout of {mode:?} is not symmetric");
                j
            })
            .collect();

        let goal_pos_y = match mode {
            // Scoring cylinder center from RocketSim's hoops check: |y| * 0.9 - 2770 = 0
            GameMode::Hoops => Vec3A::new(0.0, 2770.0 / 0.9, consts::goal::HOOPS_GOAL_SCORE_THRESHOLD_Z),
            // The "goal" is the opponent's half of the floor
            GameMode::Dropshot => Vec3A::new(0.0, extent.y * 0.5, aabb.min.z),
            _ => Vec3A::new(0.0, consts::goal::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y, consts::goal::SOCCAR_GOAL_HEIGHT * 0.5),
        };
        let spawn_scale = match mode {
            GameMode::Hoops => 0.6,
            GameMode::Dropshot => 0.5,
            _ => 0.75,
        };
        Self { mode, extent, floor_z: aabb.min.z, spawn_scale, pad_pos, pad_is_big, pad_mirror, goal_pos_y }
    }

    pub fn num_pads(&self) -> usize {
        self.pad_pos.len()
    }

    /// Target point of the goal `team` defends
    pub fn own_goal(&self, team: Team) -> Vec3A {
        // Blue defends -Y
        if team == Team::Blue { mirror(self.goal_pos_y) } else { self.goal_pos_y }
    }

    /// Target point of the goal `team` attacks
    pub fn opp_goal(&self, team: Team) -> Vec3A {
        self.own_goal(opponent(team))
    }
}

pub fn opponent(team: Team) -> Team {
    match team {
        Team::Blue => Team::Orange,
        Team::Orange => Team::Blue,
    }
}
