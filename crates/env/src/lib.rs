//! Environment layer over RocketSim: observations, actions, rewards, episode control, and a
//! parallel pool of arenas. Every mode (Soccar, Hoops, Heatseeker, Snowday, Dropshot) and team
//! size up to 3v3 is supported.

pub mod action;
pub mod mode;
pub mod obs;
pub mod pool;
pub mod reward;
pub mod reward_config;
pub mod setter;
pub mod state;
pub mod terminal;

pub use action::{ActionParser, DiscreteActions};
pub use mode::{MODES, ModeInfo, dropshot_tile_pos, init_meshes, mirror, mode_index, parse_mode};
pub use obs::{DefaultObs, ObsBuilder};
pub use pool::{EnvComponents, EnvConfig, EnvPool, EpisodeInfo, StartupStats, StepBuffers};
pub use reward::{CombinedReward, RewardFn, RewardStats, TeamShaping};
pub use setter::{KickoffSetter, RandomSetter, StateSetter, WeightedSetter};
pub use state::{BallData, CarData, GameState};
pub use terminal::{Done, GoalScored, NoTouchTimeout, TerminalCondition, Timeout};

pub use rocketsim::{GameMode, Team};
