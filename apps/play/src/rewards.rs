//! The reward panel: per car, what each reward component contributed to the last step's reward and
//! its share of it, plus the step and episode totals. The rewards are computed exactly as in
//! training, from the `[rewards]` section of the training config, before reward scaling.

use rlf_env::reward::{CombinedReward, RewardFn};
use rlf_env::reward_config::RewardConfig;
use rlf_env::{GameState, ModeInfo};
use rocketsim::Team;
use rocketsim_vis::debug::{Color, DebugRenderer, GroupHandle, TextAlign};
use std::path::{Path, PathBuf};

/// The reward settings and tick skip of a training config
pub struct TrainSettings {
    pub rewards: RewardConfig,
    pub tick_skip: Option<u32>,
    pub source: PathBuf,
}

/// Reads the training config: `explicit` if given, else the copy the train app keeps in the
/// checkpoint folder (`train_config.toml`). None if there is neither.
pub fn load_settings(checkpoint: &Path, explicit: Option<&Path>) -> Result<Option<TrainSettings>, String> {
    let path = match explicit {
        Some(p) => p.to_path_buf(),
        None => {
            let p = checkpoint.join("train_config.toml");
            if !p.exists() {
                return Ok(None);
            }
            p
        }
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: toml::Table = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let rewards = match value.get("rewards") {
        Some(r) => r.clone().try_into().map_err(|e| format!("{} [rewards]: {e}", path.display()))?,
        None => RewardConfig::default(),
    };
    // The train app's default when the key is absent
    let tick_skip = Some(value.get("tick_skip").and_then(|v| v.as_integer()).map_or(8, |v| v as u32));
    Ok(Some(TrainSettings { rewards, tick_skip, source: path }))
}

pub struct RewardPanel {
    reward: CombinedReward,
    group: Option<GroupHandle>,
    /// Per component, per car: this episode's sum of the component's contributions
    episode: Vec<Vec<f32>>,
    episode_total: Vec<f32>,
    step_total: Vec<f32>,
    /// The next step starts an episode: reset the components' state instead of rewarding
    fresh: bool,
}

/// Panel layout, in viewport fractions
const X0: f32 = 0.995;
const TOP: f32 = 0.015;
const LINE: f32 = 0.026;
const NAME_W: f32 = 0.105;
const CAR_W: f32 = 0.115;
const TEXT: f32 = 15.0;

fn fmt(v: f32) -> String {
    if v.abs() >= 99.95 { format!("{v:+.0}") } else if v.abs() >= 9.995 { format!("{v:+.1}") } else { format!("{v:+.3}") }
}

fn value_color(v: f32) -> Color {
    if v > 0.0 {
        Color::rgb(0.45, 0.95, 0.5)
    } else if v < 0.0 {
        Color::rgb(1.0, 0.45, 0.4)
    } else {
        Color::rgb(0.6, 0.6, 0.6)
    }
}

impl RewardPanel {
    pub fn new(config: &RewardConfig, renderer: Option<DebugRenderer>) -> Self {
        Self {
            reward: config.build().with_breakdown(),
            group: renderer.map(|r| r.group("rlf/rewards")),
            episode: Vec::new(),
            episode_total: Vec::new(),
            step_total: Vec::new(),
            fresh: true,
        }
    }

    /// The next step begins a new episode (after a kickoff or reset)
    pub fn new_episode(&mut self) {
        self.fresh = true;
    }

    /// Rewards the step that just ended (`state` holds its events) and redraws the panel. At the
    /// start of an episode, only resets the components (training doesn't reward the reset either).
    pub fn step(&mut self, state: &GameState, info: &ModeInfo) {
        let n = state.num_cars();
        if self.fresh {
            self.fresh = false;
            self.reward.reset(state, info);
            let parts = self.reward.breakdown().len().max(1);
            self.episode = vec![vec![0.0; n]; parts];
            self.episode_total = vec![0.0; n];
            self.step_total = vec![0.0; n];
            self.draw(state);
            return;
        }
        self.step_total.resize(n, 0.0);
        self.reward.compute(state, info, &mut self.step_total);
        for (k, (_, v)) in self.reward.breakdown().iter().enumerate() {
            if let Some(ep) = self.episode.get_mut(k) {
                for (e, &x) in ep.iter_mut().zip(v.iter()) {
                    *e += x;
                }
            }
        }
        for (e, &x) in self.episode_total.iter_mut().zip(&self.step_total) {
            *e += x;
        }
        self.draw(state);
    }

    fn draw(&self, state: &GameState) {
        let Some(group) = &self.group else { return };
        let parts = self.reward.breakdown();
        let n = state.num_cars();
        let width = NAME_W + n as f32 * CAR_W;
        let left = X0 - width;
        let rows = parts.len() + 6;
        let _ = group.draw(|c| {
            c.rect([left - 0.008, TOP - 0.006], [X0 + 0.003, TOP + rows as f32 * LINE + 0.004]).fill(Color::rgba(0.0, 0.0, 0.0, 0.62));
            let label = |c: &mut rocketsim_vis::debug::Canvas, x: f32, row: f32, text: String, color: Color, align: TextAlign| {
                c.text_2d([x, TOP + row * LINE], text).size(TEXT).color(color).align(align);
            };
            let white = Color::rgb(0.95, 0.95, 0.95);
            let dim = Color::rgb(0.65, 0.65, 0.65);
            label(c, left, 0.0, "REWARDS  (this step, before scaling)".into(), white, TextAlign::Left);
            for car in 0..n {
                let x = left + NAME_W + (car as f32 + 1.0) * CAR_W;
                let team = if state.cars[car].team == Team::Blue { Color::rgb(0.35, 0.6, 1.0) } else { Color::rgb(1.0, 0.6, 0.2) };
                label(c, x, 1.0, format!("car {car}"), team, TextAlign::Right);
                label(c, x, 2.0, "value     share".into(), dim, TextAlign::Right);
            }
            for (k, (name, v)) in parts.iter().enumerate() {
                let row = 3.0 + k as f32;
                label(c, left, row, (*name).to_string(), white, TextAlign::Left);
                for car in 0..n {
                    let x = left + NAME_W + (car as f32 + 1.0) * CAR_W;
                    // Nothing computed yet at the start of an episode: shown as 0
                    let at = |w: &[f32]| w.get(car).copied().unwrap_or(0.0);
                    // Share of the step: |contribution| over the sum of all |contributions|
                    let abs_sum: f32 = parts.iter().map(|(_, w)| at(w).abs()).sum();
                    let value = at(v);
                    let share = if abs_sum > 0.0 { 100.0 * value.abs() / abs_sum } else { 0.0 };
                    label(c, x - 0.045, row, fmt(value), value_color(value), TextAlign::Right);
                    label(c, x, row, format!("{share:.0}%"), dim, TextAlign::Right);
                }
            }
            let base = 3.0 + parts.len() as f32;
            label(c, left, base + 0.5, "step total".into(), white, TextAlign::Left);
            label(c, left, base + 1.5, "episode total".into(), white, TextAlign::Left);
            for car in 0..n {
                let x = left + NAME_W + (car as f32 + 1.0) * CAR_W;
                let (s, e) = (self.step_total.get(car).copied().unwrap_or(0.0), self.episode_total.get(car).copied().unwrap_or(0.0));
                label(c, x - 0.045, base + 0.5, fmt(s), value_color(s), TextAlign::Right);
                label(c, x - 0.045, base + 1.5, fmt(e), value_color(e), TextAlign::Right);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlf_common::Rng;
    use rlf_env::{ActionParser, DiscreteActions, init_meshes};
    use rocketsim::{Arena, ArenaConfig, CarBodyConfig, GameMode};
    use rocketsim_vis::debug::{DebugItem, LabelPos};

    const MESHES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../collision_meshes");

    /// Without a viewer: the panel's drawing is accepted (labels non-empty, inside the screen,
    /// within limits), shows every component and car, and its episode totals add up the steps
    #[test]
    fn panel_draws_every_component_and_adds_up_the_episode() {
        init_meshes(MESHES, &[GameMode::Soccar]).unwrap();
        let dir = std::env::temp_dir().join(format!("rlf_play_rewards_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("train_config.toml"), "tick_skip = 6\n[rewards]\nopp_scale = 0.0\ngoal = 200.0\ntouch = [5.0, 0.0, 1.0]\nair = 0.5\nboost_pickup = 15.0\n").unwrap();
        let settings = load_settings(&dir, None).unwrap().expect("the checkpoint's config copy is found");
        assert_eq!(settings.tick_skip, Some(6));
        std::fs::remove_dir_all(&dir).ok();

        let renderer = DebugRenderer::new_detached();
        let mut panel = RewardPanel::new(&settings.rewards, Some(renderer.clone()));
        let mut arena = Arena::new_with_config(ArenaConfig::new(GameMode::Soccar).with_rng_seed(1));
        arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
        arena.reset_to_random_kickoff(Some(2));
        let info = ModeInfo::new(&arena);
        let mut state = GameState::new(&arena);
        let actions = DiscreteActions::new();
        let mut rng = Rng::new(3);
        let mut steps = vec![0.0f32; 2];
        for step in 0..120 {
            state.refresh(&arena);
            panel.step(&state, &info);
            if step > 0 {
                for (s, &t) in steps.iter_mut().zip(&panel.step_total) {
                    *s += t;
                }
            }
            state.clear_events();
            for car in 0..2 {
                arena.set_car_controls(car, actions.parse(rng.below(actions.num_actions() as u64) as u32, &state, car));
            }
            for _ in 0..6 {
                for e in arena.step_tick() {
                    state.record(e);
                }
            }
        }
        for car in 0..2 {
            assert!((steps[car] - panel.episode_total[car]).abs() <= 1e-4 * (1.0 + steps[car].abs()));
        }

        let scene = renderer.snapshot();
        let group = scene.groups.get("rlf/rewards").expect("the panel was drawn");
        let labels: Vec<(&str, [f32; 2])> = group
            .items
            .iter()
            .filter_map(|i| match i {
                DebugItem::Label(l) => match l.pos {
                    LabelPos::Screen(p) => Some((l.text.as_str(), p)),
                    LabelPos::World(_) => None,
                },
                _ => None,
            })
            .collect();
        for name in ["goal", "touch", "vel_to_ball", "ball_to_goal", "face_ball", "boost_pickup", "air", "step total", "episode total", "car 0", "car 1"] {
            assert!(labels.iter().any(|(t, _)| *t == name), "no label {name:?}");
        }
        assert!(labels.iter().all(|(_, p)| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1])), "a label is off-screen");
    }
}
