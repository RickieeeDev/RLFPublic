//! Action parsing: policy output index → car controls.

use crate::GameState;
use rocketsim::CarControls;

pub trait ActionParser: Send + Sync {
    fn num_actions(&self) -> usize;
    fn parse(&self, action: u32, state: &GameState, car: usize) -> CarControls;
}

/// Fixed table of discrete control combinations.
///
/// Ground actions: throttle × steer × handbrake, with boost only at full throttle.
/// Air actions: pitch × yaw × roll × jump × boost, where a jump only takes pitch and roll (they set
/// the flip direction, yaw would be ignored by a flip), and yaw-only inputs are left to the ground
/// set (its steer doubles as yaw).
#[derive(Clone, Debug)]
pub struct DiscreteActions {
    table: Vec<CarControls>,
}

impl Default for DiscreteActions {
    fn default() -> Self {
        Self::new()
    }
}

impl DiscreteActions {
    pub fn new() -> Self {
        const V: [f32; 3] = [-1.0, 0.0, 1.0];
        let mut table = Vec::new();
        for throttle in V {
            for steer in V {
                for boost in [false, true] {
                    for handbrake in [false, true] {
                        if boost && throttle != 1.0 {
                            continue;
                        }
                        table.push(CarControls { throttle, steer, yaw: steer, boost, handbrake, ..CarControls::default() });
                    }
                }
            }
        }
        for pitch in V {
            for yaw in V {
                for roll in V {
                    for jump in [false, true] {
                        for boost in [false, true] {
                            if jump && yaw != 0.0 {
                                continue;
                            }
                            // Yaw alone (or nothing) without a jump is already a ground action (steer = yaw)
                            if pitch == 0.0 && roll == 0.0 && !jump {
                                continue;
                            }
                            // Throttle follows boost so ground contact keeps moving forward
                            let throttle = if boost { 1.0 } else { 0.0 };
                            table.push(CarControls { throttle, steer: yaw, pitch, yaw, roll, jump, boost, handbrake: false });
                        }
                    }
                }
            }
        }
        let mut unique: Vec<CarControls> = Vec::with_capacity(table.len());
        for c in table {
            if !unique.iter().any(|u| same_controls(u, &c)) {
                unique.push(c);
            }
        }
        Self { table: unique }
    }

    pub fn table(&self) -> &[CarControls] {
        &self.table
    }
}

fn same_controls(a: &CarControls, b: &CarControls) -> bool {
    a.throttle == b.throttle
        && a.steer == b.steer
        && a.pitch == b.pitch
        && a.yaw == b.yaw
        && a.roll == b.roll
        && a.jump == b.jump
        && a.boost == b.boost
        && a.handbrake == b.handbrake
}

impl ActionParser for DiscreteActions {
    fn num_actions(&self) -> usize {
        self.table.len()
    }

    fn parse(&self, action: u32, _state: &GameState, _car: usize) -> CarControls {
        self.table[action as usize]
    }
}
