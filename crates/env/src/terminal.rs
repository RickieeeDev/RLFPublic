//! Episode end conditions.

use crate::GameState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Done {
    /// The episode really ended (e.g. a goal): no future value
    Terminated,
    /// Cut short (e.g. a time limit): the value of the final state should be bootstrapped
    Truncated,
}

pub trait TerminalCondition: TerminalClone + Send {
    fn reset(&mut self, _state: &GameState) {}
    /// Called once per step
    fn check(&mut self, state: &GameState) -> Option<Done>;
}

pub trait TerminalClone {
    fn clone_box(&self) -> Box<dyn TerminalCondition>;
}

impl<T: TerminalCondition + Clone + 'static> TerminalClone for T {
    fn clone_box(&self) -> Box<dyn TerminalCondition> {
        Box::new(self.clone())
    }
}

#[derive(Clone, Debug, Default)]
pub struct GoalScored;

impl TerminalCondition for GoalScored {
    fn check(&mut self, state: &GameState) -> Option<Done> {
        state.goal_scored_by.map(|_| Done::Terminated)
    }
}

/// Truncates after `steps` decisions
#[derive(Clone, Debug)]
pub struct Timeout {
    pub steps: u32,
    elapsed: u32,
}

impl Timeout {
    pub fn new(steps: u32) -> Self {
        Self { steps, elapsed: 0 }
    }
}

impl TerminalCondition for Timeout {
    fn reset(&mut self, _: &GameState) {
        self.elapsed = 0;
    }
    fn check(&mut self, _: &GameState) -> Option<Done> {
        self.elapsed += 1;
        (self.elapsed >= self.steps).then_some(Done::Truncated)
    }
}

/// Truncates when nobody has touched the ball for `steps` decisions
#[derive(Clone, Debug)]
pub struct NoTouchTimeout {
    pub steps: u32,
    since_touch: u32,
}

impl NoTouchTimeout {
    pub fn new(steps: u32) -> Self {
        Self { steps, since_touch: 0 }
    }
}

impl TerminalCondition for NoTouchTimeout {
    fn reset(&mut self, _: &GameState) {
        self.since_touch = 0;
    }
    fn check(&mut self, state: &GameState) -> Option<Done> {
        if state.cars.iter().any(|c| c.touched_ball) {
            self.since_touch = 0;
        } else {
            self.since_touch += 1;
        }
        (self.since_touch >= self.steps).then_some(Done::Truncated)
    }
}
