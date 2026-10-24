//! State setters: how an episode starts.

use crate::mode::ModeInfo;
use rlf_common::Rng;
use rocketsim::{Arena, CarCore, Mat3A, PhysState, Vec3A, consts};

pub trait StateSetter: SetterClone + Send {
    fn reset(&mut self, arena: &mut Arena, info: &ModeInfo, rng: &mut Rng);
}

pub trait SetterClone {
    fn clone_box(&self) -> Box<dyn StateSetter>;
}

impl<T: StateSetter + Clone + 'static> SetterClone for T {
    fn clone_box(&self) -> Box<dyn StateSetter> {
        Box::new(self.clone())
    }
}

/// A random standard kickoff for the arena's mode
#[derive(Clone, Debug, Default)]
pub struct KickoffSetter;

impl StateSetter for KickoffSetter {
    fn reset(&mut self, arena: &mut Arena, _: &ModeInfo, rng: &mut Rng) {
        arena.reset_to_random_kickoff(Some(rng.next_u64()));
    }
}

/// Resting height of a car's center above the floor
const CAR_REST_Z: f32 = 17.0;

/// Random field: ball anywhere (moving), cars on the ground facing random ways with random speed
/// and boost. Starts from a kickoff so pads, tiles and mode state are fresh.
#[derive(Clone, Debug)]
pub struct RandomSetter {
    pub max_ball_speed: f32,
    pub max_car_speed: f32,
}

impl Default for RandomSetter {
    fn default() -> Self {
        Self { max_ball_speed: 1500.0, max_car_speed: 1800.0 }
    }
}

impl StateSetter for RandomSetter {
    fn reset(&mut self, arena: &mut Arena, info: &ModeInfo, rng: &mut Rng) {
        arena.reset_to_random_kickoff(Some(rng.next_u64()));
        let (ex, ey) = (info.extent.x * info.spawn_scale, info.extent.y * info.spawn_scale);
        let ball_r = consts::ball::get_radius(info.mode);

        let ball_pos = Vec3A::new(
            rng.range_f32(-ex, ex),
            rng.range_f32(-ey, ey),
            rng.range_f32(info.floor_z + ball_r, info.extent.z * 0.6),
        );
        let ball_vel = Vec3A::new(rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0), rng.range_f32(-0.5, 0.5)) * self.max_ball_speed;
        arena.edit_ball_state(|b| {
            b.phys.pos = ball_pos;
            b.phys.vel = ball_vel;
            b.phys.ang_vel = Vec3A::ZERO;
        });

        for i in 0..arena.num_cars() {
            let yaw = rng.range_f32(-std::f32::consts::PI, std::f32::consts::PI);
            let rot_mat = Mat3A::from_rotation_z(yaw);
            let pos = Vec3A::new(rng.range_f32(-ex, ex), rng.range_f32(-ey, ey), info.floor_z + CAR_REST_Z);
            let vel = rot_mat.x_axis * rng.range_f32(0.0, self.max_car_speed);
            let phys = PhysState { pos, rot_mat, vel, ang_vel: Vec3A::ZERO };
            arena.set_car_state(i, CarCore::grounded(phys, rng.range_f32(0.0, 100.0)));
            arena.refresh_car_contacts(i);
        }
        arena.clear_persistent_manifolds();
    }
}

/// Picks one of several setters at random by weight
#[derive(Clone)]
pub struct WeightedSetter {
    setters: Vec<(Box<dyn StateSetter>, f32)>,
}

impl Clone for Box<dyn StateSetter> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl WeightedSetter {
    pub fn new(setters: Vec<(Box<dyn StateSetter>, f32)>) -> Self {
        assert!(!setters.is_empty() && setters.iter().all(|s| s.1 >= 0.0) && setters.iter().any(|s| s.1 > 0.0));
        Self { setters }
    }
}

impl StateSetter for WeightedSetter {
    fn reset(&mut self, arena: &mut Arena, info: &ModeInfo, rng: &mut Rng) {
        let total: f32 = self.setters.iter().map(|s| s.1).sum();
        let mut x = rng.next_f32() * total;
        let last = self.setters.len() - 1;
        for (i, (s, w)) in self.setters.iter_mut().enumerate() {
            if x < *w || i == last {
                s.reset(arena, info, rng);
                return;
            }
            x -= *w;
        }
    }
}
