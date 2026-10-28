//! Observation building.

use crate::mode::{MODES, ModeInfo, mirror, mode_index};
use crate::{CarData, GameState};
use rocketsim::{Team, Vec3A, consts};

pub trait ObsBuilder: Send + Sync {
    fn obs_dim(&self) -> usize;
    /// Writes the observation of `car` into `out` (length `obs_dim()`)
    fn build(&self, state: &GameState, info: &ModeInfo, car: usize, out: &mut [f32]);
}

const POS: f32 = 1.0 / 2300.0;
const VEL: f32 = 1.0 / 2300.0;
const ANG_VEL: f32 = 1.0 / std::f32::consts::PI;
const BOOST: f32 = 1.0 / 100.0;

pub const MAX_ALLIES: usize = 2;
pub const MAX_OPPONENTS: usize = 3;
/// Largest pad count of any mode (Soccar's 34)
pub const MAX_PADS: usize = 34;
const TILES: usize = consts::dropshot::NUM_TILES_PER_TEAM;
/// pos, vel, ang vel, forward, up (15) + boost, on ground, has flip/jump, demoed, supersonic
const CAR_FEATURES: usize = 20;
const SELF_FEATURES: usize = CAR_FEATURES + 6;
const OTHER_FEATURES: usize = 1 + CAR_FEATURES + 6;
const CONTROLS: usize = 8;
const GLOBAL: usize = MODES.len() + 9 + 3 + MAX_PADS + 2 * TILES + CONTROLS;

/// One layout for every mode and team size up to 3v3, from the car's team perspective.
///
/// Orange sees the field rotated 180° about Z, so both teams attack +Y. Pads and Dropshot tiles
/// are reordered to their mirrored partners, so each slot always means the same place on the
/// field relative to the car's own goal.
///
/// Layout: mode one-hot · ball (pos, vel, ang vel) · Heatseeker target, Dropshot charge and target ·
/// pad active flags (padded to 34) · Dropshot tiles (own side, then opponent's) · own last controls ·
/// self car (+ ball in the car's local frame) · ally slots · opponent slots, nearest first (present
/// flag, car, position and velocity relative to self). Missing slots are all zero.
#[derive(Clone, Debug, Default)]
pub struct DefaultObs;

struct Writer<'a> {
    out: &'a mut [f32],
    i: usize,
}

impl Writer<'_> {
    #[inline(always)]
    fn push(&mut self, v: f32) {
        self.out[self.i] = v;
        self.i += 1;
    }
    #[inline(always)]
    fn push3(&mut self, v: Vec3A, scale: f32) {
        self.push(v.x * scale);
        self.push(v.y * scale);
        self.push(v.z * scale);
    }
    fn zeros(&mut self, n: usize) {
        self.out[self.i..self.i + n].fill(0.0);
        self.i += n;
    }
    fn bool(&mut self, b: bool) {
        self.push(b as u8 as f32);
    }
}

#[inline(always)]
fn view(v: Vec3A, inv: bool) -> Vec3A {
    if inv { mirror(v) } else { v }
}

/// Vector in a car's local frame (forward, right, up), unaffected by mirroring
#[inline(always)]
fn local(v: Vec3A, c: &CarData) -> Vec3A {
    Vec3A::new(v.dot(c.forward), v.dot(c.right), v.dot(c.up))
}

fn write_car(w: &mut Writer, c: &CarData, inv: bool) {
    w.push3(view(c.pos, inv), POS);
    w.push3(view(c.vel, inv), VEL);
    w.push3(view(c.ang_vel, inv), ANG_VEL);
    w.push3(view(c.forward, inv), 1.0);
    w.push3(view(c.up, inv), 1.0);
    w.push(c.boost * BOOST);
    w.bool(c.on_ground);
    w.bool(c.has_flip_or_jump);
    w.bool(c.is_demoed);
    w.bool(c.is_supersonic);
}

impl ObsBuilder for DefaultObs {
    fn obs_dim(&self) -> usize {
        GLOBAL + SELF_FEATURES + (MAX_ALLIES + MAX_OPPONENTS) * OTHER_FEATURES
    }

    fn build(&self, state: &GameState, info: &ModeInfo, car: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.obs_dim());
        let me = &state.cars[car];
        let inv = me.team == Team::Orange;
        // Directions along Y (+1 / -1) flip sign in the mirrored view
        let ydir = if inv { -1.0 } else { 1.0 };
        let mut w = Writer { out, i: 0 };

        let mi = mode_index(state.mode);
        for m in 0..MODES.len() {
            w.bool(m == mi);
        }
        let b = &state.ball;
        w.push3(view(b.pos, inv), POS);
        w.push3(view(b.vel, inv), VEL);
        w.push3(view(b.ang_vel, inv), ANG_VEL);
        w.push(b.hs_target_dir * ydir);
        w.push(b.ds_charge as f32 / 3.0);
        w.push(b.ds_target_dir * ydir);

        let n_pads = state.pads_active.len().min(MAX_PADS);
        for slot in 0..n_pads {
            let pad = if inv { info.pad_mirror[slot] } else { slot };
            w.bool(state.pads_active[pad]);
        }
        w.zeros(MAX_PADS - n_pads);

        if state.tiles.len() == 2 {
            // Tile i of one team mirrors tile i of the other
            let (own, opp) = if inv { (1, 0) } else { (0, 1) };
            for &t in state.tiles[own].iter().chain(&state.tiles[opp]) {
                w.push(t);
            }
        } else {
            w.zeros(2 * TILES);
        }

        let c = &me.controls;
        for v in [c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump as u8 as f32, c.boost as u8 as f32, c.handbrake as u8 as f32] {
            w.push(v);
        }

        write_car(&mut w, me, inv);
        w.push3(local(b.pos - me.pos, me), POS);
        w.push3(local(b.vel - me.vel, me), VEL);

        // Nearest first, so slot 0 is "the" ally / opponent whatever the team size (ties: lower index)
        for (team_filter, max) in [(true, MAX_ALLIES), (false, MAX_OPPONENTS)] {
            let mut used = 0u64;
            let mut written = 0;
            while written < max {
                let mut best: Option<(usize, f32)> = None;
                for (j, other) in state.cars.iter().enumerate() {
                    if j == car || (other.team == me.team) != team_filter || used >> j & 1 == 1 {
                        continue;
                    }
                    let d = other.pos.distance_squared(me.pos);
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((j, d));
                    }
                }
                let Some((j, _)) = best else { break };
                used |= 1 << j;
                let other = &state.cars[j];
                w.push(1.0);
                write_car(&mut w, other, inv);
                w.push3(local(other.pos - me.pos, me), POS);
                w.push3(local(other.vel - me.vel, me), VEL);
                written += 1;
            }
            w.zeros((max - written) * OTHER_FEATURES);
        }
        debug_assert_eq!(w.i, self.obs_dim());
    }
}
