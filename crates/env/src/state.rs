//! Snapshot of an arena after a step, shared by observations, rewards and terminal conditions.

use rocketsim::{Arena, ArenaEvent, CarControls, GameMode, Team, TileDamageState, Vec3A, consts};

#[derive(Clone, Copy, Debug)]
pub struct CarData {
    pub team: Team,
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang_vel: Vec3A,
    pub forward: Vec3A,
    pub right: Vec3A,
    pub up: Vec3A,
    /// 0..100
    pub boost: f32,
    pub on_ground: bool,
    /// Can still jump or flip
    pub has_flip_or_jump: bool,
    pub is_demoed: bool,
    pub is_supersonic: bool,
    pub controls: CarControls,

    // Events during the last step (all of its ticks)
    pub touched_ball: bool,
    pub demos_inflicted: u8,
    pub got_demoed: bool,
    pub bumps_inflicted: u8,
    pub boost_pickups: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct BallData {
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang_vel: Vec3A,
    /// Heatseeker: +1/-1 toward the goal the ball is homing to, 0 if none
    pub hs_target_dir: f32,
    /// Dropshot: charge level (0..=3) and +1/-1 side whose tiles it damages, 0 if none
    pub ds_charge: u8,
    pub ds_target_dir: f32,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub mode: GameMode,
    pub tick: u64,
    pub cars: Vec<CarData>,
    pub ball: BallData,
    pub pads_active: Vec<bool>,
    pub pad_cooldowns: Vec<f32>,
    /// Dropshot only: per team (Blue, Orange) 70 tiles, 0 = full, 0.5 = damaged, 1 = broken
    pub tiles: Vec<[f32; consts::dropshot::NUM_TILES_PER_TEAM]>,
    /// Set on the step a goal was scored, to the scoring team
    pub goal_scored_by: Option<Team>,
    /// Car that touched the ball last this episode
    pub last_touch: Option<usize>,
}

fn car_data(arena: &Arena, idx: usize) -> CarData {
    let (info, s) = arena.get_car_info_and_state(idx);
    CarData {
        team: info.team,
        pos: s.phys.pos,
        vel: s.phys.vel,
        ang_vel: s.phys.ang_vel,
        forward: s.phys.get_forward_dir(),
        right: s.phys.get_right_dir(),
        up: s.phys.get_up_dir(),
        boost: s.boost,
        on_ground: s.is_on_ground(),
        has_flip_or_jump: s.has_flip_or_jump(),
        is_demoed: s.is_demoed,
        is_supersonic: s.is_supersonic,
        controls: s.controls,
        touched_ball: false,
        demos_inflicted: 0,
        got_demoed: false,
        bumps_inflicted: 0,
        boost_pickups: 0,
    }
}

fn tile_value(t: TileDamageState) -> f32 {
    match t {
        TileDamageState::Full => 0.0,
        TileDamageState::Damaged => 0.5,
        TileDamageState::Broken => 1.0,
    }
}

impl GameState {
    pub fn new(arena: &Arena) -> Self {
        let n = arena.num_boost_pads();
        let mut s = Self {
            mode: arena.game_mode(),
            tick: 0,
            cars: Vec::with_capacity(arena.num_cars()),
            ball: BallData { pos: Vec3A::ZERO, vel: Vec3A::ZERO, ang_vel: Vec3A::ZERO, hs_target_dir: 0.0, ds_charge: 0, ds_target_dir: 0.0 },
            pads_active: vec![true; n],
            pad_cooldowns: vec![0.0; n],
            tiles: Vec::new(),
            goal_scored_by: None,
            last_touch: None,
        };
        s.refresh(arena);
        s
    }

    /// Re-reads every physical quantity from the arena. Events are left alone.
    pub fn refresh(&mut self, arena: &Arena) {
        self.tick = arena.tick_count();
        let n = arena.num_cars();
        if self.cars.len() != n {
            self.cars = (0..n).map(|i| car_data(arena, i)).collect();
        } else {
            for (i, c) in self.cars.iter_mut().enumerate() {
                let events = (c.touched_ball, c.demos_inflicted, c.got_demoed, c.bumps_inflicted, c.boost_pickups);
                *c = car_data(arena, i);
                (c.touched_ball, c.demos_inflicted, c.got_demoed, c.bumps_inflicted, c.boost_pickups) = events;
            }
        }
        let b = arena.get_ball_state();
        self.ball = BallData {
            pos: b.phys.pos,
            vel: b.phys.vel,
            ang_vel: b.phys.ang_vel,
            hs_target_dir: b.hs_info.y_target_dir as f32,
            ds_charge: b.ds_info.charge_level,
            ds_target_dir: b.ds_info.y_target_dir as f32,
        };
        for i in 0..self.pads_active.len() {
            let p = arena.get_boost_pad_state(i);
            self.pads_active[i] = p.is_active();
            self.pad_cooldowns[i] = p.cooldown.max(0.0);
        }
        if self.mode == GameMode::Dropshot {
            let t = arena.get_tile_states();
            self.tiles.resize(2, [0.0; consts::dropshot::NUM_TILES_PER_TEAM]);
            for team in 0..2 {
                for (dst, &src) in self.tiles[team].iter_mut().zip(&t.states[team]) {
                    *dst = tile_value(src);
                }
            }
        }
    }

    pub fn clear_events(&mut self) {
        self.goal_scored_by = None;
        for c in &mut self.cars {
            c.touched_ball = false;
            c.demos_inflicted = 0;
            c.got_demoed = false;
            c.bumps_inflicted = 0;
            c.boost_pickups = 0;
        }
    }

    pub fn record(&mut self, event: &ArenaEvent) {
        match *event {
            ArenaEvent::CarHitBall(e) => {
                self.cars[e.car_idx].touched_ball = true;
                self.last_touch = Some(e.car_idx);
            }
            ArenaEvent::CarHitCar(e) => {
                let bumper = &mut self.cars[e.bumper_car_idx];
                if e.is_demo {
                    bumper.demos_inflicted = bumper.demos_inflicted.saturating_add(1);
                    self.cars[e.victim_car_idx].got_demoed = true;
                } else {
                    bumper.bumps_inflicted = bumper.bumps_inflicted.saturating_add(1);
                }
            }
            ArenaEvent::CarPickupBoost(e) => {
                let c = &mut self.cars[e.car_idx];
                c.boost_pickups = c.boost_pickups.saturating_add(1);
            }
            ArenaEvent::BallHitWorld(_) | ArenaEvent::CarHitWorld(_) | ArenaEvent::CarLanded(_) => {}
        }
    }

    pub fn num_cars(&self) -> usize {
        self.cars.len()
    }
}
