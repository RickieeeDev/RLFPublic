//! The `[rewards]` section of a training config: which reward components, their weights and team
//! shaping. Shared by the train app (to train with it) and the play app (to show the rewards).

use crate::reward::*;
use serde::Deserialize;

/// One reward's setting: a plain weight (`touch = 10.0`, team shaping from `team_spirit` /
/// `opp_scale` in [rewards]), or its own shaping as `[weight, team_spirit, opp_scale]`
/// (`touch = [10.0, 0.3, 0.5]`)
#[derive(Clone, Copy, Debug)]
pub struct RewardSpec {
    pub weight: f32,
    pub shaping: Option<TeamShaping>,
}

impl RewardSpec {
    pub const fn weight(weight: f32) -> Self {
        Self { weight, shaping: None }
    }
}

impl<'de> Deserialize<'de> for RewardSpec {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Weight(f32),
            Shaped(Vec<f32>),
        }
        let msg = "a weight (touch = 10.0) or [weight, team_spirit, opp_scale] (touch = [10.0, 0.3, 0.5])";
        match Raw::deserialize(d).map_err(|_| serde::de::Error::custom(format!("expected {msg}")))? {
            Raw::Weight(weight) => Ok(Self::weight(weight)),
            Raw::Shaped(v) if v.len() == 3 => Ok(Self { weight: v[0], shaping: Some(TeamShaping::new(v[1], v[2])) }),
            Raw::Shaped(v) => Err(serde::de::Error::custom(format!("got {} numbers, expected {msg}", v.len()))),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RewardConfig {
    /// Default team shaping, for rewards given as a plain weight
    pub team_spirit: f32,
    pub opp_scale: f32,
    pub goal: RewardSpec,
    pub touch: RewardSpec,
    pub touch_height_bonus: f32,
    pub vel_to_ball: RewardSpec,
    pub ball_to_goal: RewardSpec,
    pub face_ball: RewardSpec,
    pub speed: RewardSpec,
    pub save_boost: RewardSpec,
    pub boost_pickup: RewardSpec,
    pub kickoff: RewardSpec,
    pub kickoff_penalty: f32,
    pub air_dribble: RewardSpec,
    pub air_dribble_roll_bonus: f32,
    pub air_dribble_height_bonus: f32,
    pub air_dribble_finish_bonus: f32,
    pub air_dribble_glue_penalty: f32,
    pub team_spacing: RewardSpec,
    pub team_spacing_clump: f32,
    pub team_spacing_double_commit: f32,
    pub team_spacing_coverage: f32,
    pub demo: RewardSpec,
    pub air: RewardSpec,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            team_spirit: 0.0,
            opp_scale: 1.0,
            goal: RewardSpec::weight(10.0),
            touch: RewardSpec::weight(0.5),
            touch_height_bonus: 0.0,
            vel_to_ball: RewardSpec::weight(0.05),
            ball_to_goal: RewardSpec::weight(0.1),
            face_ball: RewardSpec::weight(0.01),
            speed: RewardSpec::weight(0.0),
            save_boost: RewardSpec::weight(0.0),
            boost_pickup: RewardSpec::weight(0.0),
            kickoff: RewardSpec::weight(0.0),
            kickoff_penalty: 1.0,
            air_dribble: RewardSpec::weight(0.0),
            air_dribble_roll_bonus: 0.5,
            air_dribble_height_bonus: 0.0,
            air_dribble_finish_bonus: 2.0,
            air_dribble_glue_penalty: 1.0,
            team_spacing: RewardSpec::weight(0.0),
            team_spacing_clump: 0.5,
            team_spacing_double_commit: 1.0,
            team_spacing_coverage: 1.0,
            demo: RewardSpec::weight(0.0),
            air: RewardSpec::weight(0.0),
        }
    }
}

impl RewardConfig {
    /// The combined reward: the components with a nonzero weight, in a fixed order
    pub fn build(&self) -> CombinedReward {
        let mut parts: Vec<(RewardSpec, Box<dyn RewardFn>)> = Vec::new();
        let mut add = |spec: RewardSpec, f: Box<dyn RewardFn>| {
            if spec.weight != 0.0 {
                parts.push((spec, f));
            }
        };
        add(self.goal, Box::new(GoalReward::default()));
        add(self.touch, Box::new(TouchBallReward { height_bonus: self.touch_height_bonus }));
        add(self.vel_to_ball, Box::new(VelocityToBallReward));
        add(self.ball_to_goal, Box::new(BallToGoalReward));
        add(self.face_ball, Box::new(FaceBallReward));
        add(self.speed, Box::new(SpeedReward));
        add(self.save_boost, Box::new(SaveBoostReward));
        add(self.boost_pickup, Box::new(BoostPickupReward::default()));
        add(self.kickoff, Box::new(KickoffReward::new(self.kickoff_penalty)));
        let air_dribble = AirDribbleReward::new(self.air_dribble_roll_bonus, self.air_dribble_height_bonus, self.air_dribble_finish_bonus, self.air_dribble_glue_penalty);
        add(self.air_dribble, Box::new(air_dribble));
        let team_spacing = TeamSpacingReward { clump_scale: self.team_spacing_clump, double_commit_scale: self.team_spacing_double_commit, coverage_scale: self.team_spacing_coverage };
        add(self.team_spacing, Box::new(team_spacing));
        add(self.demo, Box::new(DemoReward::default()));
        add(self.air, Box::new(AirReward));
        let combined = CombinedReward::new(Vec::new()).with_team_shaping(self.team_spirit, self.opp_scale);
        parts.into_iter().fold(combined, |c, (spec, f)| c.with_part(f, spec.weight, spec.shaping))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewards_accept_a_weight_or_weight_with_shaping() {
        let r: RewardConfig = toml::from_str("opp_scale = 1.0\ngoal = 250\ntouch = [10.0, 0.3, 0.5]").unwrap();
        assert_eq!((r.goal.weight, r.goal.shaping), (250.0, None));
        assert_eq!((r.touch.weight, r.touch.shaping), (10.0, Some(TeamShaping::new(0.3, 0.5))));
        let err = toml::from_str::<RewardConfig>("touch = [10.0, 0.3]").err().expect("two numbers must be rejected").to_string();
        assert!(err.contains("[weight, team_spirit, opp_scale]"), "{err}");
    }
}
