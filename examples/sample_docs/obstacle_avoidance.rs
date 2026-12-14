/// Sector-based reactive obstacle avoidance using 2D LiDAR polar bins.
#[derive(Debug, Clone, Copy)]
pub struct AvoidanceCommand {
    pub forward_scale: f32,
    pub yaw_rate_rad_s: f32,
}

/// Evaluate 360-degree scan ranges and steer away from obstacles closer than `safety_radius_m`.
pub fn avoid_obstacles(sectors_m: &[f32], safety_radius_m: f32) -> AvoidanceCommand {
    if sectors_m.is_empty() {
        return AvoidanceCommand {
            forward_scale: 0.0,
            yaw_rate_rad_s: 0.0,
        };
    }

    let front_min = sectors_m
        .iter()
        .take(sectors_m.len() / 4)
        .copied()
        .fold(f32::INFINITY, f32::min);

    if front_min >= safety_radius_m {
        return AvoidanceCommand {
            forward_scale: 1.0,
            yaw_rate_rad_s: 0.0,
        };
    }

    let left_clear = sectors_m[..sectors_m.len() / 2].iter().sum::<f32>();
    let right_clear = sectors_m[sectors_m.len() / 2..].iter().sum::<f32>();
    let yaw = if left_clear >= right_clear { 0.65 } else { -0.65 };

    AvoidanceCommand {
        forward_scale: (front_min / safety_radius_m).clamp(0.0, 0.5),
        yaw_rate_rad_s: yaw,
    }
}
