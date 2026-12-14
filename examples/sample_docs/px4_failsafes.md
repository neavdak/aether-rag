# PX4 Failsafe Matrix

## Failsafe Codes & Actions

| Code | Trigger Condition | Default Action | Recovery Requirement |
| --- | --- | --- | --- |
| `FS_RC_LOSS` | RC link lost > 0.5 s | Hold position, then RTL after 5 s | Re-acquire RC link and toggle mode switch |
| `FS_BATT_WARN` | Cell voltage < 3.65 V | Audible buzzer + telemetry alert | Land within 90 s |
| `FS_BATT_CRIT` | Cell voltage < 3.45 V | Immediate Auto-Land | Power cycle after landing |
| `FS_EKF_HGT` | EKF2 height innovation > 1.5 m | Switch to barometer fallback | Hover stationary 3 s |
| `FS_OFFBOARD` | Companion heartbeat lost > 0.5 s | Exit Offboard to Position Hold | Resume `/mavros/setpoint_raw/local` stream |
