# Indoor Navigation & SLAM Configuration

## Overview
For GPS-denied indoor navigation, the onboard companion computer runs 2D LiDAR SLAM fusing RPLiDAR A1M8 laser scans with IMU pre-integration from `/mavros/imu/data`.

## SLAM Parameters (`config/slam_indoor.yaml`)
- `resolution`: `0.05` meters per occupancy grid cell
- `map_update_interval`: `0.5` seconds
- `max_laser_range`: `11.5` meters
- `minimum_travel_distance`: `0.2` meters
- `minimum_travel_heading`: `0.15` radians
- `loop_search_maximum_distance`: `3.5` meters
- `use_scan_matching`: `true`

## Coordinate Frames (TF Tree)
Ensure `map -> odom -> base_link -> laser_frame` is published with zero static yaw offset (`laser_yaw_offset: 0.0`) and `base_link` aligned X-forward, Y-left, Z-up (REP-103).
