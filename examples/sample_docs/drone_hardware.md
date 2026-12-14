# Drone Hardware Architecture

## Flight Controller & Power Distribution
The airframe uses a CubeOrange+ flight controller powered via a dual-redundant 5.3V BEC on the power management board. Nominal 6S LiPo battery voltage is 22.2V (full 25.2V, critical cutoff 20.4V).

## Range & Perception Sensors

### RPLiDAR A1M8
The primary 360-degree 2D laser scanner is the Slamtec RPLiDAR A1M8.
- Interface: UART2 (`/dev/ttyAMA1`)
- Baud rate: `115200` (8N1, no hardware flow control)
- Scan frequency: 5.5 Hz default (adjustable to 10 Hz via PWM pin on M3)
- Range: 0.15 m to 12.0 m indoor

### Downward Optical Flow & ToF
A PMW3901 optical flow sensor paired with a VL53L1X time-of-flight rangefinder connects over I2C1 at 400 kHz for GPS-denied altitude hold.
