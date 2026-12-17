// Golf ball collector robot: hardware configuration.
// Pin map follows "GOLF COLLECTING ROBOT" schematic V1.0, page 2 (Drive System).
#pragma once

// ---------------------------------------------------------------------------
// Robot geometry (must match golf_bot_bringup/config/golf_bot.yaml)
// ---------------------------------------------------------------------------
#define WHEEL_RADIUS        0.100f  // m  (100 mm)
#define TRACK_WIDTH         0.610f  // m  (610 mm with the new wheels 2026-12-16, wheel center to wheel center)

// ---------------------------------------------------------------------------
// Motors: 2x Cytron MDD10A (sign-magnitude: PWM = speed, DIR = direction)
//   D1: M1 (PWM1/DIR1), M2 (PWM2/DIR2)
//   D2: M3 (PWM1/DIR1), M4 (PWM2/DIR2)
// Encoders: 36GP-555 magnetic encoder on every motor (phase A / phase B)
//
//                 PWM  DIR  ENC_A  ENC_B  invert_motor  invert_encoder
#define M1_CONFIG  16,  15,  13,    34,    false,        false   // PhaseB_1 moved off strapping pin GPIO12
#define M2_CONFIG  18,  17,  14,    27,    true,         true 
#define M3_CONFIG  21,  19,  26,    25,    false,        true 
#define M4_CONFIG  4,   5,   33,    32,    true,         false    // moved from GPIO23/22 (no signal at D2 ch2)
//
// invert_motor:   flip if the wheel spins backward when commanded forward
// invert_encoder: flip if the count goes down while the wheel spins forward
// Check both with the motor_test program (see README) before driving.
// ---------------------------------------------------------------------------

// Which motor sits at which corner (0 = M1, 1 = M2, 2 = M3, 3 = M4)
// The collector is towed from the end that used to be the front, so the robot drives the
// other way now: every corner moved 180 deg (old FL is now RR ...) and every motor is inverted.
#define WHEEL_FL  3   // front left  = M4
#define WHEEL_FR  2   // front right = M3
#define WHEEL_RL  1   // rear left   = M2
#define WHEEL_RR  0   // rear right  = M1

#define PWM_FREQ_HZ         20000   // MDD10A supports up to 20 kHz
#define PWM_RESOLUTION_BITS 10

// ---------------------------------------------------------------------------
// Encoder resolution (counted in full quadrature = 4 edges per pulse)
// TICKS_PER_REV = ENCODER_PPR * 4 * GEAR_RATIO, counts per *wheel* revolution.
// Easiest: run motor_test, turn one wheel exactly 1 revolution by hand,
// and put the count it shows into ENCODER_TICKS_PER_REV directly.
// ---------------------------------------------------------------------------
#define USE_ENCODERS          1     // encoders wired: wheel speed is measured
// Speed PID on the encoders. Keep 0 until motor_test shows every count going UP while the
// wheel turns forward (fix invert_encoder first): with a wrong sign the PID speeds the motor
// up instead of correcting it. 0 = open loop feedforward, encoders only measured/published.
#define ENCODER_PID           0
#define ENCODER_PPR           7       // pulses per motor revolution (per phase)
#define GEAR_RATIO            128.7f  // measured 2026-12-17: 3 m driven = 3604 ticks per wheel rev
#define ENCODER_TICKS_PER_REV (ENCODER_PPR * 4 * GEAR_RATIO)

// Open-loop feedforward: wheel speed (rad/s) at 100% PWM, measured with motor_test.
// 2026-12-17 duty sweep (wheels lifted): speed is linear in duty, wheels start at ~1.5%.
// 11 keeps a 0.3 m/s command at the same duty as before (MIN 0.20 / MAX 20) while the
// inner/outer wheel ratio in turns is now kept (MIN 0.20 squeezed 58:100 into ~86:100).
// Still not measured in real rad/s: ENCODER_TICKS_PER_REV is a guess.
// Real units since the encoder calibration: wheels lifted, 4.85 rad/s per 1.0 duty above ~1.5%.
// With MIN_DUTY 0.06 the slope matches at 4.6. At MAX_DUTY 0.70 the top wheel speed is
// ~3.1 rad/s = 0.31 m/s (less on grass with the trailer).
#define MAX_WHEEL_SPEED     4.6f    // rad/s
// Limit wheel acceleration so the skid-steer base does not jerk or tip.
#define MAX_WHEEL_ACCEL     40.0f   // rad/s^2
// Smallest PWM that actually moves the wheels (motor + gearbox friction, and skid-steer
// scrubbing when turning in place). Any non-zero command gets at least this much:
//   duty_out = MIN_DUTY + |duty| * (1 - MIN_DUTY)
// Raise it if the robot hums but does not move at low speed; lower it if it jerks.
#define MIN_DUTY            0.06f   // was 0.20; raise if slow commands only hum on the ground
// Highest PWM ever sent to a motor. Long runs at 100% overheated the motors (towing the
// collector). Wheel goals are scaled down together first (turn kept), then clamped.
#define MAX_DUTY            0.70f
// wheel speed that maps to MAX_DUTY: 20 * (0.7 - 0.2) / 0.8 = 12.5 rad/s = 1.25 m/s
#define MAX_GOAL_SPEED      (MAX_WHEEL_SPEED * (MAX_DUTY - MIN_DUTY) / (1.0f - MIN_DUTY))

// Speed PID (per wheel), output is PWM fraction added on top of feedforward
#define PID_KP              0.03f
#define PID_KI              0.15f
#define PID_I_LIMIT         0.3f

// ---------------------------------------------------------------------------
// Safety / timing
// ---------------------------------------------------------------------------
#define CMD_VEL_TIMEOUT_MS   500    // stop wheels if no /cmd_vel for this long
#define CONTROL_PERIOD_MS    20     // 50 Hz control loop
#define PUBLISH_EVERY_N      2      // publish /wheel_vel at 25 Hz
#define STATUS_LED_PIN       2      // on-board LED: blink = waiting for agent, on = connected

// ---------------------------------------------------------------------------
// IMU (I2C, model auto-detected: BNO055, MPU6050/6500/9250, ICM-20948)
// ---------------------------------------------------------------------------
#define USE_IMU              1
#define IMU_SDA_PIN          23
#define IMU_SCL_PIN          22
#define IMU_YAW_SIGN         1.0f   // -1 if yaw goes DOWN when the robot turns left (IMU upside down)

#define SERIAL_BAUD          115200 // must match micro_ros_agent -b
