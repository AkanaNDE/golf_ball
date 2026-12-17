// Bench test for motors and encoders - no ROS needed.
// LIFT THE ROBOT so the wheels are off the ground before running any test.
//
// Upload:  pio run -e motor_test -t upload && pio device monitor
// Commands (type in the serial monitor, then Enter):
//   1..4   run M1..M4 forward for 2 s at the current duty
//   f      run all 4 motors forward for 2 s (every wheel should push the robot forward)
//   + / -  duty +10% / -10%  (default 30%)
//   m      max speed test: all forward at 100% for 3 s, prints rad/s -> MAX_WHEEL_SPEED
//   c      clear encoder counts (then turn a wheel exactly 1 rev by hand -> TICKS_PER_REV)
//   s      stop
// Encoder counts and wheel speed are printed every 250 ms.

#include <Arduino.h>

#include "config.h"
#include "drive_hw.h"
#include "imu.h"

YawImu imu;
bool imu_ok = false;

float duty = 0.3f;
int active_mask = 0;          // bit i = motor i running
float active_duty = 0.0f;
uint32_t run_until_ms = 0;
int64_t last_counts[4] = {0, 0, 0, 0};
uint32_t last_print_ms = 0;

void startDuties(const float duties[4], uint32_t duration_ms, const char *label) {
  stopAllMotors();
  active_mask = 0;
  for (int i = 0; i < 4; i++) {
    if (duties[i] != 0.0f) active_mask |= 1 << i;
    motorWrite(i, duties[i]);
  }
  run_until_ms = millis() + duration_ms;
  Serial.printf("\n>>> %s: M1 %+d%% M2 %+d%% M3 %+d%% M4 %+d%% for %lu ms\n", label,
                (int)(duties[0] * 100), (int)(duties[1] * 100), (int)(duties[2] * 100),
                (int)(duties[3] * 100), duration_ms);
}

void startRun(int mask, float d, uint32_t duration_ms) {
  float duties[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; i++) if (mask & (1 << i)) duties[i] = d;
  startDuties(duties, duration_ms, d >= 0 ? "FORWARD" : "BACKWARD");
}

void stopRun() {
  stopAllMotors();
  if (active_mask) Serial.println(">>> stop");
  active_mask = 0;
}

void printHelp() {
  Serial.println();
  Serial.println("=== Golf bot motor/encoder test (LIFT THE WHEELS!) ===");
  Serial.println("1..4 = run M1..M4 forward 2 s | f = all forward | m = max speed test");
  Serial.println("q/w/e/r = run M1..M4 BACKWARD 2 s | b = all backward | t = turn LEFT in place");
  Serial.println("+/- = duty +/-10%  | c = clear counts | s = stop | h = help");
  Serial.printf("Current duty: %d%%   TICKS_PER_REV (config): %.0f\n",
                (int)(duty * 100), (float)ENCODER_TICKS_PER_REV);
  Serial.println("Mapping: FL=M" + String(WHEEL_FL + 1) + " FR=M" + String(WHEEL_FR + 1) +
                 " RL=M" + String(WHEEL_RL + 1) + " RR=M" + String(WHEEL_RR + 1));
}

void setup() {
  Serial.begin(115200);
  driveHwSetup();
  for (int i = 0; i < 15 && !imu_ok; i++) {   // BNO055 needs ~650 ms after power-up
    imu_ok = imu.begin();   // keep the robot still: gyro bias is measured now
    if (!imu_ok) delay(100);
  }
  stopAllMotors();
  delay(300);
  printHelp();
  if (imu_ok) Serial.printf("IMU: %s at 0x%02X (turn the robot LEFT: yaw must go UP)\n",
                            imu.name(), imu.address());
  else Serial.println("IMU: NOT FOUND - check SDA=GPIO23, SCL=GPIO22, 3.3V, GND");
}

// Duty -> wheel speed curve: every motor forward at each duty for 2 s, speed measured over
// the last second from the encoders (absolute value: encoder signs do not matter here).
void sweep() {
  static const float duties[] = {0.05f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.40f, 0.50f, 0.60f, 0.70f};
  Serial.println("\n>>> SWEEP (all motors forward, rad/s per motor; capped at 70%)");
  for (float d : duties) {
    for (int i = 0; i < 4; i++) motorWrite(i, d);
    delay(1000);
    int64_t c0[4];
    for (int i = 0; i < 4; i++) c0[i] = encoderCount(i);
    uint32_t t0 = millis();
    delay(1000);
    float dt = (millis() - t0) / 1000.0f;
    Serial.printf("SWEEP duty %3d%%", (int)(d * 100 + 0.5f));
    for (int i = 0; i < 4; i++) {
      float rad_s = fabsf((float)(encoderCount(i) - c0[i]) / ENCODER_TICKS_PER_REV * TWO_PI / dt);
      Serial.printf("  %s %6.2f", MOTOR_NAMES[i], rad_s);
    }
    Serial.println();
  }
  stopAllMotors();
  Serial.println(">>> SWEEP done");
}

void loop() {
  // Commands
  while (Serial.available()) {
    char c = Serial.read();
    switch (c) {
      case '1': case '2': case '3': case '4':
        startRun(1 << (c - '1'), duty, 2000);
        break;
      case 'f': startRun(0xF, duty, 2000); break;
      // direction test: the same motor BACKWARD (every wheel must reverse)
      case 'q': startRun(1 << 0, -duty, 2000); break;
      case 'w': startRun(1 << 1, -duty, 2000); break;
      case 'e': startRun(1 << 2, -duty, 2000); break;
      case 'r': startRun(1 << 3, -duty, 2000); break;
      case 'b': startRun(0xF, -duty, 2000); break;
      case 't': {  // turn LEFT in place: left wheels backward, right wheels forward
        float d[4] = {0, 0, 0, 0};
        d[WHEEL_FL] = -duty; d[WHEEL_RL] = -duty; d[WHEEL_FR] = duty; d[WHEEL_RR] = duty;
        startDuties(d, 2000, "TURN LEFT");
        break;
      }
      case 'm': startRun(0xF, 1.0f, 3000); break;
      case 'p': sweep(); break;
      case '+': duty = min(duty + 0.1f, 1.0f); Serial.printf("duty %d%%\n", (int)(duty * 100)); break;
      case '-': duty = max(duty - 0.1f, 0.1f); Serial.printf("duty %d%%\n", (int)(duty * 100)); break;
      case 'c':
        for (int i = 0; i < 4; i++) { encoders[i].clearCount(); last_counts[i] = 0; }
        Serial.println("counts cleared");
        break;
      case 's': stopRun(); break;
      case 'h': case '?': printHelp(); break;
      default: break;
    }
  }

  if (active_mask && (int32_t)(millis() - run_until_ms) >= 0) stopRun();

  static uint32_t last_imu_ms = 0;
  if (imu_ok && millis() - last_imu_ms >= 10) {
    last_imu_ms = millis();
    imu.update(active_mask == 0);
  }

  // Status print
  uint32_t now = millis();
  if (now - last_print_ms >= 250) {
    float dt = (now - last_print_ms) / 1000.0f;
    last_print_ms = now;
    for (int i = 0; i < 4; i++) {
      int64_t count = encoderCount(i);
      float rad_s = ((float)(count - last_counts[i]) / ENCODER_TICKS_PER_REV) * TWO_PI / dt;
      last_counts[i] = count;
      Serial.printf("%s cnt=%7lld %6.2f rad/s | ", MOTOR_NAMES[i], (long long)count, rad_s);
    }
    if (imu_ok) Serial.printf("IMU yaw %7.1f deg", imu.yaw() * RAD_TO_DEG);
    Serial.println();
  }
}
