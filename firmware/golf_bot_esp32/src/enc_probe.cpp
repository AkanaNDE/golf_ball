// Encoder wiring probe - no ROS. LIFT THE ROBOT before sending 'f'.
// Polls the 8 encoder pins (raw GPIO, no PCNT) and prints every 500 ms:
//   level (0/1) and the number of edges seen on each pin.
// Steady 0 on both phases with no edges: encoder not powered / no common GND / wrong pin.
// Commands: f = all motors forward 30% for 2 s, s = stop,
//           c = coast test: 30% for 1.5 s, then counters reset at the stop: edges seen while the
//               wheels coast are real encoder signals (no PWM switching noise then).
//
// Upload:  pio run -e enc_probe -t upload && pio device monitor

#include <Arduino.h>

#include "config.h"
#include "drive_hw.h"

#ifndef FILTER
#define FILTER 250
#endif

static const char *NAMES[4] = {"M1", "M2", "M3", "M4"};
uint32_t edges[8] = {0};
uint32_t lows[8] = {0}, samples = 0;
int last[8];
uint32_t stop_at = 0, last_print = 0, print_ms = 500;
bool coast = false;

int pinOf(int k) {
  return k % 2 == 0 ? WHEEL_CONFIG[k / 2].enc_a : WHEEL_CONFIG[k / 2].enc_b;
}

void setup() {
  Serial.begin(115200);
  driveHwSetup();
  for (int i = 0; i < 4; i++) encoders[i].setFilter(FILTER);   // PCNT glitch filter (APB cycles)
  for (int k = 0; k < 8; k++) last[k] = digitalRead(pinOf(k));   // pins set up by PCNT
  Serial.println("\n===== encoder probe: f = motors forward 30% 2 s, s = stop =====");
}

void loop() {
  for (int k = 0; k < 8; k++) {
    int v = digitalRead(pinOf(k));
    if (v != last[k]) { edges[k]++; last[k] = v; }
    if (!v) lows[k]++;
  }
  samples++;
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'f') {
      for (int i = 0; i < 4; i++) motorWrite(i, 0.3f);
      stop_at = millis() + 2000;
      Serial.println(">>> motors forward 30%");
    } else if (c == 'c') {
      for (int i = 0; i < 4; i++) motorWrite(i, 0.3f);
      stop_at = millis() + 1500;
      coast = true;
      Serial.println(">>> coast test: motors forward 30% 1.5 s");
    } else if (c == 's') {
      stop_at = millis();
    }
  }
  if (stop_at && millis() >= stop_at) {
    stopAllMotors();
    stop_at = 0;
    Serial.println(">>> stop");
    if (coast) {   // from now on only the coasting wheels: reset, print fast
      coast = false;
      for (int k = 0; k < 8; k++) { edges[k] = 0; lows[k] = 0; }
      samples = 0;
      for (int i = 0; i < 4; i++) encoders[i].clearCount();
      print_ms = 100;
      last_print = millis();
      Serial.println(">>> coasting (counters reset)");
    }
  }
  if (millis() - last_print >= print_ms) {
    last_print = millis();
    for (int i = 0; i < 4; i++) {
      Serial.printf("%s A%d=%d/%lu B%d=%d/%lu | ", NAMES[i], pinOf(2 * i), last[2 * i],
                    (unsigned long)edges[2 * i], pinOf(2 * i + 1), last[2 * i + 1],
                    (unsigned long)edges[2 * i + 1]);
    }
    Serial.printf("PCNT %lld %lld %lld %lld", (long long)encoderCount(0), (long long)encoderCount(1),
                  (long long)encoderCount(2), (long long)encoderCount(3));
    Serial.printf(" | low%%");
    for (int k = 0; k < 8; k++) Serial.printf(" %lu", (unsigned long)(100ULL * lows[k] / (samples ? samples : 1)));
    for (int k = 0; k < 8; k++) lows[k] = 0;
    samples = 0;
    Serial.println();
  }
}
