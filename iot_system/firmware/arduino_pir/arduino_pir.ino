// NODE C: Arduino (Uno / Nano, ATmega328P, 2 KB SRAM, no network) + HC-SR501 PIR on D2.
// The Arduino cannot reach the broker itself, so it talks to the gateway laptop over USB serial
// (115200 baud) and gateway/serial_bridge.py republishes its data on MQTT. This is the gateway's
// "protocol translation" role for non-IP devices.
//
// Serial lines (one per event):
//   M,<0|1>,<ms>                    motion state changed
//   H,<0|1>,<events>,<ms>           heartbeat every 10 s (state, motion events since last heartbeat)
//   BENCH,<feat_us>,<tree_us>,<free_sram>,<stream_bytes>   once at start-up: the on-device STUCK
//                                   self-check (same code as the ESP nodes) timed on this 16 MHz MCU
//
// device_tree.h and node_logic.h are copies of the ESP node files (train_models.py refreshes them).
#define HIST 8            // the Arduino keeps no replay history: 2 KB SRAM
#define OUTBOX_CAP 1
#include "node_logic.h"
#include "device_tree.h"

const uint8_t PIR_PIN = 2;
int state = 0;
unsigned int events = 0;
unsigned long lastBeat = 0;

int freeSram() {
  extern int __heap_start, *__brkval;
  int v;
  return (int)&v - (__brkval == 0 ? (int)&__heap_start : (int)__brkval);
}

void bench() {
  static Stream_ s;                       // 60-reading window + state, as on the ESP nodes
  initStream(s, 0, 0);
  for (int i = 0; i < WIN; i++) {         // a realistic DHT11-like window: 23 C with 1-degree steps
    float v = 23.0f + ((i / 17) % 2);
    pushHistory(s, v, v);
  }
  float f[4];
  const int N = 200;
  unsigned long t0 = micros();
  for (int i = 0; i < N; i++) deviceFeatures(s, f);
  unsigned long t1 = micros();
  volatile int r = 0;
  for (int i = 0; i < N; i++) r += device_tree_predict_temp(f);
  unsigned long t2 = micros();
  Serial.print(F("BENCH,"));
  Serial.print((t1 - t0) / (float)N, 1); Serial.print(',');
  Serial.print((t2 - t1) / (float)N, 2); Serial.print(',');
  Serial.print(freeSram()); Serial.print(',');
  Serial.println((int)sizeof(Stream_));
}

void setup() {
  pinMode(PIR_PIN, INPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  delay(500);
  Serial.println(F("HELLO,arduino_pir,1.0"));
  bench();
}

void loop() {
  int v = digitalRead(PIR_PIN);
  if (v != state) {
    state = v;
    if (v) events++;
    digitalWrite(LED_BUILTIN, v);
    Serial.print(F("M,")); Serial.print(v); Serial.print(','); Serial.println(millis());
  }
  if (millis() - lastBeat >= 10000UL) {
    lastBeat = millis();
    Serial.print(F("H,")); Serial.print(state); Serial.print(','); Serial.print(events); Serial.print(',');
    Serial.println(millis());
    events = 0;
  }
  delay(20);
}
