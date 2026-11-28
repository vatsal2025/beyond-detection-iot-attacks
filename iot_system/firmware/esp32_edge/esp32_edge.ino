// ESP32-PICO-KIT as the EDGE node (option A architecture), running the FINAL model of the paper.
//
//   Node A (NodeMCU ESP8266 + DHT11) --UDP over Wi-Fi--> ESP32 edge (this board, + its own DHT11)
//   Arduino Uno + PIR --UART (5V->3.3V resistor divider)--> ESP32 edge GPIO21
//   ESP32 edge --MQTT alerts / summaries only--> laptop (cloud: broker + dashboard)
//
// 1. Commissioning: the edge records COMM clean readings of the 4 streams (T_A, T_B, RH_A, RH_B) and learns the
//    room itself (edge_features.h: joint room model, noise, standardisation, own-past forecaster). The result is
//    stored in flash, so a reboot does not need a new commissioning. MQTT "iot/cmd" = "recommission" restarts it.
// 2. Monitoring: every STRIDE readings it computes 35 features per stream from the last WIN + LAGS readings and
//    runs the XGBoost gate + 4-class classifier (edge_model.h, exported and checked by export_edge_c.py and
//    test_edge_e2e.py). Only decisions leave the room.
//
// The model was trained at 1 reading per minute and DHT11 resolution (1 C, 1 %RH), so readings are rounded to that.
// -DDEMO_FAST samples every 3 s with a 9-minute commissioning, to show the data path in a lab session only.
#include <WiFi.h>
#include <WiFiUdp.h>
#include <PubSubClient.h>
#include <Preferences.h>
#include <DHT.h>
#include <math.h>
#include "edge_features.h"
#include "edge_model.h"

#ifndef WIFI_SSID
#define WIFI_SSID "your-hotspot"
#define WIFI_PASS "your-password"
#define CLOUD_HOST "192.168.0.10"   // laptop running the MQTT broker and dashboard
#endif
#define UDP_PORT 4210
#define DHT_PIN 4
#define PIR_RX 21
#define STRIDE 30                   // a decision every 30 readings (30 min), as in training
#ifdef DEMO_FAST
#define SAMPLE_MS 3000UL
#define COMM 180
#else
#define SAMPLE_MS 60000UL           // 1 reading per minute
#define COMM 2880                   // 2 days of clean readings
#endif
#define STALE_MS (3 * SAMPLE_MS)    // node A reading older than this = missing

#if EDGE_N_FEAT != EF_NF
#error "edge_model.h and edge_features.h disagree on the number of features"
#endif

DHT dht(DHT_PIN, DHT11);
WiFiUDP udp;
WiFiClient net;
PubSubClient mqtt(net);
Preferences prefs;

static const int KINDS[EF_NS] = {0, 0, 1, 1};            // temp, temp, hum, hum
static float commBuf[EF_NS * COMM];                       // 46 KB at COMM = 2880
static int commN = 0;
static ef_comm_t room;
static float B[EF_NS][EF_BUF];
static int filled = 0, since = 0, state[EF_NS] = {0}, last[EF_NS] = {-1, -1, -1, -1};
static bool occupied = false;
static float lastA_T = NAN, lastA_H = NAN;
static uint32_t lastA_ms = 0;
static const char *NAMES[] = {"normal", "stuck", "replay", "spoof", "drift"};

static void status(const char *msg) {
  Serial.println(msg);
  if (mqtt.connected()) mqtt.publish("iot/status", msg, true);
}

static void push(const float *r) {
  for (int s = 0; s < EF_NS; s++) {
    memmove(B[s], B[s] + 1, (EF_BUF - 1) * sizeof(float));
    B[s][EF_BUF - 1] = r[s];
  }
  if (filled < EF_BUF) filled++;
}

static void decide() {
  static float F[EF_NS][EF_NF];
  uint32_t t0 = micros();
  ef_features(&room, B, F);
  uint32_t t1 = micros();
  int k[EF_NS]; float pa[EF_NS], conf[EF_NS];
  for (int s = 0; s < EF_NS; s++) k[s] = edge_predict(F[s], &pa[s], &conf[s]);
  uint32_t t2 = micros();
  char sum[160];
  snprintf(sum, sizeof sum, "{\"labels\":[%d,%d,%d,%d],\"occ\":%d,\"feat_us\":%lu,\"model_us\":%lu}",
           k[0], k[1], k[2], k[3], occupied, (unsigned long)(t1 - t0), (unsigned long)(t2 - t1));
  mqtt.publish("iot/summary", sum, false);
  for (int s = 0; s < EF_NS; s++) {
    if (k[s] == last[s] && k[s] != state[s]) {          // alert after 2 equal decisions
      state[s] = k[s];
      char msg[160];
      snprintf(msg, sizeof msg, "{\"sid\":%d,\"label\":\"%s\",\"p_attack\":%.2f,\"conf\":%.2f,\"occ\":%d}",
               s, NAMES[k[s]], pa[s], conf[s], occupied);
      mqtt.publish("iot/alert", msg, false);
    }
    last[s] = k[s];
  }
  Serial.printf("decision: features %lu us, model %lu us, free heap %u\n", (unsigned long)(t1 - t0),
                (unsigned long)(t2 - t1), ESP.getFreeHeap());
}

static void finishCommissioning() {
  uint32_t t0 = micros();
  ef_commission(&room, commBuf, COMM, NULL, KINDS);
  uint32_t us = micros() - t0;
  prefs.putBytes("room", &room, sizeof room);
  char msg[96];
  snprintf(msg, sizeof msg, "commissioned on %d readings in %lu us, saved to flash", COMM, (unsigned long)us);
  status(msg);
}

static void onMqtt(char *topic, byte *payload, unsigned int len) {
  if (len >= 12 && !memcmp(payload, "recommission", 12)) {
    room.ok = 0; commN = 0; filled = 0; prefs.remove("room");
    status("recommissioning started");
  }
}

// once at boot: cost of commissioning, features and model on this chip (read it on the serial monitor)
static void benchmark() {
  uint32_t seed = 1;
  for (int t = 0; t < COMM; t++) {
    float base = 22 + 2 * sinf(t * 6.2832f / 1440), hum = 45 - 5 * sinf(t * 6.2832f / 1440);
    seed = seed * 1103515245u + 12345u; float n1 = ((seed >> 16) & 0xff) / 255.0f - 0.5f;
    commBuf[0 * COMM + t] = roundf(base + n1); commBuf[1 * COMM + t] = roundf(base + 0.5f - n1);
    commBuf[2 * COMM + t] = roundf(hum + n1); commBuf[3 * COMM + t] = roundf(hum + 1 - n1);
  }
  ef_comm_t C;
  uint32_t t0 = micros(); ef_commission(&C, commBuf, COMM, NULL, KINDS); uint32_t t1 = micros();
  for (int s = 0; s < EF_NS; s++) for (int i = 0; i < EF_BUF; i++) B[s][i] = commBuf[s * COMM + COMM - EF_BUF + i];
  static float F[EF_NS][EF_NF];
  uint32_t t2 = micros(); for (int i = 0; i < 20; i++) ef_features(&C, B, F); uint32_t t3 = micros();
  float p, c; volatile int k = 0;
  for (int i = 0; i < 20; i++) for (int s = 0; s < EF_NS; s++) k += edge_predict(F[s], &p, &c);
  uint32_t t4 = micros();
  Serial.printf("BENCH commissioning %lu us; per decision (4 streams): features %.0f us, model %.0f us; free heap %u\n",
                (unsigned long)(t1 - t0), (t3 - t2) / 20.0f, (t4 - t3) / 20.0f, ESP.getFreeHeap());
  filled = 0;
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(115200, SERIAL_8N1, PIR_RX, -1);      // same baud as arduino_pir.ino
  dht.begin();
  benchmark();
  prefs.begin("edge", false);
  if (prefs.getBytesLength("room") == sizeof room) { prefs.getBytes("room", &room, sizeof room); }
  Serial.println(room.ok ? "room model loaded from flash" : "no room model: commissioning");
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  udp.begin(UDP_PORT);
  mqtt.setServer(CLOUD_HOST, 1883);
  mqtt.setCallback(onMqtt);
}

void loop() {
  static uint32_t nextRead = 0;
  if (WiFi.status() == WL_CONNECTED && !mqtt.connected() && mqtt.connect("edge-esp32")) mqtt.subscribe("iot/cmd");
  mqtt.loop();
  int n = udp.parsePacket();                           // "T,H" from node A
  if (n > 0) {
    char b[48] = {0}; udp.read(b, sizeof b - 1);
    if (sscanf(b, "%f,%f", &lastA_T, &lastA_H) == 2) lastA_ms = millis();
  }
  static char line[48]; static int ln = 0;             // Arduino sends "M,<0|1>,<millis>" lines
  while (Serial2.available()) {
    char c = Serial2.read();
    if (c == '\n') { line[ln] = 0; if (line[0] == 'M' && line[1] == ',') occupied = line[2] == '1'; ln = 0; }
    else if (ln < (int)sizeof line - 1) line[ln++] = c;
  }
  if ((int32_t)(millis() - nextRead) < 0) return;
  nextRead = millis() + SAMPLE_MS;
  bool freshA = lastA_ms && millis() - lastA_ms < STALE_MS;
  float r[EF_NS] = {lastA_T, dht.readTemperature(), lastA_H, dht.readHumidity()};
  if (!freshA || isnan(r[0]) || isnan(r[1]) || isnan(r[2]) || isnan(r[3])) return;   // missing reading: skip
  for (int s = 0; s < EF_NS; s++) r[s] = roundf(r[s]);                              // DHT11 profile: 1 C, 1 %RH
  if (!room.ok) {
    for (int s = 0; s < EF_NS; s++) commBuf[s * COMM + commN] = r[s];
    if (++commN == COMM) finishCommissioning();
    return;
  }
  push(r);
  if (filled == EF_BUF && ++since >= STRIDE) { since = 0; decide(); }
}
