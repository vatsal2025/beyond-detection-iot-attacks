// Node B full diagnostic: connection test (pull-down trick), pin scan, raw DHT reads with several start pulses.
#include <DHT.h>
const int PINS[] = {4};
int rawRead(int P, int startMs, uint8_t *b, int &edges) {
  pinMode(P, OUTPUT); digitalWrite(P, LOW); delay(startMs);
  pinMode(P, INPUT_PULLUP);
  uint32_t t[100]; int n = 0; int last = digitalRead(P); uint32_t t0 = micros();

  while (micros() - t0 < 8000 && n < 100) { int v = digitalRead(P); if (v != last) { t[n++] = micros() - t0; last = v; } }

  edges = n; memset(b, 0, 5); int bit = 0;
  int s0 = n - 80; if (s0 < 1) s0 = 1;
  for (int i = s0; i + 1 < n && bit < 40; i += 2) { uint32_t lo = t[i] - t[i - 1], hi = t[i + 1] - t[i]; if (lo > hi) b[bit / 8] |= 0x80 >> (bit % 8); bit++; }
  return bit;
}
void setup() { Serial.begin(115200); delay(2000); }
void loop() {
  Serial.println("=== DIAG pass ===");
  for (int p : PINS) {
    pinMode(p, INPUT_PULLDOWN); delay(10);
    int withPD = digitalRead(p);
    if (withPD) Serial.printf("CONN pin %d reads HIGH against pull-down -> something with a pull-up is attached\n", p);
  }
  for (int ms : {1, 18, 20, 25}) {
    uint8_t b[5]; int e; int bits = rawRead(4, ms, b, e);
    bool ok = bits == 40 && ((b[0] + b[1] + b[2] + b[3]) & 0xFF) == b[4];
    Serial.printf("RAW IO4 start=%dms edges=%d H=%d.%d T=%d.%d checksum=%s\n", ms, e, b[0], b[1], b[2], b[3], ok ? "OK" : "BAD");
    delay(1500);
  }
  DHT d(4, DHT11); d.begin(); delay(2000);
  Serial.printf("LIB IO4 DHT11 T=%.1f H=%.1f\n", d.readTemperature(), d.readHumidity());
  delay(1500);
}
