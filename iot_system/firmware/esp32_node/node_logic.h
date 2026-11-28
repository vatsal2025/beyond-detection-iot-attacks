// Portable node logic (no Arduino calls): history buffers, own-sensor features, lab attacks,
// JSON formatting and the outgoing message buffer. Compiled into the firmware AND into the
// host unit test (tests/test_firmware_logic.py builds it with g++ and compares with common.py).
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#ifndef WIN
#define WIN 60            // 60 readings = 1 hour window
#endif
#ifndef STRIDE
#define STRIDE 30         // self-check / ground truth every 30 minutes
#endif
#ifndef HIST
#define HIST 720          // 12 h of true readings, used by the replay attack
#endif

enum { ATK_NONE = 0, ATK_STUCK = 1, ATK_REPLAY = 2, ATK_SPOOF = 3, ATK_DRIFT = 4 };

struct Stream_ {
  int sid, kind;                 // kind 0 = temperature, 1 = humidity
  float real[HIST];              // true readings (ring)
  int realHead, realCount;
  float rep[WIN];                // reported readings (ring) -> self-check features
  int repHead, count;
  uint32_t seq;
  int selfCheck;
  unsigned long lastCheckUs;
  float lastRaw, lastReported;
  int attack, atkLen, atkPos, atkDelay;
  float atkMag, stuckValue;
  int curLabel;
  int labels[STRIDE];
  int labelHead, labelCount;
};

static inline void initStream(Stream_ &s, int sid, int kind) {
  memset(&s, 0, sizeof s);
  s.sid = sid; s.kind = kind;
  s.lastRaw = NAN; s.lastReported = NAN;
}

static inline bool validReading(int kind, float v) {
  if (isnan(v)) return false;
  return kind == 0 ? (v > -40.0f && v < 80.0f) : (v >= 0.0f && v <= 100.0f);
}

static inline int attackCode(const char *t) {
  if (!strcmp(t, "stuck")) return ATK_STUCK;
  if (!strcmp(t, "replay")) return ATK_REPLAY;
  if (!strcmp(t, "spoof")) return ATK_SPOOF;
  if (!strcmp(t, "drift")) return ATK_DRIFT;
  return ATK_NONE;
}

static inline void startAttack(Stream_ &s, int code, int minutes, float mag, int delayMin) {
  s.attack = code;
  s.atkLen = minutes > 0 ? minutes : 1;
  s.atkPos = 0;
  s.atkMag = mag;
  s.atkDelay = delayMin < 1 ? 1 : (delayMin >= HIST ? HIST - 1 : delayMin);
  s.stuckValue = s.lastReported;
}

static inline float realAgo(const Stream_ &s, int ago) {        // true reading `ago` minutes back
  if (s.realCount == 0) return NAN;
  if (ago > s.realCount) ago = s.realCount;
  int i = (s.realHead - ago + HIST) % HIST;
  return s.real[i];
}

// What the node reports this minute. Advances the attack clock even when the sensor read failed.
static inline float applyAttack(Stream_ &s, float raw) {
  s.curLabel = 0;
  if (!s.attack) return raw;
  float v = raw;
  switch (s.attack) {
    case ATK_STUCK:  v = isnan(s.stuckValue) ? raw : s.stuckValue; if (isnan(s.stuckValue)) s.stuckValue = raw; break;
    case ATK_REPLAY: { float r = realAgo(s, s.atkDelay); v = isnan(r) ? raw : r; } break;
    case ATK_SPOOF:  v = raw + s.atkMag; break;
    case ATK_DRIFT:  v = raw + s.atkMag * (float)s.atkPos / (float)s.atkLen; break;
  }
  s.curLabel = s.attack;
  if (++s.atkPos >= s.atkLen) s.attack = ATK_NONE;
  return v;
}

static inline void pushHistory(Stream_ &s, float raw, float reported) {
  s.real[s.realHead] = raw;
  s.realHead = (s.realHead + 1) % HIST;
  if (s.realCount < HIST) s.realCount++;
  s.rep[s.repHead] = reported;
  s.repHead = (s.repHead + 1) % WIN;
  if (s.count < WIN) s.count++;
  s.lastRaw = raw;
  s.lastReported = reported;
}

// Same 4 own-sensor features as common.device_features(): raw_std, longest_run/WIN, frac_flat, mean_abs_step
static inline void deviceFeatures(const Stream_ &s, float *f) {
  float w[WIN];
  for (int i = 0; i < WIN; i++) w[i] = s.rep[(s.repHead + i) % WIN];      // oldest -> newest
  double mean = 0;
  for (int i = 0; i < WIN; i++) mean += w[i];
  mean /= WIN;
  double var = 0, absStep = 0;
  int flat = 0, run = 0, best = 0;
  for (int i = 0; i < WIN; i++) var += (w[i] - mean) * (w[i] - mean);
  for (int i = 1; i < WIN; i++) {
    float d = w[i] - w[i - 1];
    absStep += fabsf(d);
    if (d == 0) { flat++; run++; if (run > best) best = run; } else run = 0;
  }
  f[0] = (float)sqrt(var / WIN);
  f[1] = (float)best / WIN;
  f[2] = (float)flat / (WIN - 1);
  f[3] = (float)(absStep / (WIN - 1));
}

static inline void recordLabel(Stream_ &s, uint32_t /*minute*/) {
  s.labels[s.labelHead] = s.curLabel;
  s.labelHead = (s.labelHead + 1) % STRIDE;
  if (s.labelCount < STRIDE) s.labelCount++;
}

static inline int formatReading(char *buf, size_t n, int sid, uint32_t boot, uint32_t seq, uint32_t minute,
                                float v, int sc, bool err) {
  if (err || isnan(v))
    return snprintf(buf, n, "{\"sid\":%d,\"boot\":%lu,\"seq\":%lu,\"t\":%lu,\"v\":null,\"sc\":%d,\"q\":1}",
                    sid, (unsigned long)boot, (unsigned long)seq, (unsigned long)minute, sc);
  return snprintf(buf, n, "{\"sid\":%d,\"boot\":%lu,\"seq\":%lu,\"t\":%lu,\"v\":%.2f,\"sc\":%d,\"q\":0}",
                  sid, (unsigned long)boot, (unsigned long)seq, (unsigned long)minute, v, sc);
}

static inline int formatGroundTruth(char *buf, size_t n, const Stream_ &s, uint32_t t0) {
  int k = snprintf(buf, n, "{\"sid\":%d,\"t0\":%lu,\"labels\":[", s.sid, (unsigned long)t0);
  for (int i = 0; i < STRIDE && k < (int)n - 4; i++)
    k += snprintf(buf + k, n - k, i ? ",%d" : "%d", s.labels[(s.labelHead + i) % STRIDE]);
  k += snprintf(buf + k, n - k, "]}");
  return k;
}

// ------------------------------------------------------------------ outgoing buffer
struct OutMsg { char topic[44]; char payload[160]; };
#ifndef OUTBOX_CAP
#define OUTBOX_CAP 200    // ~50 KB: 100 minutes of both streams while the broker is unreachable
#endif
struct Outbox {
  OutMsg q[OUTBOX_CAP];
  int head = 0, n = 0;
  int dropped = 0;
  int count() const { return n; }
  void push(const OutMsg &m) {
    if (n == OUTBOX_CAP) { head = (head + 1) % OUTBOX_CAP; n--; dropped++; }   // drop the oldest
    q[(head + n) % OUTBOX_CAP] = m;
    n++;
  }
  const OutMsg &peek() const { return q[head]; }
  void pop() { if (n) { head = (head + 1) % OUTBOX_CAP; n--; } }
};
