// On-device commissioning + the 35 input features of the final edge model, in plain C.
// Mirrors iot_system/edge35.py line by line; test_edge_e2e.py checks both give the same features and decisions.
//
//   ef_commission(): learns the room from COMM clean readings (joint room model, residual noise, per-stream
//                    standardisation, own-past forecaster with 5 lags)
//   ef_features():   35 features per stream from the last WIN + LAGS readings
//
// Commissioning maths is done in double; features use ef_t = double by default, like the Python reference, and are
// rounded to float only as model input (as XGBoost does). The ESP32 has no double FPU, but a decision is needed only
// every 30 minutes. -DEF_FLOAT selects single precision (faster, about 1% of decisions differ from Python).
#pragma once
#include <math.h>
#include <string.h>

#define EF_NS 4
#define EF_WIN 60
#define EF_LAGS 5
#define EF_BUF (EF_WIN + EF_LAGS)
#define EF_NF 35

#ifdef EF_FLOAT
typedef float ef_t;
#else
typedef double ef_t;
#endif

typedef struct {
  ef_t beta[EF_NS][EF_NS];   // beta[s][j]: weight of stream j in the room model of stream s (j != s)
  ef_t b0[EF_NS];            // intercept of the room model of stream s
  ef_t rsd[EF_NS];           // residual noise of stream s (with the sensor resolution floor)
  ef_t V[EF_NS][EF_NS];      // attack signature of stream j, in noise units
  ef_t mu[EF_NS], sd[EF_NS]; // commissioning mean and spread (standardisation)
  ef_t w[EF_NS][EF_LAGS];    // own-past forecaster: z_t = wb + sum_k w[k] z_{t-k-1}
  ef_t wb[EF_NS];
  int same[EF_NS][EF_NS], nsame[EF_NS];   // same-type neighbours
  int ok;
} ef_comm_t;

// solve A x = y (n <= 8) by Gaussian elimination with partial pivoting; a pivot that is ~0 (a predictor that
// never moved during commissioning) gets weight 0, like a pseudo-inverse would give it
static void ef_solve(double A[8][8], double *y, int n, double *x) {
  int piv[8]; double scale = 0;
  for (int i = 0; i < n; i++) { piv[i] = i; if (fabs(A[i][i]) > scale) scale = fabs(A[i][i]); }
  int used[8] = {0};
  for (int c = 0; c < n; c++) {
    int r = -1; double best = 0;
    for (int i = 0; i < n; i++) if (!used[i] && fabs(A[i][c]) > best) { best = fabs(A[i][c]); r = i; }
    x[c] = 0;
    if (r < 0 || best <= 1e-12 * (scale + 1e-300)) { piv[c] = -1; continue; }
    used[r] = 1; piv[c] = r;
    for (int i = 0; i < n; i++) {
      if (i == r) continue;
      double f = A[i][c] / A[r][c];
      for (int k = c; k < n; k++) A[i][k] -= f * A[r][k];
      y[i] -= f * y[r];
    }
  }
  for (int c = 0; c < n; c++) x[c] = piv[c] < 0 ? 0 : y[piv[c]] / A[piv[c]][c];
}

// X: NS rows of T clean readings (row-major, X[s*T + t]); floor: sensor resolution per stream; kinds: type id
static void ef_commission(ef_comm_t *C, const float *X, int T, const float *floor_, const int *kinds) {
  memset(C, 0, sizeof *C);
  double mean[EF_NS];
  for (int s = 0; s < EF_NS; s++) {
    double m = 0; for (int t = 0; t < T; t++) m += X[s * T + t]; mean[s] = m / T;
    double v = 0; for (int t = 0; t < T; t++) { double d = X[s * T + t] - mean[s]; v += d * d; }
    double sdv = sqrt(v / T) + 1e-6;
    if (floor_ && sdv < floor_[s]) sdv = floor_[s];      // a stream that sat still: spread >= sensor resolution
    C->mu[s] = (ef_t)mean[s]; C->sd[s] = (ef_t)sdv;
  }
  // joint room model: least squares of stream s on the other streams + intercept (centred normal equations)
  for (int s = 0; s < EF_NS; s++) {
    int o[EF_NS - 1], q = 0; for (int j = 0; j < EF_NS; j++) if (j != s) o[q++] = j;
    double A[8][8] = {{0}}, y[8] = {0}, x[8];
    for (int t = 0; t < T; t++) {
      double ys = X[s * T + t] - mean[s];
      for (int a = 0; a < q; a++) {
        double xa = X[o[a] * T + t] - mean[o[a]];
        y[a] += xa * ys;
        for (int b = 0; b < q; b++) A[a][b] += xa * (X[o[b] * T + t] - mean[o[b]]);
      }
    }
    ef_solve(A, y, q, x);
    double icpt = mean[s];
    for (int a = 0; a < q; a++) { C->beta[s][o[a]] = (ef_t)x[a]; icpt -= x[a] * mean[o[a]]; }
    C->b0[s] = (ef_t)icpt;
    double v = 0, m = 0;
    for (int t = 0; t < T; t++) {
      double r = X[s * T + t] - icpt; for (int a = 0; a < q; a++) r -= x[a] * X[o[a] * T + t];
      m += r; v += r * r;
    }
    m /= T; double sdr = sqrt(fmax(v / T - m * m, 0));
    if (sdr < 1e-3) sdr = 1e-3;
    if (floor_ && sdr < floor_[s]) sdr = floor_[s];
    C->rsd[s] = (ef_t)sdr;
  }
  for (int j = 0; j < EF_NS; j++)
    for (int k = 0; k < EF_NS; k++) C->V[j][k] = (k == j ? 1.0f : -C->beta[k][j]) / C->rsd[k];
  // own-past forecaster on standardised readings: ridge (alpha = 1) with intercept, centred
  for (int s = 0; s < EF_NS; s++) {
    int n = T - EF_LAGS;
    double lm[EF_LAGS] = {0}, ym = 0;
    for (int t = EF_LAGS; t < T; t++) {
      ym += (X[s * T + t] - mean[s]) / C->sd[s];
      for (int k = 0; k < EF_LAGS; k++) lm[k] += (X[s * T + t - k - 1] - mean[s]) / C->sd[s];
    }
    ym /= n; for (int k = 0; k < EF_LAGS; k++) lm[k] /= n;
    double A[8][8] = {{0}}, y[8] = {0}, x[8];
    for (int t = EF_LAGS; t < T; t++) {
      double z = (X[s * T + t] - mean[s]) / C->sd[s] - ym, l[EF_LAGS];
      for (int k = 0; k < EF_LAGS; k++) l[k] = (X[s * T + t - k - 1] - mean[s]) / C->sd[s] - lm[k];
      for (int a = 0; a < EF_LAGS; a++) { y[a] += l[a] * z; for (int b = 0; b < EF_LAGS; b++) A[a][b] += l[a] * l[b]; }
    }
    for (int a = 0; a < EF_LAGS; a++) A[a][a] += 1.0;
    ef_solve(A, y, EF_LAGS, x);
    double b = ym;
    for (int k = 0; k < EF_LAGS; k++) { C->w[s][k] = (ef_t)x[k]; b -= x[k] * lm[k]; }
    C->wb[s] = (ef_t)b;
  }
  for (int s = 0; s < EF_NS; s++)
    for (int j = 0; j < EF_NS; j++) if (j != s && kinds[j] == kinds[s]) C->same[s][C->nsame[s]++] = j;
  C->ok = 1;
}

// mean, std, min, max, slope, range, longest equal run (counted from 1), share of flat steps, mean |step|, last-first
static void ef_run_stats(const ef_t *w, int n, ef_t *o) {
  ef_t m = 0, mn = w[0], mx = w[0];
  for (int t = 0; t < n; t++) { m += w[t]; if (w[t] < mn) mn = w[t]; if (w[t] > mx) mx = w[t]; }
  m /= n;
  ef_t v = 0, sxy = 0, sxx = 0, mas = 0;
  int run = 1, best = 1, flat = 0;
  for (int t = 0; t < n; t++) {
    ef_t d = w[t] - m, tc = t - (n - 1) / (ef_t)2;
    v += d * d; sxy += tc * d; sxx += tc * tc;
    if (t) {
      ef_t st = w[t] - w[t - 1];
      if (st == 0) { flat++; run++; if (run > best) best = run; } else run = 1;
      mas += st < 0 ? -st : st;
    }
  }
  if (mx == mn) { m = w[0]; v = 0; sxy = 0; }          // constant window: exact values, as in the Python reference
  o[0] = m; o[1] = sqrt(v / n); o[2] = mn; o[3] = mx; o[4] = sxy / sxx; o[5] = mx - mn; o[6] = (ef_t)best;
  o[7] = (ef_t)flat / (n - 1); o[8] = mas / (n - 1); o[9] = w[n - 1] - w[0];
}

static ef_t ef_corr_steps(const ef_t *a, const ef_t *b, int n) {   // Pearson corr of the steps of a and b
  ef_t ma = 0, mb = 0;
  for (int t = 1; t < n; t++) { ma += a[t] - a[t - 1]; mb += b[t] - b[t - 1]; }
  ma /= (n - 1); mb /= (n - 1);
  ef_t sab = 0, saa = 0, sbb = 0, aa = 0, ab = 0;
  for (int t = 1; t < n; t++) {
    ef_t da = a[t] - a[t - 1] - ma, db = b[t] - b[t - 1] - mb;
    sab += da * db; saa += da * da; sbb += db * db;
    aa += fabs(a[t] - a[t - 1]); ab += fabs(b[t] - b[t - 1]);
  }
  // steps constant to within 0.1 % (flat or perfectly linear window): no step pattern -> 0 (as common.step_corr)
  ef_t sda = sqrt(saa / (n - 1)), sdb = sqrt(sbb / (n - 1));
  if (!(sda > 1e-3 * aa / (n - 1)) || !(sdb > 1e-3 * ab / (n - 1))) return 0;
  return sab / sqrt(saa * sbb);
}

// B[s][i]: last EF_BUF raw readings of stream s, oldest first. F[s]: the 35 features of stream s.
static void ef_features(const ef_comm_t *C, const float B[EF_NS][EF_BUF], float F[EF_NS][EF_NF]) {
  static ef_t x[EF_NS][EF_WIN], e[EF_NS][EF_WIN], r[EF_NS][EF_WIN], z[EF_NS][EF_BUF];
  ef_t zm[EF_NS];
  for (int s = 0; s < EF_NS; s++) {
    for (int i = 0; i < EF_BUF; i++) z[s][i] = ((ef_t)B[s][i] - C->mu[s]) / C->sd[s];
    for (int t = 0; t < EF_WIN; t++) x[s][t] = B[s][EF_LAGS + t];
  }
  for (int s = 0; s < EF_NS; s++) {
    ef_t m = 0;
    for (int t = 0; t < EF_WIN; t++) {
      ef_t v = C->b0[s];
      for (int j = 0; j < EF_NS; j++) if (j != s) v += C->beta[s][j] * x[j][t];
      e[s][t] = v; r[s][t] = x[s][t] - v; m += r[s][t];
    }
    zm[s] = m / EF_WIN / C->rsd[s];
  }
  ef_t zz = 1e-9; for (int s = 0; s < EF_NS; s++) zz += zm[s] * zm[s];
  ef_t iso[EF_NS];
  for (int j = 0; j < EF_NS; j++) {
    ef_t dot = 0, vv = 0;
    for (int k = 0; k < EF_NS; k++) { dot += zm[k] * C->V[j][k]; vv += C->V[j][k] * C->V[j][k]; }
    iso[j] = dot * dot / (vv * zz);
  }
  for (int s = 0; s < EF_NS; s++) {
    float *f = F[s];
    ef_t st[10], o[10];
    // 0-13: room model features (common.window_features + RoomModel._iso)
    ef_run_stats(r[s], EF_WIN, st);
    ef_t sdx = 0;                                      // spread of the raw reading; exactly 0 for a constant window
    {
      ef_t mx = 0, lo = x[s][0], hi = x[s][0];
      for (int t = 0; t < EF_WIN; t++) { mx += x[s][t]; if (x[s][t] < lo) lo = x[s][t]; if (x[s][t] > hi) hi = x[s][t]; }
      mx /= EF_WIN;
      if (hi > lo) { for (int t = 0; t < EF_WIN; t++) sdx += (x[s][t] - mx) * (x[s][t] - mx); sdx = sqrt(sdx / EF_WIN); }
    }
    int run = 0, best = 0, flat = 0; ef_t mas = 0;
    for (int t = 1; t < EF_WIN; t++) {
      ef_t d = x[s][t] - x[s][t - 1];
      if (d == 0) { flat++; run++; if (run > best) best = run; } else run = 0;
      mas += d < 0 ? -d : d;
    }
    ef_t second = -1e30;
    for (int j = 0; j < EF_NS; j++) if (j != s && iso[j] > second) second = iso[j];
    f[0] = st[0]; f[1] = st[1]; f[2] = st[2]; f[3] = st[3]; f[4] = st[4];
    f[5] = sdx; f[6] = (ef_t)best / EF_WIN; f[7] = (ef_t)flat / (EF_WIN - 1);
    f[8] = ef_corr_steps(x[s], e[s], EF_WIN); f[9] = mas / (EF_WIN - 1);
    f[10] = sqrt(zz); f[11] = iso[s]; f[12] = iso[s] - second; f[13] = zm[s];
    // 14-28: standardised window statistics + context vs same-type neighbours
    const ef_t *w = z[s] + EF_LAGS;
    ef_run_stats(w, EF_WIN, st);
    for (int k = 0; k < 10; k++) f[14 + k] = st[k];
    if (C->nsame[s]) {
      ef_t nb[EF_WIN], cx[EF_WIN];
      for (int t = 0; t < EF_WIN; t++) {
        ef_t a = 0; for (int q = 0; q < C->nsame[s]; q++) a += z[C->same[s][q]][EF_LAGS + t];
        nb[t] = a / C->nsame[s]; cx[t] = w[t] - nb[t];
      }
      ef_run_stats(cx, EF_WIN, o);
      ef_t amax = 0; for (int t = 0; t < EF_WIN; t++) { ef_t a = cx[t] < 0 ? -cx[t] : cx[t]; if (a > amax) amax = a; }
      f[24] = o[0]; f[25] = o[1]; f[26] = amax; f[27] = o[4]; f[28] = ef_corr_steps(w, nb, EF_WIN);
    } else {
      f[24] = f[25] = f[26] = f[27] = f[28] = 0;
    }
    // 29-34: residual of the own-past forecaster
    ef_t err[EF_WIN];
    for (int t = 0; t < EF_WIN; t++) {
      ef_t p = C->wb[s];
      for (int k = 0; k < EF_LAGS; k++) p += C->w[s][k] * z[s][EF_LAGS + t - k - 1];
      err[t] = w[t] - p;
    }
    ef_run_stats(err, EF_WIN, o);
    for (int k = 0; k < 6; k++) f[29 + k] = o[k];
  }
}
