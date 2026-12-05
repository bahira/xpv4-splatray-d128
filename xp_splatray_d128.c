/* XPv4 D=128 on the XENO-SPLAT-RAY (Veronese-Plucker) lifting.
   3D splats are lifted with the 10-d Veronese-Plucker features
       K(p) = [x,y,z, x^2,y^2,z^2, xy,xz,yz, |p|^2]
   embedded in D=128 (dims 10..127 are zero). For a ray (o,d), |d|=1,
   o_perp = o - <o,d>d,
       Q = [2b o_perp - g d, b d_x^2, b d_y^2, b d_z^2, 2b d_x d_y, 2b d_x d_z, 2b d_y d_z, -b]
   so <Q,K(p)> = b|o_perp|^2 - b dist^2(p, ray) - g depth(p).
   The XPv4 page/chunk hierarchy prunes with the exact dual bound
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,K_t>. Checked against a brute-force FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define DACT 10
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K;          /* lifted features, N*D (only first DACT non-zero) */
static float  Q[D], Qn;

typedef struct { float L[D], U[D]; float mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_lift(uint32_t t) { const float *k = K + (size_t)t * D; float s = 0; for (int d = 0; d < DACT; d++) s += Q[d] * k[d]; return s; }
static inline float block_mean(const Block *b) { return dot128(Q, b->mu); }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball);
}

static void set_feat(float *f, float x, float y, float z) {
    f[0]=x; f[1]=y; f[2]=z; f[3]=x*x; f[4]=y*y; f[5]=z*z; f[6]=x*y; f[7]=x*z; f[8]=y*z; f[9]=x*x+y*y+z*z;
}

int main(void) {
    double sigma = 0.2;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float beta = 1.0f, gam = 0.1f;
    if (getenv("BETA")) beta = (float)atof(getenv("BETA"));
    if (getenv("GAMMA")) gam = (float)atof(getenv("GAMMA"));
    float dp = 1.0f, dc = 0.5f;
    if (getenv("DP")) dp = (float)atof(getenv("DP"));
    if (getenv("DC")) dc = (float)atof(getenv("DC"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    /* ray */
    float dir[3], o[3], op[3];
    { float n = 0; for (int i = 0; i < 3; i++) { dir[i] = nrand(); n += dir[i]*dir[i]; } n = sqrtf(n); for (int i = 0; i < 3; i++) dir[i] /= n;
      for (int i = 0; i < 3; i++) o[i] = nrand();
      float od = o[0]*dir[0]+o[1]*dir[1]+o[2]*dir[2];
      for (int i = 0; i < 3; i++) op[i] = o[i] - od*dir[i]; }

    memset(Q, 0, sizeof(Q));
    for (int i = 0; i < 3; i++) Q[i] = 2.0f*beta*op[i] - gam*dir[i];
    Q[3]=beta*dir[0]*dir[0]; Q[4]=beta*dir[1]*dir[1]; Q[5]=beta*dir[2]*dir[2];
    Q[6]=2.0f*beta*dir[0]*dir[1]; Q[7]=2.0f*beta*dir[0]*dir[2]; Q[8]=2.0f*beta*dir[1]*dir[2];
    Q[9]=-beta;
    Qn = sqrtf(dot128(Q, Q));

    double tb = now_ms();
    float proto[3];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int i = 0; i < 3; i++) proto[i] = 2.0f*nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i; float *k = K + (size_t)t * D;
            set_feat(k, proto[0] + (float)sigma*nrand(), proto[1] + (float)sigma*nrand(), proto[2] + (float)sigma*nrand());
        }
    }
    uint32_t needle = 123456, np = needle / PAGE;
    for (uint32_t i = 0; i < PAGE; i++) {
        uint32_t t = np * PAGE + i; float *k = K + (size_t)t * D;
        set_feat(k, op[0] + 0.1f*dir[0] + (float)sigma*nrand(), op[1] + 0.1f*dir[1] + (float)sigma*nrand(), op[2] + 0.1f*dir[2] + (float)sigma*nrand());
    }
    { float *k = K + (size_t)needle * D; set_feat(k, op[0] + 0.1f*dir[0], op[1] + 0.1f*dir[1], op[2] + 0.1f*dir[2]); }

    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int dd = 0; dd < D; dd++) { b->L[dd] = 1e30f; b->U[dd] = -1e30f; b->mu[dd] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; for (int dd = 0; dd < D; dd++) { if (k[dd] < b->L[dd]) b->L[dd] = k[dd]; if (k[dd] > b->U[dd]) b->U[dd] = k[dd]; b->mu[dd] += k[dd]; } }
        for (int dd = 0; dd < D; dd++) b->mu[dd] /= CHUNK;
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int dd = 0; dd < D; dd++) { float df = k[dd] - b->mu[dd]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int dd = 0; dd < D; dd++) { b->L[dd] = 1e30f; b->U[dd] = -1e30f; b->mu[dd] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; for (int dd = 0; dd < D; dd++) { if (k[dd] < b->L[dd]) b->L[dd] = k[dd]; if (k[dd] > b->U[dd]) b->U[dd] = k[dd]; b->mu[dd] += k[dd]; } }
        for (int dd = 0; dd < D; dd++) b->mu[dd] /= PAGE;
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int dd = 0; dd < D; dd++) { float df = k[dd] - b->mu[dd]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    double t0 = now_ms();
    float mx = -1e30f; uint32_t barg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float s = exact_lift(t); if (s > mx) { mx = s; barg = t; } }
    double sum = 0.0, acc[D]; memset(acc, 0, sizeof(acc));
    for (uint32_t t = 0; t < N_TOK; t++) {
        float s = exact_lift(t); double w = exp((double)(s - mx)); sum += w;
        const float *k = K + (size_t)t * D; for (int dd = 0; dd < D; dd++) acc[dd] += w * (double)k[dd];
    }
    float bf_out[D], bf_logZ = mx + (float)log(sum);
    for (int dd = 0; dd < D; dd++) bf_out[dd] = (float)(acc[dd] / sum);
    double dtbf = now_ms() - t0;

    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_lift(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_lift(g * CHUNK + i) > ub + 1e-3f) viol++; }

    t0 = now_ms();
    typedef struct { float s; uint32_t p; } Cand;
    Cand top[8]; for (int k = 0; k < 8; k++) { top[k].s = -1e30f; top[k].p = 0; }
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); if (ub > top[7].s) { int pos = 7; while (pos > 0 && ub > top[pos - 1].s) { top[pos] = top[pos - 1]; pos--; } top[pos].s = ub; top[pos].p = p; } }
    float m_best = -1e30f; uint32_t arg_best = 0;
    for (int k = 0; k < 8; k++) { uint32_t p = top[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float s = exact_lift(t); if (s > m_best) { m_best = s; arg_best = t; } } }
    sum = 0.0; memset(acc, 0, sizeof(acc));
    uint64_t ck = 0; float l0max = -1e30f; uint32_t l0arg = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float ub = block_ub(b);
        if (ub < m_best - dp) {
            float ms = block_mean(b); double w = PAGE * exp((double)(ms - m_best)); sum += w;
            for (int dd = 0; dd < D; dd++) acc[dd] += w * (double)b->mu[dd];
            continue;
        }
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; const Block *cb = &chunks[g]; float cub = block_ub(cb);
            if (cub < m_best - dc) {
                float ms = block_mean(cb); double w = CHUNK * exp((double)(ms - m_best)); sum += w;
                for (int dd = 0; dd < D; dd++) acc[dd] += w * (double)cb->mu[dd];
                continue;
            }
            ck++;
            for (uint32_t i = 0; i < CHUNK; i++) {
                uint32_t t = g * CHUNK + i; float s = exact_lift(t); if (s > l0max) { l0max = s; l0arg = t; }
                double w = exp((double)(s - m_best)); sum += w;
                const float *k = K + (size_t)t * D; for (int dd = 0; dd < D; dd++) acc[dd] += w * (double)k[dd];
            }
        }
    }
    float xp_out[D], xp_logZ = m_best + (float)log(sum);
    for (int dd = 0; dd < D; dd++) xp_out[dd] = (float)(acc[dd] / sum);
    uint32_t xp_arg = (l0max > m_best) ? l0arg : arg_best;
    double dt_xp = now_ms() - t0;

    double dot = 0, na = 0, nb = 0;
    for (int dd = 0; dd < D; dd++) { dot += (double)xp_out[dd] * bf_out[dd]; na += (double)xp_out[dd] * xp_out[dd]; nb += (double)bf_out[dd] * bf_out[dd]; }
    float cos = (float)(dot / (sqrt(na) * sqrt(nb)));

    printf("Build+index: %.1f ms (D=%d, active=%d, N=%u, sigma=%.3f)\n", dtb, D, DACT, N_TOK, sigma);
    printf("Brute force FP32: %.1f ms  max=%.5f arg=%u (needle=%u)\n", dtbf, mx, barg, needle);
    printf("XPv4: %.1f ms | hits=%d/1 (arg=%u) | cos=%.6f | dlogZ=%.5f | chunks %llu/%d (%.3f%%)\n",
           dt_xp, xp_arg == barg ? 1 : 0, xp_arg, cos, fabsf(xp_logZ - bf_logZ),
           (unsigned long long)ck, N_CHUNKS, 100.0 * (double)ck / N_CHUNKS);
    printf("Bound check (UB >= true max): %ld violations over %d blocks\n", viol, N_PAGES + N_CHUNKS);
    printf("Note: dims %d..%d are zero-padded; they contribute 0 to every dot and bound.\n", DACT, D - 1);
    return (viol == 0 && xp_arg == barg) ? 0 : 1;
}
