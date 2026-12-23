#include "ternary.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H = 24, W = 160, C = 240, T = 40, MAXLAYERS = 16 };

typedef struct {
    int kind, out, in, kh, kw, pad;
    float *alpha, *bias;
    int32_t *taps;   // per output channel: its +1 taps, then its -1 taps (offsets into the padded input)
    int32_t *start;  // out + 1 entries: start of channel o's taps
    int32_t *plus;   // number of +1 taps of channel o
    long weights, zeros;
} Layer;

struct LXTernary {
    int n;
    Layer layer[MAXLAYERS];
};

static bool readAll(FILE *f, void *dst, size_t n) { return fread(dst, 1, n, f) == n; }

// Tap offsets are relative to the padded input's origin: conv1d rows are T + 2·pad long; conv2d planes
// are (h + 2·pad) × (w + 2·pad), and the offset of output (y, x) is added at run time.
static bool build(Layer *L, const int8_t *w, int planeH, int planeW) {
    int k = L->kh * L->kw;
    L->taps = malloc(sizeof(int32_t) * (size_t)L->out * L->in * k);
    L->start = malloc(sizeof(int32_t) * (L->out + 1));
    L->plus = malloc(sizeof(int32_t) * L->out);
    if (!L->taps || !L->start || !L->plus) return false;
    int n = 0;
    int rowLen = L->kind == 2 ? planeW + 2 * L->pad : T + 2 * L->pad;
    int plane = L->kind == 2 ? (planeH + 2 * L->pad) * rowLen : rowLen;
    for (int o = 0; o < L->out; o++) {
        L->start[o] = n;
        for (int sign = 1; sign >= -1; sign -= 2) {
            for (int i = 0; i < L->in; i++)
                for (int dy = 0; dy < L->kh; dy++)
                    for (int dx = 0; dx < L->kw; dx++) {
                        int8_t v = w[((o * L->in + i) * L->kh + dy) * L->kw + dx];
                        if (v != sign) continue;
                        L->taps[n++] = i * plane + dy * rowLen + dx;
                    }
            if (sign == 1) L->plus[o] = n - L->start[o];
        }
    }
    L->start[L->out] = n;
    L->weights = (long)L->out * L->in * k;
    L->zeros = L->weights - n;
    return true;
}

LXTernary *lxt_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[4];
    uint32_t version, count;
    LXTernary *net = calloc(1, sizeof *net);
    // Version 1: one int8 per weight. Version 2: four weights per byte, 2 bits each, low bits first
    // (00 → 0, 01 → +1, 10 → -1), as BitNet's I2_S layout.
    if (!readAll(f, magic, 4) || memcmp(magic, "TERN", 4) || !readAll(f, &version, 4) || (version != 1 && version != 2) ||
        !readAll(f, &count, 4) || count != 10) goto fail;
    // Plane sizes each conv2d sees: 24×160, then 12×80 after the first 2×2 pool.
    int planes[2][2] = {{H, W}, {H / 2, W / 2}};
    for (uint32_t l = 0; l < count; l++) {
        Layer *L = &net->layer[net->n++];
        uint32_t hdr[6];
        if (!readAll(f, hdr, sizeof hdr)) goto fail;
        L->kind = hdr[0]; L->out = hdr[1]; L->in = hdr[2]; L->kh = hdr[3]; L->kw = hdr[4]; L->pad = hdr[5];
        size_t nw = (size_t)L->out * L->in * L->kh * L->kw;
        L->alpha = malloc(4 * L->out);
        L->bias = malloc(4 * L->out);
        int8_t *w = malloc(nw);
        if (!L->alpha || !L->bias || !w || !readAll(f, L->alpha, 4 * L->out) || !readAll(f, L->bias, 4 * L->out)) { free(w); goto fail; }
        if (version == 1 && !readAll(f, w, nw)) { free(w); goto fail; }
        if (version == 2) {
            size_t nb = (nw + 3) / 4;
            uint8_t *packed = malloc(nb);
            if (!packed || !readAll(f, packed, nb)) { free(packed); free(w); goto fail; }
            for (size_t k = 0; k < nw; k++) {
                int code = (packed[k / 4] >> (2 * (k % 4))) & 3;
                w[k] = code == 1 ? 1 : code == 2 ? -1 : 0;
            }
            free(packed);
        }
        bool ok = (L->kind == 2 && l < 2) ? build(L, w, planes[l][0], planes[l][1]) : (L->kind == 1 && l >= 2) ? build(L, w, 0, 0) : false;
        free(w);
        if (!ok) goto fail;
    }
    fclose(f);
    return net;
fail:
    fclose(f);
    lxt_free(net);
    return NULL;
}

void lxt_free(LXTernary *net) {
    if (!net) return;
    for (int l = 0; l < net->n; l++) {
        Layer *L = &net->layer[l];
        free(L->alpha); free(L->bias); free(L->taps); free(L->start); free(L->plus);
    }
    free(net);
}

void lxt_stats(const LXTernary *net, long *weights, double *zeroShare, long *bytesPacked) {
    long w = 0, z = 0, extra = 0;
    for (int l = 0; l < net->n; l++) { w += net->layer[l].weights; z += net->layer[l].zeros; extra += 8 * net->layer[l].out; }
    *weights = w;
    *zeroShare = w ? (double)z / w : 0;
    *bytesPacked = (w * 2 + 7) / 8 + extra;  // 2 bits per weight (I2_S-style) plus α and bias as f32
}

// conv1d over T = 40 steps: x is in×T, y is out×T.
static void conv1d(const Layer *L, const float *x, float *y, bool relu) {
    int rowLen = T + 2 * L->pad;
    float *xp = calloc((size_t)L->in * rowLen, sizeof(float));
    for (int i = 0; i < L->in; i++) memcpy(xp + i * rowLen + L->pad, x + i * T, sizeof(float) * T);
    for (int o = 0; o < L->out; o++) {
        float acc[T] = {0};
        const int32_t *tp = L->taps + L->start[o];
        int np = L->plus[o], nt = L->start[o + 1] - L->start[o];
        for (int e = 0; e < np; e++) { const float *s = xp + tp[e]; for (int t = 0; t < T; t++) acc[t] += s[t]; }
        for (int e = np; e < nt; e++) { const float *s = xp + tp[e]; for (int t = 0; t < T; t++) acc[t] -= s[t]; }
        float a = L->alpha[o], b = L->bias[o];
        float *out = y + o * T;
        for (int t = 0; t < T; t++) { float v = a * acc[t] + b; out[t] = relu && v < 0 ? 0 : v; }
    }
    free(xp);
}

// 3×3 conv2d, pad 1, then ReLU and 2×2 max pool: x is in×h×w, y is out×(h/2)×(w/2).
static void conv2dPool(const Layer *L, const float *x, int h, int w, float *y) {
    int rowLen = w + 2 * L->pad, plane = (h + 2 * L->pad) * rowLen;
    float *xp = calloc((size_t)L->in * plane, sizeof(float));
    for (int i = 0; i < L->in; i++)
        for (int r = 0; r < h; r++) memcpy(xp + i * plane + (r + L->pad) * rowLen + L->pad, x + (i * h + r) * w, sizeof(float) * w);
    float *row = malloc(sizeof(float) * 2 * w);
    for (int o = 0; o < L->out; o++) {
        const int32_t *tp = L->taps + L->start[o];
        int np = L->plus[o], nt = L->start[o + 1] - L->start[o];
        float a = L->alpha[o], b = L->bias[o];
        for (int r = 0; r < h; r += 2) {
            for (int k = 0; k < 2; k++) {  // two input rows → one pooled output row
                float *acc = row + k * w;
                memset(acc, 0, sizeof(float) * w);
                int base = (r + k) * rowLen;
                for (int e = 0; e < np; e++) { const float *s = xp + tp[e] + base; for (int c = 0; c < w; c++) acc[c] += s[c]; }
                for (int e = np; e < nt; e++) { const float *s = xp + tp[e] + base; for (int c = 0; c < w; c++) acc[c] -= s[c]; }
            }
            float *out = y + ((size_t)o * (h / 2) + r / 2) * (w / 2);
            for (int c = 0; c < w / 2; c++) {
                float m = row[2 * c];
                if (row[2 * c + 1] > m) m = row[2 * c + 1];
                if (row[w + 2 * c] > m) m = row[w + 2 * c];
                if (row[w + 2 * c + 1] > m) m = row[w + 2 * c + 1];
                float v = a * m + b;  // α > 0, so scaling commutes with max; ReLU after
                if (a < 0) {          // never for absmean, kept for safety
                    float n = row[2 * c];
                    if (row[2 * c + 1] < n) n = row[2 * c + 1];
                    if (row[w + 2 * c] < n) n = row[w + 2 * c];
                    if (row[w + 2 * c + 1] < n) n = row[w + 2 * c + 1];
                    v = a * n + b;
                }
                out[c] = v < 0 ? 0 : v;
            }
        }
    }
    free(row);
    free(xp);
}

bool lxt_trunk(const LXTernary *net, const float *pixels, float *features) {
    if (!net || net->n != 10) return false;
    float *a = malloc(sizeof(float) * 20 * (H / 2) * (W / 2));
    conv2dPool(&net->layer[0], pixels, H, W, a);             // 1×24×160 → 20×12×80
    conv2dPool(&net->layer[1], a, H / 2, W / 2, features);   // → 40×6×40 = 240×40, channel c·6+h
    free(a);
    return true;
}

bool lxt_head(const LXTernary *net, bool equation, const float *features, float *logits, int classes) {
    if (!net || net->n != 10) return false;
    const Layer *L = &net->layer[equation ? 6 : 2];
    if (L[3].out != classes || L[0].in != C) return false;
    float a[96 * T], b[96 * T];
    conv1d(&L[0], features, a, true);
    conv1d(&L[1], a, b, true);
    conv1d(&L[2], b, a, true);
    conv1d(&L[3], a, logits, false);
    return true;
}
