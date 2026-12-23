// CPU-only ternary MoE: the trunk and both heads with weights in {-1, 0, +1} · α (per output channel),
// trained ternary-aware by tests/ternary/train_ternary.py (BitNet b1.58-style absmean + STE).
// Inference has no weight multiplies: each output channel adds the input rows whose weight is +1 and
// subtracts those whose weight is -1, then scales once by α and adds the bias.
#pragma once
#include <stdbool.h>

typedef struct LXTernary LXTernary;

// Loads ternary.bin (10 layers: trunk 2 × conv2d, word head 4 × conv1d, equation head 4 × conv1d).
LXTernary *lxt_load(const char *path);
void lxt_free(LXTernary *net);
// pixels: 1×24×160 → features: 240×40 (channel-major, as the Core ML trunk).
bool lxt_trunk(const LXTernary *net, const float *pixels, float *features);
// features: 240×40 → logits: classes×40 for the equation head (equation = true) or the word head.
bool lxt_head(const LXTernary *net, bool equation, const float *features, float *logits, int classes);
// Weight count and the share that is zero (for reporting).
void lxt_stats(const LXTernary *net, long *weights, double *zeroShare, long *bytesPacked);
