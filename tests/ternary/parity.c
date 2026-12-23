// Parity check: runs ternary.c on dumped trunk inputs, writes features and both heads' logits.
//   parity <ternary.bin> <trunk.f32> <n> <out.f32>
#include "ternary.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc < 5) return 2;
    LXTernary *net = lxt_load(argv[1]);
    if (!net) { fprintf(stderr, "load failed\n"); return 1; }
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[4], "wb");
    int n = atoi(argv[3]);
    static float px[24 * 160], f[240 * 40], w[38 * 40], e[19 * 40];
    for (int i = 0; i < n && fread(px, 4, 24 * 160, in) == 24 * 160; i++) {
        lxt_trunk(net, px, f);
        lxt_head(net, false, f, w, 38);
        lxt_head(net, true, f, e, 19);
        fwrite(f, 4, 240 * 40, out); fwrite(w, 4, 38 * 40, out); fwrite(e, 4, 19 * 40, out);
    }
    long nw; double z; long bytes;
    lxt_stats(net, &nw, &z, &bytes);
    fprintf(stderr, "%ld weights, %.1f%% zero, %ld bytes packed at 2 bits\n", nw, 100 * z, bytes);
    fclose(out); lxt_free(net);
    return 0;
}
