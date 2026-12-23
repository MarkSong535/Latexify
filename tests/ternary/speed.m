// MoE neural cost per read: trunk + one head on real dumped inputs.
//   speed <Models/moe> <Models/moe-ternary/ternary.bin> <dump-dir> [seconds]
// Compares Core ML fp16 (compute units CPU only, and All) with the ternary C kernel (one CPU thread).
// Reports µs per read (trunk + word head) and process CPU energy per read (proc_pid_rusage ri_energy_nj).
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <libproc.h>
#include "ternary.h"

static double now(void) { return NSProcessInfo.processInfo.systemUptime; }
static uint64_t energy(void) {
    struct rusage_info_v6 r;
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&r) ? 0 : r.ri_energy_nj;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 4) return 2;
        double seconds = argc > 4 ? atof(argv[4]) : 10;
        NSData *raw = [NSData dataWithContentsOfFile:[@(argv[3]) stringByAppendingPathComponent:@"trunk.f32"]];
        int n = (int)MIN(400, raw.length / (24 * 160 * 4));
        const float *px = raw.bytes;
        static float f[240 * 40], logits[38 * 40];

        LXTernary *net = lxt_load(argv[2]);
        long nw; double z; long bytes;
        lxt_stats(net, &nw, &z, &bytes);
        printf("ternary: %ld weights, %.1f%% zero, %.0f KB packed (fp16 Core ML weights: 415 KB)\n", nw, 100 * z, bytes / 1024.0);

        for (int mode = 0; mode < 3; mode++) {
            MLModel *trunk = nil, *word = nil;
            if (mode < 2) {
                MLModelConfiguration *cfg = [MLModelConfiguration new];
                cfg.computeUnits = mode == 0 ? MLComputeUnitsCPUOnly : MLComputeUnitsAll;
                trunk = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[@(argv[1]) stringByAppendingPathComponent:@"trunk.mlmodelc"]] configuration:cfg error:nil];
                word = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[@(argv[1]) stringByAppendingPathComponent:@"word.mlmodelc"]] configuration:cfg error:nil];
            }
            MLMultiArray *xin = [[MLMultiArray alloc] initWithShape:@[@1, @1, @24, @160] dataType:MLMultiArrayDataTypeFloat32 error:nil];
            MLMultiArray *fin = [[MLMultiArray alloc] initWithShape:@[@1, @240, @40] dataType:MLMultiArrayDataTypeFloat32 error:nil];
            void (^one)(int) = ^(int i) {
                if (mode == 2) {
                    lxt_trunk(net, px + (size_t)i * 3840, f);
                    lxt_head(net, false, f, logits, 38);
                    return;
                }
                @autoreleasepool {
                    memcpy(xin.dataPointer, px + (size_t)i * 3840, 3840 * 4);
                    id<MLFeatureProvider> o = [trunk predictionFromFeatures:[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels": xin} error:nil] error:nil];
                    MLMultiArray *y = [o featureValueForName:@"output"].multiArrayValue;
                    // fp16 → fp32 copy, as ink_moe.m does (strides are contiguous here)
                    if (y.dataType == MLMultiArrayDataTypeFloat16) for (int k = 0; k < 9600; k++) ((float *)fin.dataPointer)[k] = ((const _Float16 *)y.dataPointer)[k];
                    else memcpy(fin.dataPointer, y.dataPointer, 9600 * 4);
                    [word predictionFromFeatures:[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels": fin} error:nil] error:nil];
                }
            };
            for (int i = 0; i < 20; i++) one(i % n);
            uint64_t e0 = energy();
            double t0 = now();
            long reads = 0;
            while (now() - t0 < seconds) for (int i = 0; i < n; i++, reads++) one(i);
            double dt = now() - t0;
            uint64_t e1 = energy();
            const char *names[] = {"Core ML fp16, CPU only", "Core ML fp16, All", "ternary C kernel, 1 thread"};
            printf("%-28s %7.1f µs/read   CPU %6.1f µJ/read   (%ld reads)\n", names[mode], dt * 1e6 / reads, (e1 - e0) / 1e3 / reads, reads);
        }
        lxt_free(net);
    }
    return 0;
}
