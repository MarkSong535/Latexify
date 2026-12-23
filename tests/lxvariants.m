// Cost of each pipeline design choice: runs one fixed image mix under each variant of LXOptions
// (and the MoE's compute units), recording what it read (for accuracy) and what it cost.
//   lxvariants <models> <bench-root> <out.json> latex|qr [rounds]
//   lxvariants <models> <bench-root> <out.json> moe <rounds> <dump-dir> <model-dir>...   quantized MoE builds
// In moe mode each model directory gets two windows: the whole pipeline on the LaTeX mix (accuracy and
// cost, defaults otherwise), then the three models alone, replaying real inputs dumped by
// LX_DUMP_MOE (trunk on every trunk input, each head on its own), which isolates the models' cost.
// Layout: idle ≥50 s | variant 1 | … | variant n | (again in reverse order, per extra round) | idle ≥50 s.
// Every window starts and ends on a battery-telemetry refresh (see lxpower.h) and lasts ≥45 s: the
// first pass over the mix is recorded, then the mix repeats. Images are decoded once, before the
// windows, so only the recognizer is measured. Reverse-order rounds cancel slow drift (thermals,
// background work) between early and late variants.
#import "lxpower.h"

typedef struct {
    const char *name;
    LXOptions o;
    MLComputeUnits units;
    const char *models;  // MoE directory (moe mode)
} Variant;

static NSArray<MLMultiArray *> *loadInputs(NSString *path, NSArray<NSNumber *> *shape) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    NSInteger n = 1;
    for (NSNumber *k in shape) n *= k.integerValue;
    NSMutableArray *out = [NSMutableArray array];
    for (NSUInteger off = 0; off + n * 4 <= d.length && out.count < 400; off += n * 4) {
        MLMultiArray *x = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:nil];
        memcpy(x.dataPointer, (const char *)d.bytes + off, n * 4);
        [out addObject:[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels": [MLFeatureValue featureValueWithMultiArray:x]} error:nil]];
    }
    return out;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 5) { fprintf(stderr, "usage: lxvariants <models> <bench-root> <out.json> latex|qr [rounds]\n"); return 2; }
        NSString *models = @(argv[1]), *root = @(argv[2]);
        BOOL qr = !strcmp(argv[4], "qr"), moeMode = !strcmp(argv[4], "moe");
        int rounds = argc > 5 ? atoi(argv[5]) : 2;
        NSString *dumpDir = moeMode && argc > 6 ? @(argv[6]) : nil;
        LXOptions d = LXDefaultOptions();
        NSMutableArray<NSValue *> *list = [NSMutableArray array];
        void (^add)(const char *, void (^)(LXOptions *), MLComputeUnits) = ^(const char *name, void (^f)(LXOptions *), MLComputeUnits u) {
            Variant v = {name, d, u};
            if (f) f(&v.o);
            [list addObject:[NSValue valueWithBytes:&v objCType:@encode(Variant)]];
        };
        if (moeMode) {
            for (int i = 7; i < argc; i++) {
                Variant v = {strrchr(argv[i], '/') ? strrchr(argv[i], '/') + 1 : argv[i], d, MLComputeUnitsAll, argv[i]};
                [list addObject:[NSValue valueWithBytes:&v objCType:@encode(Variant)]];
            }
        } else if (!qr) {
            add("baseline", nil, MLComputeUnitsAll);
            add("no MoE (Vision only)", ^(LXOptions *o) { o->moe = NO; }, MLComputeUnitsAll);
            add("no second opinion", ^(LXOptions *o) { o->secondOpinion = NO; }, MLComputeUnitsAll);
            add("no script re-reads", ^(LXOptions *o) { o->scriptReads = NO; }, MLComputeUnitsAll);
            add("no upscaling", ^(LXOptions *o) { o->upscaleSide = 0; }, MLComputeUnitsAll);
            add("upscale to 300 px", ^(LXOptions *o) { o->upscaleSide = 300; }, MLComputeUnitsAll);
            add("Vision fast level", ^(LXOptions *o) { o->fast = YES; }, MLComputeUnitsAll);
            add("Vision on Neural Engine", ^(LXOptions *o) { o->visionDevice = LXDeviceNeuralEngine; }, MLComputeUnitsAll);
            add("Vision on GPU", ^(LXOptions *o) { o->visionDevice = LXDeviceGPU; }, MLComputeUnitsAll);
            add("Vision on CPU", ^(LXOptions *o) { o->visionDevice = LXDeviceCPU; }, MLComputeUnitsAll);
            add("MoE on CPU", nil, MLComputeUnitsCPUOnly);
            add("MoE on CPU+Neural Engine", nil, MLComputeUnitsCPUAndNeuralEngine);
            add("MoE on CPU+GPU", nil, MLComputeUnitsCPUAndGPU);
        } else {
            add("baseline", nil, MLComputeUnitsAll);
            add("no retry variants", ^(LXOptions *o) { o->codeRetries = NO; }, MLComputeUnitsAll);
            add("no upscaling", ^(LXOptions *o) { o->codeUpscaleSide = 0; }, MLComputeUnitsAll);
            add("upscale to 300 px", ^(LXOptions *o) { o->codeUpscaleSide = 300; }, MLComputeUnitsAll);
        }

        // The mix: LaTeX takes the first images of each set (a fixed, repeatable sample); QR takes all of ZXing.
        NSDictionary *take = qr ? @{@"zxing": @716} : @{@"synthetic": @100, @"gnhk": @150, @"im2latex": @150, @"mw_typeset": @100, @"mathwriting": @100};
        NSMutableArray *files = [NSMutableArray array];
        NSMutableArray *images = [NSMutableArray array];
        for (NSString *set in [take.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
            NSArray *cases = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[root stringByAppendingFormat:@"/%@/cases.json", set]] options:0 error:nil];
            for (NSDictionary *c in [cases subarrayWithRange:NSMakeRange(0, MIN(cases.count, [take[set] unsignedIntegerValue]))]) {
                CGImageRef im = LXLoadImage([root stringByAppendingPathComponent:c[@"file"]]);
                if (!im) continue;
                [files addObject:c[@"file"]];
                [images addObject:(__bridge_transfer id)im];
            }
        }
        fprintf(stderr, "%lu images, %lu variants, %d round(s)\n", (unsigned long)images.count, (unsigned long)list.count, rounds);

        pid_t me = getpid();
        sample(me);
        NSMutableDictionary *ink = [NSMutableDictionary dictionary];  // compute units → loaded reader
        NSMutableArray *runs = [NSMutableArray array];
        Sample i0 = boundary(me);
        Sample a = idleUntil(me, 50);
        NSDictionary *idleBefore = window(i0, a);
        for (int round = 0; round < rounds; round++) {
            NSArray *order = round % 2 ? list.reverseObjectEnumerator.allObjects : list;
            for (NSValue *val in order) {
                Variant v;
                [val getValue:&v];
                LXOpts = v.o;
                MWInk *reader = nil;
                if (!qr && v.o.moe) {
                    id key = v.models ? @(v.models) : @(v.units);
                    reader = ink[key];
                    if (!reader) {
                        MWInkComputeUnits = v.units;
                        NSString *err = nil;
                        reader = [MWInk readerAt:v.models ? @(v.models) : models error:&err];
                        if (!reader) { fprintf(stderr, "%s\n", err.UTF8String); return 1; }
                        ink[key] = reader;
                    }
                }
                // Warm-up outside the window: Vision and Core ML compile for a new device on first use.
                for (NSUInteger k = 0; k < MIN(8, images.count); k++) @autoreleasepool {
                    CGImageRef im = (__bridge CGImageRef)images[k];
                    if (qr) LXBarcodes(im); else LXRecognize(im, reader);
                }
                a = boundary(me);
                NSMutableArray *rows = round ? nil : [NSMutableArray array];
                NSUInteger reads = 0;
                double armed = -1, busy = 0;
                for (NSUInteger k = 0;; k++) @autoreleasepool {
                    if (k >= images.count && now() - a.t >= 45) {
                        double acc, count;
                        telemetry(&acc, &count);
                        if (armed < 0) armed = count;
                        else if (count != armed) break;
                    }
                    CGImageRef im = (__bridge CGImageRef)images[k % images.count];
                    double s0 = now();
                    id outv = qr ? (id)LXBarcodes(im) : (id)(LXRecognize(im, reader).latex ?: @"");
                    double ms = (now() - s0) * 1000;
                    busy += ms;
                    reads++;
                    if (rows && k < images.count) [rows addObject:@{@"file": files[k], qr ? @"codes" : @"output": outv, @"ms": @(ms)}];
                }
                Sample b = sample(me);
                NSDictionary *w = window(a, b);
                double secs = num(w, @"seconds");
                fprintf(stderr, "[%d] %-26s %5lu reads %5.1f s  %5.1f ms/read  CPU %6.1f mJ/read  GPU %.2f W  system %.1f W\n", round, v.name,
                        (unsigned long)reads, secs, busy / reads, num(w, @"processCpuJ") * 1000 / reads, num(w, @"gpuJ") / secs, num(w, @"systemW"));
                NSMutableDictionary *run = [@{@"variant": @(v.name), @"round": @(round), @"reads": @(reads), @"window": w,
                                              @"msPerRead": @(busy / reads), @"cpuMJPerRead": @(num(w, @"processCpuJ") * 1000 / reads),
                                              @"cpuSecondsPerRead": @(num(w, @"processCpuSeconds") / reads)} mutableCopy];
                if (rows) run[@"cases"] = rows;
                if (moeMode) {
                    // The models alone: real inputs, ≥45 s, one window.
                    NSString *dir = @(v.models);
                    NSDictionary *shapes = @{@"trunk": @[@1, @1, @24, @160], @"word": @[@1, @240, @40], @"equation": @[@1, @240, @40]};
                    NSMutableArray *jobs = [NSMutableArray array];  // [model, inputs]
                    double loadMs = 0;
                    for (NSString *stage in @[@"trunk", @"word", @"equation"]) {
                        MLModelConfiguration *cfg = [MLModelConfiguration new];
                        cfg.computeUnits = MLComputeUnitsAll;
                        double l0 = now();
                        MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[dir stringByAppendingFormat:@"/%@.mlmodelc", stage]] configuration:cfg error:nil];
                        loadMs += (now() - l0) * 1000;
                        NSArray *inputs = loadInputs([dumpDir stringByAppendingFormat:@"/%@.f32", stage], shapes[stage]);
                        if (m && inputs.count) [jobs addObject:@[m, inputs]];
                    }
                    for (NSArray *j in jobs) for (id x in [j[1] subarrayWithRange:NSMakeRange(0, MIN(8, [j[1] count]))]) [j[0] predictionFromFeatures:x error:nil];
                    Sample m0 = boundary(me);
                    NSUInteger preds = 0;
                    double armed2 = -1;
                    for (;;) {
                        for (NSArray *j in jobs) for (id x in j[1]) @autoreleasepool { [j[0] predictionFromFeatures:x error:nil]; preds++; }
                        if (now() - m0.t < 45) continue;
                        double acc, count;
                        telemetry(&acc, &count);
                        if (armed2 < 0) armed2 = count;
                        else if (count != armed2) break;
                    }
                    Sample m1 = sample(me);
                    NSDictionary *mw = window(m0, m1);
                    run[@"modelsOnly"] = @{@"predictions": @(preds), @"window": mw, @"loadMs": @(loadMs),
                                           @"usPerPrediction": @(num(mw, @"seconds") * 1e6 / preds),
                                           @"cpuMicroJPerPrediction": @(num(mw, @"processCpuJ") * 1e6 / preds)};
                    fprintf(stderr, "      models only: %lu predictions  %.0f µs each  CPU %.0f µJ each  load %.0f ms\n", (unsigned long)preds,
                            num(mw, @"seconds") * 1e6 / preds, num(mw, @"processCpuJ") * 1e6 / preds, loadMs);
                    b = m1;
                }
                [runs addObject:run];
                a = b;
            }
        }
        Sample i1 = idleUntil(me, 50);
        NSDictionary *idleAfter = window(a, i1);
        NSDictionary *out = @{@"mode": qr ? @"qr" : moeMode ? @"moe" : @"latex", @"images": @(images.count), @"runs": runs,
                              @"idle": @{@"before": idleBefore, @"after": idleAfter,
                                         @"gpuW": @((num(idleBefore, @"gpuJ") + num(idleAfter, @"gpuJ")) / (num(idleBefore, @"seconds") + num(idleAfter, @"seconds"))),
                                         @"systemW": @((num(idleBefore, @"systemW") + num(idleAfter, @"systemW")) / 2)}};
        [[NSJSONSerialization dataWithJSONObject:clean(out) options:NSJSONWritingPrettyPrinted error:nil] writeToFile:@(argv[3]) atomically:YES];
    }
    return 0;
}
