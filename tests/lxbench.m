// Performance and power benchmark for Latexify's recognizer (the code the app runs, without capture).
//   lxbench <models-dir> <bench-root> <out.json> [set ...]          one warm pass per set
//   lxbench --idle <pid> <seconds> <out.json>                       energy of a running Latexify
// Energy sources, none needing root:
//   process CPU energy   proc_pid_rusage ri_energy_nj (exact for this process; CPU only)
//   GPU energy           IOReport "Energy Model/GPU Energy" nJ, system-wide, idle rate subtracted
//   system power         AppleSmartBattery PowerTelemetryData AccumulatedSystemLoad (mW, whole Mac incl.
//                        Neural Engine and display), active average minus the surrounding idle average
// The IOReport CPU/ANE/DRAM channels read 0 without root on this macOS, so the Neural Engine is only
// visible in the whole-system figure.
#import "lxpower.h"

int main(int argc, const char **argv) {
    @autoreleasepool {
        LXOptionsFromEnvironment();  // LX_* design switches (defaults = the app)
        if (argc >= 5 && !strcmp(argv[1], "--idle")) {
            pid_t pid = atoi(argv[2]);
            double seconds = atof(argv[3]);
            Sample a = boundary(pid);
            Sample b = idleUntil(pid, seconds);
            NSDictionary *w = window(a, b);
            NSMutableDictionary *r = [w mutableCopy];
            r[@"processCpuW"] = @(num(w, @"processCpuJ") / num(w, @"seconds"));
            r[@"cpuPercent"] = @(100 * num(w, @"processCpuSeconds") / num(w, @"seconds"));
            [[NSJSONSerialization dataWithJSONObject:clean(r) options:NSJSONWritingPrettyPrinted error:nil] writeToFile:@(argv[4]) atomically:YES];
            printf("%s\n", r.description.UTF8String);
            return 0;
        }
        if (argc < 4) { fprintf(stderr, "usage: lxbench <models> <bench-root> <out.json> [set...] | --idle <pid> <s> <out.json>\n"); return 2; }
        NSString *root = @(argv[2]);
        NSArray *sets = argc > 4 ? [[NSProcessInfo.processInfo.arguments subarrayWithRange:NSMakeRange(4, argc - 4)] copy]
                                 : @[@"synthetic", @"gnhk", @"mathwriting", @"mw_typeset", @"im2latex", @"zxing"];
        pid_t me = getpid();
        NSMutableDictionary *out = [NSMutableDictionary dictionary];
        sample(me);  // subscribe once, outside any window

        // Cold start: loading the three Core ML models, then the first recognition (Vision's own warm-up).
        double t0 = now();
        NSString *err = nil;
        MWInk *ink = [MWInk readerAt:@(argv[1]) error:&err];
        if (!ink) { fprintf(stderr, "%s\n", err.UTF8String); return 1; }
        double loadMs = (now() - t0) * 1000;
        NSArray *first = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:@"synthetic/cases.json"]] options:0 error:nil];
        CGImageRef img = LXLoadImage([root stringByAppendingPathComponent:first[0][@"file"]]);
        t0 = now();
        LXRecognize(img, ink);
        double firstMs = (now() - t0) * 1000;
        t0 = now();
        LXRecognize(img, ink);
        double secondMs = (now() - t0) * 1000;
        CGImageRelease(img);
        out[@"coldStart"] = @{@"modelLoadMs": @(loadMs), @"firstRecognitionMs": @(firstMs), @"secondRecognitionMs": @(secondMs)};
        fprintf(stderr, "cold start: models %.0f ms, first read %.0f ms, second %.0f ms\n", loadMs, firstMs, secondMs);

        NSMutableDictionary *setsOut = [NSMutableDictionary dictionary];
        // Layout: idle ≥50 s | set 1 | set 2 | … | idle ≥50 s. Every boundary is a telemetry refresh.
        // Images are decoded inside the loop (so 700 photos never sit in memory at once): latency per
        // image excludes decoding, energy includes it.
        fprintf(stderr, "idle baseline…\n");
        Sample i0 = boundary(me);
        Sample a = idleUntil(me, 50);
        NSDictionary *idleBefore = window(i0, a);
        NSMutableArray *order = [NSMutableArray array];
        NSMutableDictionary *activeWindows = [NSMutableDictionary dictionary], *counts = [NSMutableDictionary dictionary];
        for (NSString *set in sets) {
            NSArray *cases = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:
                [root stringByAppendingFormat:@"/%@/cases.json", set]] options:0 error:nil];
            if (!cases.count) continue;
            [order addObject:set];
            NSMutableArray *rows = [NSMutableArray array];
            NSUInteger done = 0;
            double armed = -1;  // accumulator count seen once 45 s had passed
            for (NSUInteger k = 0;; k++) {
                if (k >= cases.count && now() - a.t >= 45) {
                    double acc, count;
                    telemetry(&acc, &count);
                    if (armed < 0) armed = count;
                    else if (count != armed) break;
                }
                NSDictionary *c = cases[k % cases.count];
                BOOL record = k < cases.count;
                CGImageRef im = LXLoadImage([root stringByAppendingPathComponent:c[@"file"]]);
                if (!im) { if (record) [rows addObject:@{@"file": c[@"file"], @"error": @"unreadable"}]; continue; }
                done++;
                double s0 = now();
                if ([c[@"mode"] isEqual:@"qr"]) {
                    NSArray *codes = LXBarcodes(im);
                    if (record) [rows addObject:@{@"file": c[@"file"], @"codes": codes, @"ms": @((now() - s0) * 1000)}];
                } else {
                    LXResult *r = LXRecognize(im, ink);
                    if (record)
                        [rows addObject:@{@"file": c[@"file"], @"output": r.latex ?: @"", @"ms": @((now() - s0) * 1000),
                                          @"visionMs": @(r.visionMs), @"inkMs": @(r.inkMs), @"inkReads": @(r.inkReads), @"inkKept": @(r.inkKept)}];
                }
                CGImageRelease(im);
            }
            Sample b = sample(me);
            activeWindows[set] = window(a, b);
            counts[set] = @[@(done), @(cases.count)];
            setsOut[set] = [@{@"cases": rows} mutableCopy];
            fprintf(stderr, "%-12s %lu reads in %.1f s\n", set.UTF8String, (unsigned long)done, b.t - a.t);
            a = b;
        }
        Sample i1 = idleUntil(me, 50);
        NSDictionary *idleAfter = window(a, i1);
        double idleGpuW = (num(idleBefore, @"gpuJ") + num(idleAfter, @"gpuJ")) / (num(idleBefore, @"seconds") + num(idleAfter, @"seconds"));
        double idleSysW = (num(idleBefore, @"systemW") + num(idleAfter, @"systemW")) / 2;
        out[@"idle"] = @{@"before": idleBefore, @"after": idleAfter, @"gpuW": @(idleGpuW), @"systemW": @(idleSysW)};
        for (NSString *set in order) {
            NSDictionary *active = activeWindows[set];
            double n = [counts[set][0] doubleValue], secs = num(active, @"seconds");
            NSDictionary *energy = @{
                @"reads": @(n), @"distinctImages": counts[set][1], @"activeSeconds": @(secs),
                @"processCpuW": @(num(active, @"processCpuJ") / secs),
                @"processCpuMJPerImage": @(num(active, @"processCpuJ") * 1000 / n),
                @"cpuCoresBusy": @(num(active, @"processCpuSeconds") / secs),
                @"addedGpuW": @(num(active, @"gpuJ") / secs - idleGpuW),
                @"addedGpuMJPerImage": @((num(active, @"gpuJ") - idleGpuW * secs) * 1000 / n),
                @"systemW": @(num(active, @"systemW")), @"idleSystemW": @(idleSysW),
                @"addedSystemW": @(num(active, @"systemW") - idleSysW),
                @"addedSystemMJPerImage": @((num(active, @"systemW") - idleSysW) * secs * 1000 / n),
                @"msPerRead": @(secs * 1000 / n), @"active": active};
            setsOut[set][@"energy"] = energy;
            fprintf(stderr, "%-12s %5.0f reads %6.1f s  CPU %.2f W (%.1f mJ/read, %.2f cores)  +GPU %.2f W  system %.1f W vs idle %.1f W (+%.0f mJ/read)\n",
                    set.UTF8String, n, secs, num(energy, @"processCpuW"), num(energy, @"processCpuMJPerImage"), num(energy, @"cpuCoresBusy"),
                    num(energy, @"addedGpuW"), num(energy, @"systemW"), idleSysW, num(energy, @"addedSystemMJPerImage"));
        }
        out[@"sets"] = setsOut;
        struct rusage_info_v6 ru;
        proc_pid_rusage(me, RUSAGE_INFO_V6, (rusage_info_t *)&ru);
        out[@"peakFootprintMB"] = @(ru.ri_lifetime_max_phys_footprint / 1048576.0);
        out[@"machine"] = @{@"os": NSProcessInfo.processInfo.operatingSystemVersionString, @"cores": @(NSProcessInfo.processInfo.activeProcessorCount), @"cpuTimeUnits": @"ns"};
        [[NSJSONSerialization dataWithJSONObject:clean(out) options:NSJSONWritingPrettyPrinted error:nil] writeToFile:@(argv[3]) atomically:YES];
    }
    return 0;
}
