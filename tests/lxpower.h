// Energy sampling shared by lxbench and lxvariants (see lxbench.m for the sources and their limits).
#pragma once
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <libproc.h>
#include <sys/resource.h>
#include <mach/mach_time.h>
#import "LXRecognizer.h"

extern NSDictionary *IOReportCopyChannelsInGroup(NSString *, NSString *, uint64_t, uint64_t, uint64_t);
extern void *IOReportCreateSubscription(void *, NSMutableDictionary *, NSMutableDictionary **, uint64_t, void *);
extern NSDictionary *IOReportCreateSamples(void *, NSMutableDictionary *, void *);
extern NSDictionary *IOReportCreateSamplesDelta(NSDictionary *, NSDictionary *, void *);
extern NSString *IOReportChannelGetChannelName(id);
extern int64_t IOReportSimpleGetIntegerValue(id, int);

static double now(void) { return NSProcessInfo.processInfo.systemUptime; }

typedef struct {
    double t;
    uint64_t cpuNJ, cpuNs, instructions;  // process
    NSDictionary *gpu;                    // IOReport sample
    double sysAcc, sysCount;              // battery telemetry accumulators
} Sample;

static void *gSub;
static NSMutableDictionary *gSubbed;

static void telemetry(double *acc, double *count) {
    *acc = *count = 0;
    io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSmartBattery"));
    if (!s) return;
    CFTypeRef p = IORegistryEntryCreateCFProperty(s, CFSTR("PowerTelemetryData"), kCFAllocatorDefault, 0);
    IOObjectRelease(s);
    NSDictionary *d = CFBridgingRelease(p);
    *acc = [d[@"AccumulatedSystemLoad"] doubleValue];
    *count = [d[@"SystemLoadAccumulatorCount"] doubleValue];
}

static Sample sample(pid_t pid) {
    Sample s = {.t = now()};
    struct rusage_info_v6 ru;
    if (!proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&ru)) {
        s.cpuNJ = ru.ri_energy_nj; static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);  // rusage CPU times are Mach ticks
        s.cpuNs = (double)(ru.ri_user_time + ru.ri_system_time) * tb.numer / tb.denom; s.instructions = ru.ri_instructions;
    }
    if (!gSub) {
        NSMutableDictionary *subbed = nil;
        NSMutableDictionary *ch = [IOReportCopyChannelsInGroup(@"Energy Model", nil, 0, 0, 0) mutableCopy];
        if (ch) gSub = IOReportCreateSubscription(NULL, ch, &subbed, 0, NULL);
        gSubbed = subbed;
    }
    if (gSub) s.gpu = IOReportCreateSamples(gSub, gSubbed, NULL);
    telemetry(&s.sysAcc, &s.sysCount);
    return s;
}

static double gpuJ(Sample a, Sample b) {
    if (!a.gpu || !b.gpu) return NAN;
    NSDictionary *d = IOReportCreateSamplesDelta(a.gpu, b.gpu, NULL);
    for (id c in d[@"IOReportChannels"])
        if ([IOReportChannelGetChannelName(c) isEqualToString:@"GPU Energy"]) return IOReportSimpleGetIntegerValue(c, 0) / 1e9;
    return NAN;
}

static double sysW(Sample a, Sample b) {  // average whole-system power between two samples, W
    double n = b.sysCount - a.sysCount;
    return n > 0 ? (b.sysAcc - a.sysAcc) / n / 1000.0 : NAN;
}

static NSDictionary *window(Sample a, Sample b) {
    double dt = b.t - a.t;
    return @{@"seconds": @(dt), @"processCpuJ": @((b.cpuNJ - a.cpuNJ) / 1e9), @"processCpuSeconds": @((b.cpuNs - a.cpuNs) / 1e9),
             @"instructions": @(b.instructions - a.instructions), @"gpuJ": @(gpuJ(a, b)), @"systemW": @(sysW(a, b))};
}

static double num(NSDictionary *d, NSString *k) { return [d[k] doubleValue]; }

// The battery telemetry refreshes irregularly (seen: 4 s, then 60 s apart), adding ~1 sub-sample per
// second each time, so
// every window starts and ends on a refresh: poll until the accumulator count moves.
static Sample boundary(pid_t pid) {
    double acc, count, acc0, count0;
    telemetry(&acc0, &count0);
    for (double t = now(); now() - t < 150;) {
        [NSThread sleepForTimeInterval:.1];
        telemetry(&acc, &count);
        if (count != count0) break;
    }
    return sample(pid);
}

static Sample idleUntil(pid_t pid, double seconds) {
    double t = now();
    [NSThread sleepForTimeInterval:seconds];
    (void)t;
    return boundary(pid);
}

static id clean(id v) {  // NaN is not JSON
    if ([v isKindOfClass:NSNumber.class] && isnan([v doubleValue])) return NSNull.null;
    if ([v isKindOfClass:NSDictionary.class]) {
        NSMutableDictionary *m = [NSMutableDictionary dictionary];
        for (id k in v) m[k] = clean(v[k]);
        return m;
    }
    if ([v isKindOfClass:NSArray.class]) {
        NSMutableArray *m = [NSMutableArray array];
        for (id x in v) [m addObject:clean(x)];
        return m;
    }
    return v;
}

