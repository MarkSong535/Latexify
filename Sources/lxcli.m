// Command-line front end to the same recognizer the app uses, for testing on image files.
//   lxcli latex <models-dir> <image>...   one JSON object per image
//   lxcli qr <image>...
//   lxcli both <models-dir> <image>...    LaTeX with codes in place (the app's ⌘⌥⇧2)
//   lxcli row "<text>"                     text → LaTeX conversion only
//   lxcli ink <models-dir> <image>...     the MoE alone on each whole image (route, text, score)
// LX_NO_MOE=1 runs Vision alone (no handwriting model); LX_DEBUG=1 traces glyphs and MoE reads.
#import "LXRecognizer.h"
#include <unistd.h>

static FILE *results;

static void emit(NSDictionary *d) {
    NSData *j = [NSJSONSerialization dataWithJSONObject:d options:NSJSONWritingSortedKeys | NSJSONWritingWithoutEscapingSlashes error:nil];
    if (!j || fwrite(j.bytes, 1, j.length, results) != j.length ||
        fputc('\n', results) == EOF || fflush(results) == EOF) {
        fprintf(stderr, "lxcli: failed to write JSON result\n");
        exit(1);
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        LXOptionsFromEnvironment();  // LX_* design switches (defaults = the app)
        if (argc < 3) { fprintf(stderr, "usage: lxcli latex|both|ink <models> <image>... | qr <image>... | row <text>\n"); return 2; }
        NSString *mode = @(argv[1]);
        if ([mode isEqual:@"row"]) { puts(LXRowToLatex(@(argv[2]), nil, NULL).UTF8String); return 0; }
        // Reserve the original output pipe for JSON. Native libraries can print
        // diagnostics directly to fd 1, bypassing the CLI's logging conventions.
        int output = dup(STDOUT_FILENO);
        if (output < 0 || !(results = fdopen(output, "w")) || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            perror("lxcli: setting up JSON output");
            return 1;
        }
        MWInk *ink = nil;
        int first = 2;
        if ([mode isEqual:@"latex"] || [mode isEqual:@"both"] || [mode isEqual:@"ink"]) {
            NSString *err = nil;
            ink = [MWInk readerAt:@(argv[2]) error:&err];
            if (!ink) { fprintf(stderr, "MoE: %s\n", err.UTF8String); return 1; }
            first = 3;
            if (getenv("LX_NO_MOE")) ink = nil;  // ablation: Vision only
        }
        for (int i = first; i < argc; i++) @autoreleasepool {  // one pool per image, as each capture in the app
            NSString *path = @(argv[i]);
            CGImageRef image = LXLoadImage(path);
            if (!image) { emit(@{@"file": path, @"error": @"unreadable"}); continue; }
            if ([mode isEqual:@"ink"]) {
                size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
                uint8_t *gray = calloc(w * h, 1);
                CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
                CGContextRef ctx = CGBitmapContextCreate(gray, w, h, 8, w, cs, (CGBitmapInfo)kCGImageAlphaNone);
                CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
                double t0 = NSProcessInfo.processInfo.systemUptime;
                MWInkResult *r = [ink read:gray width:(int)w height:(int)h stride:(int)w];
                emit(@{@"file": path, @"route": r.route, @"text": r.text, @"score": @(r.score),
                       @"ms": @((NSProcessInfo.processInfo.systemUptime - t0) * 1000)});
                CGContextRelease(ctx); CGColorSpaceRelease(cs); free(gray);
            } else if ([mode isEqual:@"qr"]) {
                double t0 = NSProcessInfo.processInfo.systemUptime;
                NSArray *codes = LXBarcodes(image);
                emit(@{@"file": path, @"codes": codes, @"ms": @((NSProcessInfo.processInfo.systemUptime - t0) * 1000)});
            } else {
                NSArray *found = [mode isEqual:@"both"] ? LXFindCodes(image) : nil;
                LXResult *r = LXRecognizeWithCodes(image, ink, found);
                NSMutableArray *lines = [NSMutableArray array];
                for (LXLine *l in r.lines) {
                    NSMutableString *marks = [NSMutableString string];
                    for (NSNumber *m in l.marks) [marks appendString:m.intValue > 0 ? @"^" : m.intValue < 0 ? @"_" : @"."];
                    [lines addObject:@{@"text": l.text, @"source": l.source, @"confidence": @(l.confidence), @"marks": marks}];
                }
                emit(@{@"file": path, @"latex": r.latex, @"lines": lines, @"visionMs": @(r.visionMs), @"inkMs": @(r.inkMs),
                       @"inkReads": @(r.inkReads), @"inkKept": @(r.inkKept), @"ms": @(r.totalMs)});
            }
            CGImageRelease(image);
        }
    }
    return 0;
}
