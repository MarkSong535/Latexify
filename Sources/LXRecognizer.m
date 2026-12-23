// Region → LaTeX. Vision reads printed text and finds text regions; regions Vision can't read
// confidently go to Muly's handwriting/equation MoE (ink_moe.m), with the same gating as
// src-tauri/src/screen_watch.m recognize(): score >= 0.8, no bare numbers, and a weak Vision
// line is replaced only when every word in it reads well. Lines are then put in reading order
// and printed math is turned into LaTeX from Vision's text plus character-box geometry
// (raised small glyphs become ^{…}, lowered ones _{…}).
#import "LXRecognizer.h"
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>
#import <CoreImage/CoreImage.h>
#include <wctype.h>

static double now(void) { return NSProcessInfo.processInfo.systemUptime; }

LXOptions LXDefaultOptions(void) {
    return (LXOptions){.upscaleSide = 0, .fast = NO, .visionDevice = LXDeviceDefault, .moe = YES, .secondOpinion = YES,
                       .scriptReads = YES, .codeUpscaleSide = 0, .codeRetries = YES};
}
// Upscaling is off: on the benchmark mix it read worse (72/600 exact at 400 px vs 104/600 native)
// and cost ~5× the CPU energy; Retina captures already arrive at 2×.
LXOptions LXOpts = {.upscaleSide = 0, .moe = YES, .secondOpinion = YES, .scriptReads = YES, .codeUpscaleSide = 0, .codeRetries = YES};
void LXOptionsFromEnvironment(void) {
    LXOpts = LXDefaultOptions();
    const char *v;
    if ((v = getenv("LX_UPSCALE"))) LXOpts.upscaleSide = atoi(v);
    if ((v = getenv("LX_FAST"))) LXOpts.fast = atoi(v) != 0;
    if ((v = getenv("LX_VISION_DEVICE"))) LXOpts.visionDevice = !strcmp(v, "cpu") ? LXDeviceCPU : !strcmp(v, "gpu") ? LXDeviceGPU : !strcmp(v, "ane") ? LXDeviceNeuralEngine : LXDeviceDefault;
    if (getenv("LX_NO_MOE")) LXOpts.moe = NO;
    if ((v = getenv("LX_SECOND_OPINION"))) LXOpts.secondOpinion = atoi(v) != 0;
    if ((v = getenv("LX_SCRIPT_READS"))) LXOpts.scriptReads = atoi(v) != 0;
    if ((v = getenv("LX_CODE_UPSCALE"))) LXOpts.codeUpscaleSide = atoi(v);
    if ((v = getenv("LX_CODE_RETRIES"))) LXOpts.codeRetries = atoi(v) != 0;
    if ((v = getenv("LX_MOE_UNITS")))
        MWInkComputeUnits = !strcmp(v, "cpu") ? MLComputeUnitsCPUOnly : !strcmp(v, "cpugpu") ? MLComputeUnitsCPUAndGPU
                          : !strcmp(v, "cpune") ? MLComputeUnitsCPUAndNeuralEngine : MLComputeUnitsAll;
}

// Vision text request with the chosen level and compute device (macOS 14+ compute-stage API).
static VNRecognizeTextRequest *textRequest(void) {
    VNRecognizeTextRequest *r = [VNRecognizeTextRequest new];
    r.recognitionLevel = LXOpts.fast ? VNRequestTextRecognitionLevelFast : VNRequestTextRecognitionLevelAccurate;
    r.usesLanguageCorrection = NO;
    r.recognitionLanguages = @[@"en-US"];
    r.automaticallyDetectsLanguage = NO;
    if (LXOpts.visionDevice != LXDeviceDefault) {
        NSDictionary<VNComputeStage, NSArray<id<MLComputeDeviceProtocol>> *> *stages = [r supportedComputeStageDevicesAndReturnError:nil];
        for (VNComputeStage stage in stages)
            for (id<MLComputeDeviceProtocol> d in stages[stage]) {
                BOOL want = LXOpts.visionDevice == LXDeviceCPU ? [(id)d isKindOfClass:MLCPUComputeDevice.class]
                          : LXOpts.visionDevice == LXDeviceGPU ? [(id)d isKindOfClass:MLGPUComputeDevice.class]
                          : [(id)d isKindOfClass:MLNeuralEngineComputeDevice.class];
                if (want) { [r setComputeDevice:d forComputeStage:stage]; break; }
            }
    }
    return r;
}

@implementation LXLine
@end
@implementation LXResult
@end
@implementation LXCode
@end

CGImageRef LXLoadImage(NSString *path) {
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], NULL);
    if (!src) return NULL;
    CGImageRef image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    return image;
}

#pragma mark - Working image

// Small captures are scaled up (Vision and the text detector miss short text) and every capture
// gets a margin in its own border colour, because a tight crop clips Vision's line boxes.
static CGImageRef prepare(CGImageRef image, int pad, int side, double *scaleOut) {
    size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    double s = side > 0 ? fmin(4.0, fmax(1.0, side / (double)MIN(w, h))) : 1;
    while (w * s * h * s > 16e6 && s > 1) s = fmax(1, s / 1.5);
    size_t nw = (size_t)round(w * s) + 2 * pad, nh = (size_t)round(h * s) + 2 * pad;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    // Border colour: mean of the outermost pixels.
    uint8_t *px = calloc(w * h, 4);
    CGContextRef probe = CGBitmapContextCreate(px, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGContextDrawImage(probe, CGRectMake(0, 0, w, h), image);
    double sum[3] = {0}; size_t n = 0;
    for (size_t y = 0; y < h; y++) for (size_t x = 0; x < w; x++) {
        if (y && y + 1 < h && x && x + 1 < w) continue;
        for (int c = 0; c < 3; c++) sum[c] += px[(y * w + x) * 4 + c];
        n++;
    }
    CGContextRelease(probe); free(px);
    CGContextRef ctx = CGBitmapContextCreate(NULL, nw, nh, 8, 0, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(cs);
    CGContextSetRGBFillColor(ctx, sum[0] / n / 255, sum[1] / n / 255, sum[2] / n / 255, 1);
    CGContextFillRect(ctx, CGRectMake(0, 0, nw, nh));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(pad, pad, nw - 2 * pad, nh - 2 * pad), image);
    CGImageRef out = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    *scaleOut = s;
    return out;
}

static void otsuBiased(uint8_t *g, size_t n, double bias);
static void otsu(uint8_t *g, size_t n) { otsuBiased(g, n, 0); }  // the binarisation Muly applies before the MoE

// bias > 0 moves the threshold toward the background, so thin anti-aliased strokes stay connected.
static void otsuBiased(uint8_t *g, size_t n, double bias) {
    double hist[256] = {0}, sum = 0, sumB = 0, wB = 0, best = -1;
    for (size_t i = 0; i < n; i++) hist[g[i]]++;
    for (int i = 0; i < 256; i++) sum += i * hist[i];
    int threshold = 127;
    for (int t = 0; t < 256; t++) {
        wB += hist[t];
        if (!wB) continue;
        double wF = n - wB;
        if (!wF) break;
        sumB += t * hist[t];
        double mB = sumB / wB, mF = (sum - sumB) / wF, between = wB * wF * (mB - mF) * (mB - mF);
        if (between > best) { best = between; threshold = t; }
    }
    BOOL darkInk = (sum / n) > threshold;  // light background: ink is the dark side
    double t = darkInk ? threshold + bias * (255 - threshold) : threshold - bias * threshold;
    for (size_t i = 0; i < n; i++) g[i] = (g[i] > t) == darkInk ? 0 : 255;
}

#pragma mark - Script marks from character boxes

static int median(NSMutableArray<NSNumber *> *a) {
    if (!a.count) return 0;
    [a sortUsingSelector:@selector(compare:)];
    return a[a.count / 2].intValue;
}

static BOOL isDescender(unichar c) { return c == 'g' || c == 'j' || c == 'p' || c == 'q' || c == 'y' || c == ','; }

// Vision reports one box per word, even for single characters, so glyph geometry comes from
// connected components of the binarised line. The line's baseline is the bottom most glyphs share;
// a glyph well above it is a superscript, one well below it (and not a descender) a subscript.
static NSArray<NSValue *> *glyphsIn(const uint8_t *gray, size_t iw, size_t ih, CGRect line) {
    CGRect area = CGRectIntegral(CGRectIntersection(CGRectMake(line.origin.x - 2, line.origin.y - line.size.height * .35,
                                                               line.size.width + 4, line.size.height * 1.6), CGRectMake(0, 0, iw, ih)));
    int w = area.size.width, h = area.size.height, ox = area.origin.x, oy = area.origin.y;
    if (w < 4 || h < 4 || (long)w * h > 8000000) return @[];
    uint8_t *b = malloc((size_t)w * h);
    for (int y = 0; y < h; y++) memcpy(b + (size_t)y * w, gray + (size_t)(oy + y) * iw + ox, w);
    otsuBiased(b, (size_t)w * h, .2);
    int *stack = malloc(sizeof(int) * w * h);
    NSMutableArray<NSValue *> *found = [NSMutableArray array];
    double minArea = MAX(3, line.size.height * line.size.height * .002);
    for (int start = 0; start < w * h; start++) {
        if (b[start] != 255) continue;
        int top = 0, x0 = w, y0 = h, x1 = -1, y1 = -1, n = 0;
        stack[top++] = start; b[start] = 1;
        while (top) {
            int p = stack[--top], x = p % w, y = p / w;
            n++; x0 = MIN(x0, x); x1 = MAX(x1, x); y0 = MIN(y0, y); y1 = MAX(y1, y);
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx, ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                int q = ny * w + nx;
                if (b[q] == 255) { b[q] = 1; stack[top++] = q; }
            }
        }
        if (n < minArea) continue;
        if ((y0 == 0 || y1 == h - 1) && (y1 - y0) < h - 2) continue;  // a neighbouring line poking in
        [found addObject:[NSValue valueWithRect:NSMakeRect(ox + x0, oy + y0, x1 - x0 + 1, y1 - y0 + 1)]];
    }
    free(stack); free(b);
    // Parts of one glyph stacked vertically (i, j, =, ÷, ≤) merge into one.
    NSMutableArray<NSValue *> *g = [[found sortedArrayUsingComparator:^NSComparisonResult(NSValue *a, NSValue *c) {
        return [@(a.rectValue.origin.x) compare:@(c.rectValue.origin.x)]; }] mutableCopy];
    for (NSUInteger i = 0; i + 1 < g.count;) {
        CGRect a = g[i].rectValue, c = g[i + 1].rectValue;
        CGFloat overlap = MIN(CGRectGetMaxX(a), CGRectGetMaxX(c)) - MAX(a.origin.x, c.origin.x);
        if (overlap > .5 * MIN(a.size.width, c.size.width)) { g[i] = [NSValue valueWithRect:CGRectUnion(a, c)]; [g removeObjectAtIndex:i + 1]; }
        else i++;
    }
    return g;
}

// Vision, even restricted to English, sometimes emits Cyrillic look-alikes for italic math
// letters (т for an italic m). Same length in and out, so script marks stay aligned.
static NSString *deconfuse(NSString *s) {
    static NSString *from = @"аеорсухіѕтмнкАВЕКМНОРСТХЗз", *to = @"aeopcyxismmHkABEKMHOPCTX33";
    NSMutableString *out = [s mutableCopy];
    for (NSUInteger i = 0; i < out.length; i++) {
        NSRange r = [from rangeOfString:[out substringWithRange:NSMakeRange(i, 1)]];
        if (r.location != NSNotFound) [out replaceCharactersInRange:NSMakeRange(i, 1) withString:[to substringWithRange:r]];
    }
    return out;
}

// How far glyph bottoms stray from a shared baseline, relative to glyph height. Type sits on one
// baseline (≈0); handwriting wanders. Operators and scripts (short glyphs) are left out.
static double baselineSpread(const uint8_t *gray, size_t iw, size_t ih, CGRect box) {
    NSArray<NSValue *> *g = glyphsIn(gray, iw, ih, box);
    NSMutableArray *hs = [NSMutableArray array];
    for (NSValue *v in g) [hs addObject:@((int)v.rectValue.size.height)];
    double mh = median(hs);
    NSMutableArray *bottoms = [NSMutableArray array];
    for (NSValue *v in g) if (v.rectValue.size.height >= .75 * mh) [bottoms addObject:@((int)CGRectGetMaxY(v.rectValue))];
    if (bottoms.count < 3 || mh < 4) return -1;
    double b = median([bottoms mutableCopy]);
    NSMutableArray *dev = [NSMutableArray array];
    for (NSNumber *x in bottoms) [dev addObject:@((int)round(fabs(x.doubleValue - b) * 100 / mh))];
    // Mean of the deviations (in % of glyph height), so one stray glyph still counts.
    double sum = 0;
    for (NSNumber *x in dev) sum += x.doubleValue;
    return sum / dev.count / 100.0;
}

static NSString *stripMath(NSString *s) {  // "$73x^{3}=79$" → "73x3=79"
    NSMutableString *m = [[s lowercaseString] mutableCopy];
    for (NSString *x in @[@"$", @"^", @"{", @"}", @" ", @"\\[", @"\\]"]) [m replaceOccurrencesOfString:x withString:@"" options:0 range:NSMakeRange(0, m.length)];
    return m;
}

static MWInkResult *readCrop(MWInk *ink, const uint8_t *gray, size_t iw, size_t ih, CGRect box);
// An isolated superscript glyph: Vision on an enlarged, padded crop, then the MoE as fallback.
// Returns "" unless the reading is an exponent-like string.
static NSString *readScript(MWInk *ink, const uint8_t *gray, size_t iw, size_t ih, CGRect box) {
    if (!LXOpts.scriptReads) return @"";
    CGRect crop = CGRectIntegral(CGRectIntersection(CGRectInset(box, -2, -2), CGRectMake(0, 0, iw, ih)));
    int cw = crop.size.width, ch = crop.size.height;
    if (cw < 2 || ch < 2) return @"";
    double k = 64.0 / ch;
    int W = (int)(cw * k) + 64, H = 64 + 64;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    uint8_t *piece = malloc((size_t)cw * ch);
    for (int y = 0; y < ch; y++) memcpy(piece + y * cw, gray + ((size_t)crop.origin.y + y) * iw + (size_t)crop.origin.x, cw);
    CGContextRef src = CGBitmapContextCreate(piece, cw, ch, 8, cw, cs, (CGBitmapInfo)kCGImageAlphaNone);
    CGImageRef pi = CGBitmapContextCreateImage(src);
    CGContextRef dst = CGBitmapContextCreate(NULL, W, H, 8, 0, cs, (CGBitmapInfo)kCGImageAlphaNone);
    CGContextSetGrayFillColor(dst, piece[0] / 255.0, 1);  // the corner is background
    CGContextFillRect(dst, CGRectMake(0, 0, W, H));
    CGContextSetInterpolationQuality(dst, kCGInterpolationHigh);
    CGContextDrawImage(dst, CGRectMake(32, 32, W - 64, 64), pi);
    CGImageRef big = CGBitmapContextCreateImage(dst);
    VNRecognizeTextRequest *r = textRequest();
    r.minimumTextHeight = 0;
    [[[VNImageRequestHandler alloc] initWithCGImage:big options:@{}] performRequests:@[r] error:nil];
    NSString *v = [[r.results.firstObject topCandidates:1].firstObject string] ?: @"";
    CGImageRelease(big); CGImageRelease(pi); CGContextRelease(dst); CGContextRelease(src); CGColorSpaceRelease(cs); free(piece);
    NSCharacterSet *bad = [NSCharacterSet characterSetWithCharactersInString:@"0123456789nikxyzt"].invertedSet;
    v = [v stringByReplacingOccurrencesOfString:@" " withString:@""];
    if (getenv("LX_DEBUG")) fprintf(stderr, "  script glyph: vision '%s'\n", v.UTF8String);
    if (v.length && v.length <= 3 && [v rangeOfCharacterFromSet:bad].location == NSNotFound) return v;
    MWInkResult *m = readCrop(ink, gray, iw, ih, box);
    NSString *s = m.score >= .8 ? stripMath(m.text) : @"";
    if (getenv("LX_DEBUG")) fprintf(stderr, "  script glyph: MoE '%s' %.2f\n", m.text.UTF8String, m.score);
    return s.length && s.length <= 3 && [s rangeOfCharacterFromSet:bad].location == NSNotFound ? s : @"";
}

static NSUInteger editDistance(NSString *a, NSString *b) {
    NSUInteger n = b.length, row[n + 1];
    for (NSUInteger j = 0; j <= n; j++) row[j] = j;
    for (NSUInteger i = 1; i <= a.length; i++) {
        NSUInteger prev = row[0]; row[0] = i;
        for (NSUInteger j = 1; j <= n; j++) {
            NSUInteger cur = row[j];
            row[j] = MIN(MIN(row[j] + 1, row[j - 1] + 1), prev + ([a characterAtIndex:i - 1] != [b characterAtIndex:j - 1]));
            prev = cur;
        }
    }
    return row[n];
}

static MWInkResult *readCrop(MWInk *ink, const uint8_t *gray, size_t iw, size_t ih, CGRect box) {
    CGRect crop = CGRectIntegral(CGRectIntersection(CGRectInset(box, -4, -4), CGRectMake(0, 0, iw, ih)));
    int cw = crop.size.width, ch = crop.size.height;
    if (!ink || cw < 4 || ch < 4) return nil;
    uint8_t *piece = malloc((size_t)cw * ch);
    for (int y = 0; y < ch; y++) memcpy(piece + y * cw, gray + ((size_t)crop.origin.y + y) * iw + (size_t)crop.origin.x, cw);
    otsu(piece, (size_t)cw * ch);
    MWInkResult *r = [ink read:piece width:cw height:ch stride:cw];
    free(piece);
    return r;
}

// Sets line.text (possibly with superscripts Vision skipped, read by the MoE) and line.marks.
static void scriptMarks(VNRecognizedText *best, LXLine *line, const uint8_t *gray, size_t iw, size_t ih,
                        CGRect (^toPixels)(CGRect), MWInk *ink) {
    NSString *text = best.string;
    NSArray<NSValue *> *glyphs = glyphsIn(gray, iw, ih, line.box);
    NSMutableString *outText = [NSMutableString string];
    NSMutableArray<NSNumber *> *marks = [NSMutableArray array];
    line.text = text;
    line.marks = nil;
    if (glyphs.count < 2) return;
    NSUInteger n = glyphs.count;
    double hs[n], bs[n];
    for (NSUInteger i = 0; i < n; i++) { hs[i] = glyphs[i].rectValue.size.height; bs[i] = CGRectGetMaxY(glyphs[i].rectValue); }
    NSMutableArray *hsorted = [NSMutableArray array];
    for (NSUInteger i = 0; i < n; i++) [hsorted addObject:@((int)hs[i])];
    double mh = MAX(2, median(hsorted));
    double bestScore = -1, baseline = 0;
    for (NSUInteger i = 0; i < n; i++) {
        double score = 0;
        for (NSUInteger j = 0; j < n; j++)
            if (fabs(bs[j] - bs[i]) <= .12 * mh) score += MIN(hs[j], 1.5 * mh) * (j == 0 ? 1.5 : 1);
        if (score > bestScore) { bestScore = score; baseline = bs[i]; }
    }
    NSMutableArray *clusterH = [NSMutableArray array];
    for (NSUInteger i = 0; i < n; i++) if (fabs(bs[i] - baseline) <= .12 * mh) [clusterH addObject:@((int)hs[i])];
    double R = MAX(2, median(clusterH));
    int kind[n];  // 1 raised, -1 lowered, 0 on the baseline
    for (NSUInteger i = 0; i < n; i++) {
        CGRect g = glyphs[i].rectValue;
        kind[i] = 0;
        if (i == 0) continue;
        if (bs[i] < baseline - .3 * R && g.size.height < 1.15 * R) kind[i] = 1;
        else if (bs[i] > baseline + .2 * R && g.origin.y > baseline - .8 * R && g.size.height < .9 * R) kind[i] = -1;
    }
    if (getenv("LX_DEBUG")) {
        fprintf(stderr, "line '%s' baseline %.0f R %.0f:", text.UTF8String, baseline, R);
        for (NSUInteger i = 0; i < n; i++) fprintf(stderr, " %.0f+%.0f%s", glyphs[i].rectValue.origin.x, hs[i], kind[i] > 0 ? "^" : kind[i] < 0 ? "_" : "");
        fprintf(stderr, "\n");
    }
    // Walk Vision's words; each word's glyphs are those centred inside its box.
    NSUInteger i = 0;
    while (i < text.length) {
        unichar c = [text characterAtIndex:i];
        if (iswspace(c)) { [outText appendFormat:@"%C", c]; [marks addObject:@0]; i++; continue; }
        NSUInteger j = i;
        while (j < text.length && !iswspace([text characterAtIndex:j])) j++;
        NSRange word = NSMakeRange(i, j - i);
        NSString *token = [text substringWithRange:word];
        NSUInteger base = marks.count;
        [outText appendString:token];
        for (NSUInteger k = 0; k < word.length; k++) [marks addObject:@0];
        i = j;
        VNRectangleObservation *wr = [best boundingBoxForRange:word error:nil];
        if (!wr) continue;
        CGRect wb = toPixels(wr.boundingBox);
        NSMutableArray<NSNumber *> *mine = [NSMutableArray array];
        for (NSUInteger g = 0; g < n; g++) {
            CGFloat cx = CGRectGetMidX(glyphs[g].rectValue);
            if (cx >= wb.origin.x - 2 && cx <= CGRectGetMaxX(wb) + 2) [mine addObject:@(g)];
        }
        // Sentence punctuation at the end of the word is not part of the math.
        NSUInteger len = word.length;
        while (len > 1 && [@".,;:" containsString:[token substringWithRange:NSMakeRange(len - 1, 1)]]) {
            len--;
            if (mine.count && glyphs[mine.lastObject.intValue].rectValue.size.height < .6 * R && kind[mine.lastObject.intValue] != 1)
                [mine removeLastObject];
        }
        NSUInteger m = mine.count;
        if (!m || !len) continue;
        if (m == len) {
            for (NSUInteger k = 1; k < len; k++) {
                unichar ch = [token characterAtIndex:k];
                int kd = kind[mine[k].intValue];
                if (kd == 1 && [@"'’`*°" containsString:[NSString stringWithCharacters:&ch length:1]]) {
                    // A raised 3 is often read as an apostrophe: let the MoE read that glyph.
                    NSString *d = readScript(ink, gray, iw, ih, glyphs[mine[k].intValue].rectValue);
                    if (d.length == 1 && iswdigit([d characterAtIndex:0])) {
                        [outText replaceCharactersInRange:NSMakeRange(base + k, 1) withString:d];
                        marks[base + k] = @1;
                    }
                    continue;
                }
                if (kd && iswalnum(ch) && !(kd < 0 && isDescender(ch))) marks[base + k] = @(kd);
            }
            continue;
        }
        NSUInteger raisedTail = 0;
        while (raisedTail < m - 1 && kind[mine[m - 1 - raisedTail].intValue] == 1) raisedTail++;
        if (!raisedTail) continue;
        // Glyph and character counts disagree (merged or split glyphs, or a superscript Vision
        // skipped). The MoE reads the raised glyphs to tell "x2" (read) from "x" (dropped).
        CGRect u = CGRectNull;
        for (NSUInteger k = m - raisedTail; k < m; k++) u = CGRectUnion(u, glyphs[mine[k].intValue].rectValue);
        NSString *s = readScript(ink, gray, iw, ih, u);
        if (s.length > raisedTail + 1) s = @"";
        NSString *core = [token substringToIndex:len];
        NSUInteger tail = 0;
        if (s.length && [core.lowercaseString hasSuffix:s] && s.length < len) tail = s.length;
        else if (s.length && m - raisedTail == len) {
            // Vision dropped it: insert the MoE's reading as a superscript after the core.
            NSUInteger at = base + len;
            [outText insertString:s atIndex:at];
            for (NSUInteger k = 0; k < s.length; k++) [marks insertObject:@1 atIndex:at];
            continue;
        } else if (len >= 2 && iswdigit([core characterAtIndex:len - 1])) {
            while (tail < MIN(raisedTail, len - 1) && iswdigit([core characterAtIndex:len - 1 - tail])) tail++;
        }
        for (NSUInteger k = len - tail; k < len; k++) marks[base + k] = @1;
    }
    line.text = outText;
    line.marks = marks;
}

#pragma mark - Text → LaTeX

static NSDictionary<NSString *, NSString *> *symbolTable(void) {
    static NSDictionary *t;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSMutableDictionary *m = [@{
            @"×": @"\\times", @"÷": @"\\div", @"·": @"\\cdot", @"⋅": @"\\cdot", @"•": @"\\cdot", @"±": @"\\pm", @"∓": @"\\mp",
            @"≤": @"\\leq", @"≥": @"\\geq", @"≠": @"\\neq", @"≈": @"\\approx", @"≡": @"\\equiv", @"∼": @"\\sim",
            @"∝": @"\\propto", @"∞": @"\\infty", @"∑": @"\\sum", @"Σ": @"\\Sigma", @"∏": @"\\prod", @"∫": @"\\int",
            @"∮": @"\\oint", @"√": @"\\sqrt", @"∂": @"\\partial", @"∇": @"\\nabla", @"∆": @"\\Delta", @"→": @"\\to",
            @"←": @"\\leftarrow", @"↔": @"\\leftrightarrow", @"⇒": @"\\Rightarrow", @"⇐": @"\\Leftarrow",
            @"⇔": @"\\Leftrightarrow", @"∈": @"\\in", @"∉": @"\\notin", @"∋": @"\\ni", @"⊂": @"\\subset",
            @"⊃": @"\\supset", @"⊆": @"\\subseteq", @"⊇": @"\\supseteq", @"∪": @"\\cup", @"∩": @"\\cap",
            @"∀": @"\\forall", @"∃": @"\\exists", @"∅": @"\\emptyset", @"−": @"-", @"–": @"-", @"∗": @"*",
            @"′": @"'", @"…": @"\\ldots", @"⋯": @"\\cdots", @"ℝ": @"\\mathbb{R}", @"ℕ": @"\\mathbb{N}",
            @"ℤ": @"\\mathbb{Z}", @"ℚ": @"\\mathbb{Q}", @"ℂ": @"\\mathbb{C}", @"°": @"^{\\circ}", @"ħ": @"\\hbar",
            @"{": @"\\{", @"}": @"\\}", @"%": @"\\%", @"#": @"\\#", @"&": @"\\&",
        } mutableCopy];
        NSArray *greek = @[@"alpha", @"beta", @"gamma", @"delta", @"epsilon", @"zeta", @"eta", @"theta", @"iota", @"kappa",
                           @"lambda", @"mu", @"nu", @"xi", @"omicron", @"pi", @"rho", @"varsigma", @"sigma", @"tau",
                           @"upsilon", @"phi", @"chi", @"psi", @"omega"];
        for (NSUInteger i = 0; i < greek.count; i++) {
            NSString *lower = [NSString stringWithFormat:@"%C", (unichar)(0x03B1 + i)];
            m[lower] = [@"\\" stringByAppendingString:greek[i]];
            NSString *name = greek[i];
            if ([name isEqual:@"varsigma"]) continue;
            NSString *upper = [NSString stringWithFormat:@"%C", (unichar)(0x0391 + i)];
            // Capitals that look like Latin letters have no LaTeX command of their own.
            if ([@"Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega" containsString:name.capitalizedString])
                m[upper] = [@"\\" stringByAppendingString:name.capitalizedString];
        }
        m[@"ϕ"] = @"\\phi"; m[@"φ"] = @"\\varphi"; m[@"ϵ"] = @"\\epsilon"; m[@"ε"] = @"\\varepsilon"; m[@"ϑ"] = @"\\vartheta";
        m[@"µ"] = @"\\mu"; m[@"Ω"] = @"\\Omega";
        t = m;
    });
    return t;
}

// Unicode super/subscripts → (mark, base character).
static BOOL unicodeScript(unichar c, int *mark, unichar *base) {
    static NSString *sup = @"⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", *supBase = @"0123456789+-=()ni";
    static NSString *sub = @"₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₙᵢⱼₖₘₜ", *subBase = @"0123456789+-=()aeoxnijkmt";
    NSRange r = [sup rangeOfString:[NSString stringWithCharacters:&c length:1]];
    if (r.location != NSNotFound) { *mark = 1; *base = [supBase characterAtIndex:r.location]; return YES; }
    r = [sub rangeOfString:[NSString stringWithCharacters:&c length:1]];
    if (r.location != NSNotFound) { *mark = -1; *base = [subBase characterAtIndex:r.location]; return YES; }
    return NO;
}

static NSString *mathBody(NSString *s) {
    static NSRegularExpression *fn;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        fn = [NSRegularExpression regularExpressionWithPattern:
              @"(?<![A-Za-z\\\\])(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|cot|sec|csc|log|ln|exp|lim|max|min|det|gcd)(?![a-z])"
                                                       options:0 error:nil];
    });
    NSDictionary *table = symbolTable();
    NSMutableString *out = [NSMutableString string];
    for (NSUInteger i = 0; i < s.length; i++) {
        NSString *c = [s substringWithRange:NSMakeRange(i, 1)];
        NSString *m = table[c];
        if (m) {
            [out appendString:m];
            // \alpha x, not \alphax
            if ([m hasPrefix:@"\\"] && iswalpha([m characterAtIndex:m.length - 1]) && i + 1 < s.length && iswalpha([s characterAtIndex:i + 1]))
                [out appendString:@" "];
        } else [out appendString:c];
    }
    return [fn stringByReplacingMatchesInString:out options:0 range:NSMakeRange(0, out.length) withTemplate:@"\\\\$1"];
}

// One math token (chars with marks) → LaTeX: runs of raised/lowered characters become ^{…}/_{…}.
static NSString *mathToken(NSString *text, NSArray<NSNumber *> *marks) {
    if (text.length > 1 && [text hasPrefix:@"$"] && [text hasSuffix:@"$"])  // the MoE already wrote LaTeX
        return [text substringWithRange:NSMakeRange(1, text.length - 2)];
    NSMutableString *out = [NSMutableString string], *run = [NSMutableString string];
    __block int runMark = 0;
    void (^flush)(void) = ^{
        if (!run.length) return;
        NSString *body = mathBody(run);
        if (runMark) [out appendFormat:@"%@{%@}", runMark > 0 ? @"^" : @"_", body];
        else [out appendString:body];
        [run setString:@""];
    };
    for (NSUInteger i = 0; i < text.length; i++) {
        unichar c = [text characterAtIndex:i], base = c;
        int mark = marks ? marks[i].intValue : 0;
        int um;
        if (unicodeScript(c, &um, &base)) mark = um;
        if (c == '^' || c == '_') { flush(); runMark = 0; [out appendFormat:@"%C", c]; continue; }  // already LaTeX-ish
        if (mark != runMark) { flush(); runMark = mark; }
        [run appendFormat:@"%C", base];
    }
    flush();
    return out;
}

static NSString *escapeText(NSString *s) {
    NSMutableString *out = [NSMutableString string];
    for (NSUInteger i = 0; i < s.length; i++) {
        unichar c = [s characterAtIndex:i];
        switch (c) {
            case '\\': [out appendString:@"\\textbackslash{}"]; break;
            case '~': [out appendString:@"\\textasciitilde{}"]; break;
            case '^': [out appendString:@"\\textasciicircum{}"]; break;
            case '&': case '%': case '$': case '#': case '_': case '{': case '}': [out appendFormat:@"\\%C", c]; break;
            default: [out appendFormat:@"%C", c];
        }
    }
    return out;
}

typedef enum { kText, kWeak, kStrong } LXKind;

static LXKind classify(NSString *t, NSArray<NSNumber *> *marks) {
    static NSCharacterSet *strong;
    static NSRegularExpression *call, *coeff, *weak;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        strong = [NSCharacterSet characterSetWithCharactersInString:
                  @"=<>+×÷·⋅•±∓≤≥≠≈≡∼∝∞∑∏∫∮√∂∇∆→←↔⇒⇐⇔∈∉∋⊂⊃⊆⊇∪∩∀∃∅^_ℝℕℤℚℂħ⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌ₓₙᵢⱼₖ"];
        call = [NSRegularExpression regularExpressionWithPattern:@"^-?[A-Za-z]{1,3}\\([-+A-Za-z0-9,]{1,8}\\)[.,;:]?$" options:0 error:nil];
        coeff = [NSRegularExpression regularExpressionWithPattern:@"^-?\\d+[a-z]{1,2}[.,;:]?$" options:0 error:nil];
        weak = [NSRegularExpression regularExpressionWithPattern:
                @"^(?:[(\\[]?[A-Za-z][)\\]]?|[(\\[]?[-−]?\\d+(?:[.,]\\d+)?[)\\]]?|[-−/|()\\[\\]]+|\\.\\.\\.)[.,;:]?$" options:0 error:nil];
    });
    if (t.length > 1 && [t hasPrefix:@"$"] && [t hasSuffix:@"$"]) return kStrong;
    NSRange all = NSMakeRange(0, t.length);
    for (NSUInteger i = 0; i < t.length; i++) {
        unichar c = [t characterAtIndex:i];
        if ([strong characterIsMember:c]) return kStrong;
        if (c >= 0x0391 && c <= 0x03C9) return kStrong;  // Greek
    }
    // Geometry says "script" only for short tokens: long words are prose even if a glyph looks raised.
    if (t.length <= 8) for (NSNumber *m in marks) if (m.intValue) return kStrong;
    // A lone letter in prose is a variable ("Let x be", "where h is"), except the words a, A and I.
    static NSRegularExpression *variable;
    if (!variable) variable = [NSRegularExpression regularExpressionWithPattern:@"^[b-zB-HJ-Z][.,;:]?$" options:0 error:nil];
    if ([variable numberOfMatchesInString:t options:0 range:all]) return kStrong;
    if ([call numberOfMatchesInString:t options:0 range:all] || [coeff numberOfMatchesInString:t options:0 range:all]) return kStrong;
    if ([weak numberOfMatchesInString:t options:0 range:all]) return kWeak;
    return kText;
}

NSString *LXRowToLatex(NSString *text, NSArray<NSNumber *> *marks, BOOL *allMath) {
    NSMutableArray<NSString *> *tokens = [NSMutableArray array];
    NSMutableArray<NSArray *> *tokenMarks = [NSMutableArray array];
    __block NSUInteger start = NSNotFound;
    for (NSUInteger i = 0; i <= text.length; i++) {
        BOOL space = i == text.length || iswspace([text characterAtIndex:i]);
        if (!space && start == NSNotFound) start = i;
        if (space && start != NSNotFound) {
            NSRange r = NSMakeRange(start, i - start);
            [tokens addObject:[text substringWithRange:r]];
            [tokenMarks addObject:marks ? [marks subarrayWithRange:r] : @[]];
            start = NSNotFound;
        }
    }
    NSUInteger n = tokens.count;
    if (allMath) *allMath = NO;
    if (!n) return @"";
    LXKind kind[n];
    BOOL math[n];
    for (NSUInteger i = 0; i < n; i++) { kind[i] = classify(tokens[i], tokenMarks[i]); math[i] = kind[i] == kStrong; }
    // Weak tokens (single letters, numbers, brackets, minus) join a neighbouring math run.
    for (BOOL grew = YES; grew;) {
        grew = NO;
        for (NSUInteger i = 0; i < n; i++)
            if (!math[i] && kind[i] == kWeak && ((i > 0 && math[i - 1]) || (i + 1 < n && math[i + 1]))) math[i] = grew = YES;
    }
    BOOL every = YES;
    for (NSUInteger i = 0; i < n; i++) every &= math[i];
    NSMutableArray<NSString *> *parts = [NSMutableArray array];
    NSCharacterSet *trailing = [NSCharacterSet characterSetWithCharactersInString:@".,;:"];
    for (NSUInteger i = 0; i < n;) {
        if (!math[i]) { [parts addObject:escapeText(tokens[i])]; i++; continue; }
        NSUInteger j = i;
        NSMutableArray *pieces = [NSMutableArray array];
        NSString *after = @"";
        for (; j < n && math[j]; j++) {
            NSString *t = tokens[j];
            NSArray *m = tokenMarks[j];
            // Sentence punctuation after the last math token stays outside the math.
            if ((j + 1 == n || !math[j + 1]) && t.length > 1 && [trailing characterIsMember:[t characterAtIndex:t.length - 1]] &&
                ![t hasSuffix:@"..."]) {
                after = [t substringFromIndex:t.length - 1];
                t = [t substringToIndex:t.length - 1];
                if (m.count) m = [m subarrayWithRange:NSMakeRange(0, t.length)];
            }
            [pieces addObject:mathToken(t, m.count ? m : nil)];
        }
        NSString *body = [pieces componentsJoinedByString:@" "];
        if (every) { [parts addObject:[body stringByAppendingString:after]]; }
        else [parts addObject:[NSString stringWithFormat:@"$%@$%@", body, after]];
        i = j;
    }
    if (allMath) *allMath = every;
    return [parts componentsJoinedByString:@" "];
}

#pragma mark - Recognition

static const float kInkConfidence = .5;  // Vision confidences come in coarse steps (.3, .5, 1)

static NSString *codeLatex(NSString *payload) {
    NSString *t = [payload stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    BOOL link = [t rangeOfString:@"://"].location != NSNotFound || [t.lowercaseString hasPrefix:@"www."];
    if (link && [t rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@" {}\n"]].location == NSNotFound)
        return [NSString stringWithFormat:@"\\url{%@}", t];
    return escapeText(t);
}

LXResult *LXRecognize(CGImageRef original, MWInk *ink) { return LXRecognizeWithCodes(original, ink, nil); }

LXResult *LXRecognizeWithCodes(CGImageRef original, MWInk *ink, NSArray<LXCode *> *codes) {
    double t0 = now();
    LXResult *result = [LXResult new];
    double scale = 1;
    CGImageRef image = prepare(original, 24, LXOpts.upscaleSide, &scale);
    size_t iw = CGImageGetWidth(image), ih = CGImageGetHeight(image);
    CGRect (^toWork)(CGRect) = ^CGRect(CGRect b) {
        return CGRectMake(b.origin.x * scale + 24, b.origin.y * scale + 24, b.size.width * scale, b.size.height * scale);
    };
    if (codes.count) {
        // Blank each code (in the margin's colour) so its modules aren't read as text or ink.
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(NULL, iw, ih, 8, iw * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
        CGColorSpaceRelease(cs);
        CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), image);
        const uint8_t *px = CGBitmapContextGetData(ctx);  // row 0 is the top: the margin
        CGContextSetRGBFillColor(ctx, px[0] / 255., px[1] / 255., px[2] / 255., 1);
        for (LXCode *c in codes) {
            CGRect b = CGRectInset(toWork(c.box), -c.box.size.width * scale * .06, -c.box.size.height * scale * .06);
            CGContextFillRect(ctx, CGRectMake(b.origin.x, ih - CGRectGetMaxY(b), b.size.width, b.size.height));
        }
        CGImageRelease(image);
        image = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
    }

    // Language correction "fixes" x2 and single-letter variables into words. Vision has no Greek
    // model, so English only (automatic detection turns symbols into CJK look-alikes, as Muly found).
    VNRecognizeTextRequest *request = textRequest();
    if (!LXOpts.moe) ink = nil;
    // Text regions only matter to the MoE (areas Vision found no text in), so skip them without it.
    VNDetectTextRectanglesRequest *regions = ink ? [VNDetectTextRectanglesRequest new] : nil;
    regions.reportCharacterBoxes = NO;
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
    [handler performRequests:regions ? @[request, regions] : @[request] error:nil];
    double t1 = now();
    result.visionMs = (t1 - t0) * 1000;

    CGRect (^toPixels)(CGRect) = ^CGRect(CGRect n) {
        return CGRectMake(n.origin.x * iw, (1 - CGRectGetMaxY(n)) * ih, n.size.width * iw, n.size.height * ih);
    };
    uint8_t *gray = malloc(iw * ih);
    CGColorSpaceRef gcs = CGColorSpaceCreateDeviceGray();
    CGContextRef gctx = CGBitmapContextCreate(gray, iw, ih, 8, iw, gcs, (CGBitmapInfo)kCGImageAlphaNone);
    CGColorSpaceRelease(gcs);
    CGContextDrawImage(gctx, CGRectMake(0, 0, iw, ih), image);
    CGContextRelease(gctx);

    NSMutableArray<LXLine *> *lines = [NSMutableArray array];
    for (VNRecognizedTextObservation *o in request.results) {
        VNRecognizedText *best = [o topCandidates:1].firstObject;
        if (!best.string.length) continue;
        LXLine *line = [LXLine new];
        line.text = best.string;  // replaced by scriptMarks
        line.confidence = best.confidence;
        line.box = toPixels(o.boundingBox);
        if (getenv("LX_DEBUG")) {
            NSMutableArray *alts = [NSMutableArray array];
            for (VNRecognizedText *t in [o topCandidates:10]) [alts addObject:[NSString stringWithFormat:@"%@ (%.2f)", t.string, t.confidence]];
            line.alternatives = alts;
        }
        line.source = @"vision";
        scriptMarks(best, line, gray, iw, ih, toPixels, ink);
        line.text = deconfuse(line.text);
        [lines addObject:line];
    }

    // Handwriting: the MoE reads regions Vision missed or read weakly (Muly's gating).
    NSUInteger reads = 0, kept = 0;
    if (ink && regions.results.count) {
        NSMutableDictionary<NSValue *, NSMutableArray *> *weakWords = [NSMutableDictionary dictionary];
        NSMutableArray<LXLine *> *added = [NSMutableArray array];
        for (VNTextObservation *region in regions.results) {
            if (reads >= 96) break;
            CGRect box = toPixels(region.boundingBox);
            BOOL covered = NO;
            LXLine *weak = nil;
            for (LXLine *line in lines)
                if (CGRectIntersectsRect(CGRectInset(line.box, -4, -4), box)) {
                    if (line.confidence < kInkConfidence) weak = line;
                    else { covered = YES; break; }
                }
            if (covered) continue;
            NSValue *key = weak ? [NSValue valueWithNonretainedObject:weak] : nil;
            if (key && !weakWords[key]) weakWords[key] = [NSMutableArray array];
            // The reader handles one word or a short equation.
            if (box.size.height < 12 || box.size.height > 400 || box.size.width > 12 * box.size.height) {
                if (key) [weakWords[key] addObject:[NSNull null]];
                continue;
            }
            MWInkResult *r = readCrop(ink, gray, iw, ih, box);
            if (!r) continue;
            reads++;
            if (getenv("LX_DEBUG")) fprintf(stderr, "ink %s %s %.2f\n", r.route.UTF8String, r.text.UTF8String, r.score);
            BOOL bareNumber = [r.route isEqualToString:@"equation"] &&
                [[r.text stringByTrimmingCharactersInSet:[NSCharacterSet characterSetWithCharactersInString:@"$0123456789"]] length] == 0;
            BOOL good = r.text.length && r.score >= .8 && !bareNumber;
            if (key) [weakWords[key] addObject:good ? @[@(box.origin.x), r.text, @(r.score)] : [NSNull null]];
            else if (good) {
                LXLine *line = [LXLine new];
                line.text = r.text; line.confidence = r.score; line.box = box; line.source = @"ink";
                [added addObject:line];
                kept++;
            }
        }
        for (NSValue *key in weakWords) {
            NSArray *words = weakWords[key];
            if (!words.count || [words containsObject:[NSNull null]]) continue;
            LXLine *line = key.nonretainedObjectValue;
            NSArray *sorted = [words sortedArrayUsingComparator:^NSComparisonResult(NSArray *a, NSArray *b) { return [a[0] compare:b[0]]; }];
            NSMutableArray *texts = [NSMutableArray array];
            float least = 1;
            for (NSArray *w in sorted) { [texts addObject:w[1]]; least = MIN(least, [w[2] floatValue]); }
            if (getenv("LX_DEBUG")) fprintf(stderr, "ink replaces '%s'\n", line.text.UTF8String);
            line.text = [texts componentsJoinedByString:@" "];
            line.marks = nil;
            line.confidence = least;
            line.source = @"ink";
            kept += words.count;
        }
        // Second opinion: Vision reads handwritten equations confidently but wrongly ("81x<+72").
        // A short line that is all math gets an MoE read; the MoE wins only when it is confident,
        // routes to its equation head, and differs from Vision by at most two characters.
        NSCharacterSet *mathy = [NSCharacterSet characterSetWithCharactersInString:@"0123456789=+-−"];
        for (LXLine *line in lines) {
            if (!LXOpts.secondOpinion) break;
            if ([line.source isEqual:@"ink"] || line.text.length > 24 || line.box.size.width > 12 * line.box.size.height ||
                [line.text rangeOfCharacterFromSet:mathy].location == NSNotFound) continue;
            MWInkResult *r = readCrop(ink, gray, iw, ih, line.box);
            reads++;
            if (!r || ![r.route isEqual:@"equation"] || r.score < .8 || !r.text.length) continue;
            NSString *a = stripMath(r.text), *v = stripMath(line.text);
            NSUInteger d = editDistance(a, v);
            double spread = baselineSpread(gray, iw, ih, line.box);
            if (getenv("LX_DEBUG")) fprintf(stderr, "second opinion conf=%.2f [%s] vs MoE '%s' %.2f d=%lu spread=%.3f\n", line.confidence, [line.alternatives componentsJoinedByString:@" | "].UTF8String, r.text.UTF8String, r.score, (unsigned long)d, spread);
            BOOL bare = [a rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@"xyz"]].location == NSNotFound;
            if (bare || d > MAX(2, a.length / 3)) continue;
            // On printed math the MoE tends to swap one variable for another (x → z); on handwriting
            // it fixes what Vision got wrong in other ways (< → ², 8 → y, Y → y). So the lowercase
            // variables Vision read are kept: the MoE may not change them.
            NSString *(^vars)(NSString *) = ^NSString *(NSString *t) {
                NSMutableString *o = [NSMutableString string];
                for (NSUInteger i = 0; i < t.length; i++) { unichar c = [t characterAtIndex:i]; if (c == 'x' || c == 'y' || c == 'z') [o appendFormat:@"%C", c]; }
                return o;
            };
            NSString *seen = vars(line.text), *moeVars = vars(stripMath(r.text));
            if (seen.length && ![moeVars containsString:seen] && ![seen isEqualToString:moeVars]) continue;
            if (d == 0 && [r.text isEqualToString:[NSString stringWithFormat:@"$%@$", line.text]]) continue;
            line.text = r.text; line.marks = nil; line.confidence = r.score; line.source = @"ink";
            kept++;
        }
        [lines addObjectsFromArray:added];
    }
    free(gray);
    result.inkReads = reads;
    result.inkKept = kept;
    result.inkMs = (now() - t1) * 1000;

    for (LXCode *c in codes) {
        LXLine *line = [LXLine new];
        line.text = codeLatex(c.text); line.box = toWork(c.box); line.source = @"code"; line.confidence = 1;
        [lines addObject:line];
    }
    // Reading order: group lines whose vertical extents overlap into rows, rows top to bottom.
    // A code is a block of its own and never shares a row.
    [lines sortUsingComparator:^NSComparisonResult(LXLine *a, LXLine *b) { return [@(CGRectGetMidY(a.box)) compare:@(CGRectGetMidY(b.box))]; }];
    NSMutableArray<NSMutableArray<LXLine *> *> *rows = [NSMutableArray array];
    for (LXLine *line in lines) {
        NSMutableArray *row = rows.lastObject;
        LXLine *ref = row.firstObject;
        CGFloat overlap = ref ? MIN(CGRectGetMaxY(ref.box), CGRectGetMaxY(line.box)) - MAX(ref.box.origin.y, line.box.origin.y) : 0;
        BOOL code = [line.source isEqual:@"code"] || [ref.source isEqual:@"code"];
        if (ref && !code && overlap > .5 * MIN(ref.box.size.height, line.box.size.height)) [row addObject:line];
        else [rows addObject:[NSMutableArray arrayWithObject:line]];
    }
    NSMutableArray *heights = [NSMutableArray array];
    for (LXLine *l in lines) if (![l.source isEqual:@"code"]) [heights addObject:@((int)l.box.size.height)];
    double typical = MAX(1, median(heights));
    NSMutableString *latex = [NSMutableString string];
    CGFloat lastBottom = -1;
    NSString *pendingHyphen = nil;
    for (NSMutableArray<LXLine *> *row in rows) {
        [row sortUsingComparator:^NSComparisonResult(LXLine *a, LXLine *b) { return [@(a.box.origin.x) compare:@(b.box.origin.x)]; }];
        NSMutableString *text = [NSMutableString string];
        NSMutableArray *marks = [NSMutableArray array];
        CGFloat top = INFINITY, bottom = 0;
        for (LXLine *l in row) {
            if (text.length) { [text appendString:@" "]; [marks addObject:@0]; }
            [text appendString:l.text];
            if (l.marks.count == l.text.length) [marks addObjectsFromArray:l.marks];
            else for (NSUInteger i = 0; i < l.text.length; i++) [marks addObject:@0];
            top = MIN(top, l.box.origin.y); bottom = MAX(bottom, CGRectGetMaxY(l.box));
        }
        BOOL every = NO, isCode = [row.firstObject.source isEqual:@"code"];
        NSString *body = isCode ? row.firstObject.text : LXRowToLatex(text, marks, &every);
        if (!body.length) continue;
        if (every) body = [NSString stringWithFormat:@"\\[ %@ \\]", body];
        if (latex.length) {
            if (isCode) [latex appendString:@"\n\n"];
            else if (pendingHyphen && !every && iswlower([body characterAtIndex:0])) {
                // "mathe-" + "matics": rejoin a word broken across lines.
                [latex deleteCharactersInRange:NSMakeRange(latex.length - 1, 1)];
            } else
                [latex appendString:lastBottom >= 0 && top - lastBottom > typical * .9 ? @"\n\n" : @"\n"];
        }
        [latex appendString:body];
        if (isCode) { pendingHyphen = nil; lastBottom = -1; [latex appendString:@"\n"]; continue; }
        pendingHyphen = !every && [body hasSuffix:@"-"] && body.length > 2 && iswalpha([body characterAtIndex:body.length - 2]) ? @"-" : nil;
        lastBottom = bottom;
    }
    // Map boxes back to the caller's image for reporting.
    for (LXLine *l in lines) l.box = CGRectMake((l.box.origin.x - 24) / scale, (l.box.origin.y - 24) / scale, l.box.size.width / scale, l.box.size.height / scale);
    result.lines = lines;
    result.latex = [latex stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    CGImageRelease(image);
    result.totalMs = (now() - t0) * 1000;
    return result;
}

#pragma mark - Barcodes

static NSArray<VNBarcodeObservation *> *detectCodes(CIImage *img, CIContext *ctx) {
    CGImageRef cg = [ctx createCGImage:img fromRect:img.extent];
    if (!cg) return @[];
    VNDetectBarcodesRequest *request = [VNDetectBarcodesRequest new];
    [[[VNImageRequestHandler alloc] initWithCGImage:cg options:@{}] performRequests:@[request] error:nil];
    CGImageRelease(cg);
    NSMutableArray *out = [NSMutableArray array];
    for (VNBarcodeObservation *o in request.results) if (o.payloadStringValue.length || o.payloadData.length) [out addObject:o];
    return out;
}

// Vision decodes most tilted codes directly. When the first pass finds nothing, the capture is
// retried as Core Image variants for blur and low contrast (sharpened, Otsu-thresholded,
// downscaled so the blur shrinks relative to a module, upscaled), then rotated; the first variant
// that decodes wins. Each variant's transform maps its boxes back to the capture.
NSArray<LXCode *> *LXFindCodes(CGImageRef original) {
    double scale = 1;
    CGImageRef image = prepare(original, 32, LXOpts.codeUpscaleSide, &scale);  // quiet zone + upscaling for small codes
    CGFloat iw = CGImageGetWidth(image), ih = CGImageGetHeight(image);
    CIImage *base = [CIImage imageWithCGImage:image];
    CGImageRelease(image);
    CIContext *ctx = [CIContext contextWithOptions:@{kCIContextWorkingColorSpace: NSNull.null}];
    CIImage *(^gray)(CIImage *) = ^CIImage *(CIImage *i) {
        return [i imageByApplyingFilter:@"CIColorControls" withInputParameters:@{@"inputSaturation": @0, @"inputContrast": @1.8}];
    };
    CIImage *(^sharp)(CIImage *, double) = ^CIImage *(CIImage *i, double radius) {
        return [[gray(i) imageByApplyingFilter:@"CIUnsharpMask" withInputParameters:@{@"inputRadius": @(radius), @"inputIntensity": @1.5}]
                imageByCroppingToRect:i.extent];
    };
    CIImage *(^otsuImg)(CIImage *) = ^CIImage *(CIImage *i) {
        return [gray(i) imageByApplyingFilter:@"CIColorThresholdOtsu" withInputParameters:@{}];
    };
    CIImage *(^scaled)(CIImage *, double) = ^CIImage *(CIImage *i, double k) {
        return [i imageByApplyingFilter:@"CILanczosScaleTransform" withInputParameters:@{@"inputScale": @(k), @"inputAspectRatio": @1}];
    };
    // Each variant: an image and the transform from base pixels (bottom-left origin) to its pixels.
    NSMutableArray<NSArray *> *variants = [NSMutableArray arrayWithObject:@[base, [NSValue valueWithBytes:&CGAffineTransformIdentity objCType:@encode(CGAffineTransform)]]];
    void (^add)(CIImage *, CGAffineTransform) = ^(CIImage *i, CGAffineTransform t) {
        [variants addObject:@[i, [NSValue valueWithBytes:&t objCType:@encode(CGAffineTransform)]]];
    };
    CGAffineTransform ident = CGAffineTransformIdentity;
    add(sharp(base, 3), ident);
    add(otsuImg(base), ident);
    for (NSNumber *k in @[@0.5, @0.33, @0.25]) {
        CIImage *small = scaled(base, k.doubleValue);
        add(small, CGAffineTransformMakeScale(k.doubleValue, k.doubleValue));
        add(otsuImg(small), CGAffineTransformMakeScale(k.doubleValue, k.doubleValue));
    }
    add(sharp(scaled(base, 2), 5), CGAffineTransformMakeScale(2, 2));
    for (NSNumber *deg in @[@15, @-15, @30, @-30, @45]) {
        CGAffineTransform r = CGAffineTransformMakeRotation(deg.doubleValue * M_PI / 180);
        CIImage *rot = [[sharp(base, 3) imageByApplyingTransform:r] imageByCompositingOverImage:[[CIImage imageWithColor:CIColor.whiteColor]
                          imageByCroppingToRect:CGRectApplyAffineTransform(base.extent, r)]];
        CGRect e = rot.extent;  // move to the origin so Vision's normalised boxes refer to e
        CGAffineTransform t = CGAffineTransformConcat(r, CGAffineTransformMakeTranslation(-e.origin.x, -e.origin.y));
        add([rot imageByApplyingTransform:CGAffineTransformMakeTranslation(-e.origin.x, -e.origin.y)], t);
    }
    NSArray<VNBarcodeObservation *> *found = @[];
    CGAffineTransform t = ident;
    CGRect extent = base.extent;
    NSUInteger tried = 0;
    for (NSArray *v in variants) {
        if (tried && !LXOpts.codeRetries) break;
        CIImage *img = v[0];
        found = detectCodes(img, ctx);
        tried++;
        if (found.count) { [v[1] getValue:&t]; extent = img.extent; break; }
    }
    if (getenv("LX_DEBUG")) fprintf(stderr, "codes: %lu found after %lu variant(s)\n", (unsigned long)found.count, (unsigned long)tried);
    CGAffineTransform back = CGAffineTransformInvert(t);
    NSMutableArray<LXCode *> *out = [NSMutableArray array];
    NSMutableSet *seen = [NSMutableSet set];
    for (VNBarcodeObservation *o in found) {
        NSString *s = o.payloadStringValue;
        if (!s.length) s = [NSString stringWithFormat:@"(%@: %lu bytes of binary data)", o.symbology, (unsigned long)o.payloadData.length];
        if ([seen containsObject:s]) continue;
        [seen addObject:s];
        CGRect n = o.boundingBox;
        CGRect inVariant = CGRectMake(extent.origin.x + n.origin.x * extent.size.width, extent.origin.y + n.origin.y * extent.size.height,
                                      n.size.width * extent.size.width, n.size.height * extent.size.height);
        CGRect b = CGRectApplyAffineTransform(inVariant, back);  // base pixels, bottom-left origin
        LXCode *c = [LXCode new];
        c.text = s;
        c.box = CGRectMake((b.origin.x - 32) / scale, (ih - CGRectGetMaxY(b) - 32) / scale, b.size.width / scale, b.size.height / scale);
        [out addObject:c];
    }
    [out sortUsingComparator:^NSComparisonResult(LXCode *a, LXCode *b) {
        if (fabs(a.box.origin.y - b.box.origin.y) > .5 * MIN(a.box.size.height, b.box.size.height))
            return a.box.origin.y < b.box.origin.y ? NSOrderedAscending : NSOrderedDescending;
        return a.box.origin.x < b.box.origin.x ? NSOrderedAscending : NSOrderedDescending;
    }];
    (void)iw;
    return out;
}

NSArray<NSString *> *LXBarcodes(CGImageRef original) {
    NSMutableArray *out = [NSMutableArray array];
    for (LXCode *c in LXFindCodes(original)) [out addObject:c.text];
    return out;
}
