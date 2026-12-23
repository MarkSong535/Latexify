// Native port of experiments/local_ocr/moe_reader.py (sparse router, small lexicon).
// The neural stages run in Core ML with compute units All. Routing, CTC decoding and
// the lexicon/equation corrections stay on the CPU, exactly as in the Python reader.
#import "ink_moe.h"
#import <CoreML/CoreML.h>
#include <math.h>
#include "ternary.h"

enum { H = 24, W = 160, C = 240, T = 40 };

@implementation MWInkResult
@end

MLComputeUnits MWInkComputeUnits = MLComputeUnitsAll;

@implementation MWInk {
    MLModel *_trunk, *_word, *_equation;
    LXTernary *_tern;  // CPU-only ternary nets (ternary.bin), used instead of Core ML when present
    float _avg[480], _scale[480], _w1[16][480], _b1[16], _w2[16], _b2;
    NSString *_wordABC, *_mathABC;
    NSDictionary<NSString *, NSNumber *> *_counts;
    NSDictionary<NSString *, NSArray<NSString *> *> *_index;
    float _strength, _bonus, _margin;
    NSRegularExpression *_expression;
}

- (void)dealloc { lxt_free(_tern); }

static NSArray<NSString *> *deletes(NSString *text) {
    NSMutableArray *out = [NSMutableArray arrayWithObject:text];
    NSUInteger n = text.length;
    for (NSUInteger i = 0; i < n; i++) {
        NSMutableString *one = [text mutableCopy];
        [one deleteCharactersInRange:NSMakeRange(i, 1)];
        [out addObject:one];
        if (n >= 4)
            for (NSUInteger j = i + 1; j < n; j++) {
                NSMutableString *two = [text mutableCopy];
                [two deleteCharactersInRange:NSMakeRange(j, 1)];
                [two deleteCharactersInRange:NSMakeRange(i, 1)];
                [out addObject:two];
            }
    }
    return out;
}

+ (instancetype)readerAt:(NSString *)directory error:(NSString **)error {
    MWInk *r = [MWInk new];
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MWInkComputeUnits;
    NSError *e = nil;
    NSString *tern = [directory stringByAppendingPathComponent:@"ternary.bin"];
    if ([NSFileManager.defaultManager fileExistsAtPath:tern]) {
        r->_tern = lxt_load(tern.fileSystemRepresentation);
        if (!r->_tern) { if (error) *error = @"ternary.bin unreadable"; return nil; }
    }
    for (NSString *name in r->_tern ? @[] : @[@"trunk", @"word", @"equation"]) {
        NSURL *url = [NSURL fileURLWithPath:[directory stringByAppendingPathComponent:[name stringByAppendingString:@".mlmodelc"]]];
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&e];
        if (!model) { if (error) *error = [NSString stringWithFormat:@"%@: %@", name, e.localizedDescription]; return nil; }
        [r setValue:model forKey:name];
    }
    NSData *data = [NSData dataWithContentsOfFile:[directory stringByAppendingPathComponent:@"router.json"]];
    NSDictionary *j = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![j isKindOfClass:NSDictionary.class] || [j[@"avg"] count] != 480 || [j[@"w1"] count] != 16) {
        if (error) *error = @"router.json missing or malformed";
        return nil;
    }
    for (int i = 0; i < 480; i++) { r->_avg[i] = [j[@"avg"][i] floatValue]; r->_scale[i] = [j[@"scale"][i] floatValue]; }
    for (int k = 0; k < 16; k++) {
        for (int i = 0; i < 480; i++) r->_w1[k][i] = [j[@"w1"][k][i] floatValue];
        r->_b1[k] = [j[@"b1"][k] floatValue];
        r->_w2[k] = [j[@"w2"][k] floatValue];
    }
    r->_b2 = [j[@"b2"] floatValue];
    r->_wordABC = j[@"word"];
    r->_mathABC = j[@"equation"];
    r->_counts = j[@"counts"];
    r->_strength = [j[@"strength"] floatValue];
    r->_bonus = [j[@"bonus"] floatValue];
    r->_margin = [j[@"margin"] floatValue];
    NSMutableDictionary<NSString *, NSMutableArray *> *index = [NSMutableDictionary dictionary];
    for (NSString *w in r->_counts)
        for (NSString *key in [NSSet setWithArray:deletes(w)]) {
            NSMutableArray *list = index[key] ?: (index[key] = [NSMutableArray array]);
            [list addObject:w];
        }
    r->_index = index;
    NSString *term = @"(?:[0-9]*[xyz][²³]?|[0-9]+)";
    NSString *side = [NSString stringWithFormat:@"%@(?:[+-]%@)*", term, term];
    r->_expression = [NSRegularExpression regularExpressionWithPattern:
        [NSString stringWithFormat:@"^%@(?:=%@)?$", side, side] options:0 error:nil];
    return r;
}

// Logical row-major copy that respects Core ML strides and FP16 outputs.
static BOOL copyOut(MLMultiArray *a, float *dst, NSInteger expected) {
    NSInteger rank = a.shape.count, total = 1;
    NSInteger shape[8], stride[8], at[8] = {0};
    if (rank > 8) return NO;
    for (NSInteger d = 0; d < rank; d++) { shape[d] = a.shape[d].integerValue; stride[d] = a.strides[d].integerValue; total *= shape[d]; }
    if (total != expected) return NO;
    BOOL half = a.dataType == MLMultiArrayDataTypeFloat16;
    if (!half && a.dataType != MLMultiArrayDataTypeFloat32) return NO;
    const void *base = a.dataPointer;
    for (NSInteger n = 0; n < total; n++) {
        NSInteger off = 0;
        for (NSInteger d = 0; d < rank; d++) off += at[d] * stride[d];
        dst[n] = half ? (float)((const _Float16 *)base)[off] : ((const float *)base)[off];
        for (NSInteger d = rank - 1; d >= 0; d--) { if (++at[d] < shape[d]) break; at[d] = 0; }
    }
    return YES;
}

- (BOOL)run:(MLModel *)model input:(const float *)input shape:(NSArray<NSNumber *> *)shape count:(NSInteger)n
        output:(float *)output outCount:(NSInteger)m {
    MLMultiArray *x = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:nil];
    if (!x) return NO;
    memcpy(x.dataPointer, input, n * sizeof(float));
    static const char *dump;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dump = getenv("LX_DUMP_MOE"); });
    if (dump) {  // test hook: append this model's input (float32, row-major) to <dir>/<model>.f32
        NSString *name = model == _trunk ? @"trunk" : model == _word ? @"word" : @"equation";
        FILE *f = fopen([NSString stringWithFormat:@"%s/%@.f32", dump, name].fileSystemRepresentation, "ab");
        if (f) { fwrite(input, sizeof(float), n, f); fclose(f); }
    }
    MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"pixels": [MLFeatureValue featureValueWithMultiArray:x]} error:nil];
    id<MLFeatureProvider> out = [model predictionFromFeatures:in error:nil];
    MLMultiArray *y = [out featureValueForName:@"output"].multiArrayValue;
    return y && copyOut(y, output, m);
}

// Mirrors sequence.line_tensor: clip to ink > 24, scale into 20 px height, bilinear.
static BOOL lineTensor(const uint8_t *ink, int w, int h, int stride, float *out) {
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
        if (ink[y * stride + x] > 24) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return NO;
    int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
    double s = fmin(20.0 / ch, (W - 4.0) / cw);
    int nh = MAX(1, (int)nearbyint(s * ch)), nw = MAX(1, (int)nearbyint(s * cw));
    memset(out, 0, sizeof(float) * H * W);
    double fx = (double)cw / nw, fy = (double)ch / nh;
    for (int y = 0; y < nh; y++) {
        double sy = fmax(0, (y + .5) * fy - .5); int iy = MIN((int)sy, ch - 1), jy = MIN(iy + 1, ch - 1); double ay = sy - iy;
        for (int x = 0; x < nw; x++) {
            double sx = fmax(0, (x + .5) * fx - .5); int ix = MIN((int)sx, cw - 1), jx = MIN(ix + 1, cw - 1); double ax = sx - ix;
            const uint8_t *r0 = ink + (y0 + iy) * stride + x0, *r1 = ink + (y0 + jy) * stride + x0;
            double v = (r0[ix] * (1 - ax) + r0[jx] * ax) * (1 - ay) + (r1[ix] * (1 - ax) + r1[jx] * ax) * ay;
            out[((H - nh) / 2 + y) * W + 2 + x] = (float)(nearbyint(v) / 255.0);
        }
    }
    return YES;
}

static NSString *decodePath(const int *ids, NSString *abc) {
    NSMutableString *s = [NSMutableString string];
    for (int t = 0; t < T; t++)
        if (ids[t] && (!t || ids[t - 1] != ids[t]))
            [s appendString:[abc substringWithRange:NSMakeRange(ids[t] - 1, 1)]];
    return [s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

// CTC negative log-likelihood of a label string under logits[k][t], blank = 0.
static double ctcLoss(const float *logits, int classes, NSString *word, NSString *abc) {
    int L = (int)word.length, S = 2 * L + 1;
    if (!L || L > T) return INFINITY;
    int lab[S];
    for (int i = 0; i < S; i++) {
        if (i % 2 == 0) { lab[i] = 0; continue; }
        NSRange r = [abc rangeOfString:[word substringWithRange:NSMakeRange(i / 2, 1)]];
        if (r.location == NSNotFound) return INFINITY;
        lab[i] = (int)r.location + 1;
    }
    double lp[T][classes];
    for (int t = 0; t < T; t++) {
        double m = -INFINITY, z = 0;
        for (int k = 0; k < classes; k++) m = fmax(m, logits[k * T + t]);
        for (int k = 0; k < classes; k++) z += exp(logits[k * T + t] - m);
        for (int k = 0; k < classes; k++) lp[t][k] = logits[k * T + t] - m - log(z);
    }
    double a[S], b[S];
    for (int i = 0; i < S; i++) a[i] = -INFINITY;
    a[0] = lp[0][lab[0]];
    if (S > 1) a[1] = lp[0][lab[1]];
#define LSE(x, y) ((x) == -INFINITY ? (y) : (y) == -INFINITY ? (x) : fmax(x, y) + log1p(exp(-fabs((x) - (y)))))
    for (int t = 1; t < T; t++) {
        for (int i = 0; i < S; i++) {
            double v = a[i];
            if (i > 0) v = LSE(v, a[i - 1]);
            if (i > 1 && lab[i] && lab[i] != lab[i - 2]) v = LSE(v, a[i - 2]);
            b[i] = v == -INFINITY ? v : v + lp[t][lab[i]];
        }
        memcpy(a, b, sizeof a);
    }
    double end = S > 1 ? LSE(a[S - 1], a[S - 2]) : a[S - 1];
#undef LSE
    return -end;
}

- (NSString *)correctWord:(NSString *)text logits:(const float *)logits {
    NSUInteger n = text.length;
    if (n < 1 || n > 14 || _counts[text]) return text;
    NSMutableDictionary<NSString *, NSNumber *> *cand = [NSMutableDictionary dictionary];
    for (NSString *key in deletes(text))
        for (NSString *w in _index[key]) {
            NSInteger d = n + w.length - 2 * key.length;
            if (d < (cand[w] ? cand[w].integerValue : 5)) cand[w] = @(d);
        }
    if (!cand.count) return text;
    NSArray *sorted = [cand.allKeys sortedArrayUsingComparator:^NSComparisonResult(NSString *x, NSString *y) {
        NSInteger dx = cand[x].integerValue, dy = cand[y].integerValue;
        if (dx != dy) return dx < dy ? NSOrderedAscending : NSOrderedDescending;
        NSInteger cx = _counts[x].integerValue, cy = _counts[y].integerValue;
        if (cx != cy) return cx > cy ? NSOrderedAscending : NSOrderedDescending;
        return [x compare:y options:NSLiteralSearch];
    }];
    NSMutableArray *words = [NSMutableArray arrayWithObject:text];
    [words addObjectsFromArray:[sorted subarrayWithRange:NSMakeRange(0, MIN(16, sorted.count))]];
    NSString *best = text; double bestScore = INFINITY;
    int classes = (int)_wordABC.length + 1;
    for (NSString *w in words) {
        double prior = log(1 + _counts[w].doubleValue);
        double s = ctcLoss(logits, classes, w, _wordABC) - _strength * prior - _bonus * (prior != 0);
        if (s < bestScore) { bestScore = s; best = w; }
    }
    return best;
}

- (BOOL)isExpression:(NSString *)s {
    return [_expression numberOfMatchesInString:s options:0 range:NSMakeRange(0, s.length)] == 1;
}

- (NSString *)correctMath:(const float *)logits {
    int classes = (int)_mathABC.length + 1, top[T], second[T];
    float gap[T];
    for (int t = 0; t < T; t++) {
        int a = 0, b = -1;
        for (int k = 1; k < classes; k++) if (logits[k * T + t] > logits[a * T + t]) a = k;
        for (int k = 0; k < classes; k++) if (k != a && (b < 0 || logits[k * T + t] > logits[b * T + t])) b = k;
        top[t] = a; second[t] = b; gap[t] = logits[a * T + t] - logits[b * T + t];
    }
    NSString *raw = decodePath(top, _mathABC);
    NSMutableSet *variants = [NSMutableSet set];
    if ([self isExpression:raw]) [variants addObject:raw];
    if (raw.length > 16) return raw;
    int order[T];
    for (int t = 0; t < T; t++) order[t] = t;
    for (int i = 1; i < T; i++)  // stable insertion sort by gap, like argsort on ties
        for (int j = i; j > 0 && gap[order[j]] < gap[order[j - 1]]; j--) { int x = order[j]; order[j] = order[j - 1]; order[j - 1] = x; }
    for (int i = 0; i < 8; i++) {
        int t = order[i];
        if (gap[t] > 3.5) break;
        int alt[T]; memcpy(alt, top, sizeof alt); alt[t] = second[t];
        NSString *v = decodePath(alt, _mathABC);
        if ([self isExpression:v]) [variants addObject:v];
    }
    if (!variants.count) return raw;
    NSString *best = nil; double bestLoss = INFINITY, rawLoss = INFINITY;
    for (NSString *v in [variants.allObjects sortedArrayUsingSelector:@selector(compare:)]) {
        double l = ctcLoss(logits, classes, v, _mathABC);
        if ([v isEqualToString:raw]) rawLoss = l;
        if (l < bestLoss) { bestLoss = l; best = v; }
    }
    return bestLoss + _margin < rawLoss ? best : raw;
}

- (MWInkResult *)read:(const uint8_t *)gray width:(int)w height:(int)h stride:(int)stride {
    MWInkResult *r = [MWInkResult new];
    r.route = @"word"; r.text = @"";
    if (w < 1 || h < 1 || (long)w * h > 4000000) return r;
    // Median decides polarity so ink is bright, as in MixtureReader.predict.
    NSUInteger hist[256] = {0};
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) hist[gray[y * stride + x]]++;
    NSUInteger half = ((NSUInteger)w * h) / 2, acc = 0; int median = 0;
    for (; median < 256; median++) if ((acc += hist[median]) > half) break;
    uint8_t *ink = malloc((size_t)w * h);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        uint8_t v = gray[y * stride + x];
        ink[y * w + x] = median > 127 ? 255 - v : v;
    }
    float pixels[H * W], features[C * T], logits[38 * T];
    BOOL ok = lineTensor(ink, w, h, w, pixels);
    free(ink);
    if (!ok || !(_tern ? lxt_trunk(_tern, pixels, features)
                       : [self run:_trunk input:pixels shape:@[@1, @1, @(H), @(W)] count:H * W output:features outCount:C * T])) return r;

    float pooled[480], gate = _b2;
    for (int c = 0; c < C; c++) {
        float sum = 0, mx = -INFINITY;
        for (int t = 0; t < T; t++) { float v = features[c * T + t]; sum += v; mx = fmaxf(mx, v); }
        pooled[c] = (sum / T - _avg[c]) / _scale[c];
        pooled[C + c] = (mx - _avg[C + c]) / _scale[C + c];
    }
    for (int k = 0; k < 16; k++) {
        float v = _b1[k];
        for (int i = 0; i < 480; i++) v += _w1[k][i] * pooled[i];
        gate += _w2[k] * fmaxf(v, 0);
    }
    BOOL equation = gate > 0;
    NSString *abc = equation ? _mathABC : _wordABC;
    int classes = (int)abc.length + 1;
    if (!(_tern ? lxt_head(_tern, equation, features, logits, classes)
                : [self run:equation ? _equation : _word input:features shape:@[@1, @(C), @(T)] count:C * T output:logits outCount:classes * T])) return r;

    int ids[T]; double logSum = 0; int inked = 0;
    for (int t = 0; t < T; t++) {
        float m = -INFINITY; int arg = 0; double z = 0;
        for (int k = 0; k < classes; k++) if (logits[k * T + t] > m) { m = logits[k * T + t]; arg = k; }
        for (int k = 0; k < classes; k++) z += exp(logits[k * T + t] - m);
        ids[t] = arg;
        if (arg) { logSum += -log(z); inked++; }
    }
    NSString *text = decodePath(ids, abc);
    r.route = equation ? @"equation" : @"word";
    r.score = inked ? (float)exp(logSum / inked) : 0;
    if (text.length) text = equation ? [self correctMath:logits] : [self correctWord:text logits:logits];
    if (equation)
        text = [self isExpression:text]
            ? [NSString stringWithFormat:@"$%@$", [[text stringByReplacingOccurrencesOfString:@"²" withString:@"^{2}"]
                                                     stringByReplacingOccurrencesOfString:@"³" withString:@"^{3}"]]
            : @"";
    r.text = text;
    return r;
}
@end
