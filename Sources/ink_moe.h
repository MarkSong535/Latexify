// Handwriting reader: one Core ML encoder pass, a learned top-1 router, then a
// word or short-equation expert. Ported from experiments/local_ocr/moe_reader.py.
// Vendored from Muly (src-tauri/src/ink_moe.{h,m}); here the compute units can be chosen.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

// Compute units for models loaded after it is set (default All: Core ML picks CPU, GPU or Neural Engine).
extern MLComputeUnits MWInkComputeUnits;

@interface MWInkResult : NSObject
@property(copy) NSString *route;  // "word" or "equation"
@property(copy) NSString *text;   // empty when unreadable
@property float score;            // greedy decoder confidence, uncalibrated
@end

@interface MWInk : NSObject
// Loads trunk/word/equation.mlmodelc and router.json from a directory, with MWInkComputeUnits.
+ (instancetype)readerAt:(NSString *)directory error:(NSString **)error;
// A tightly cropped 8-bit grayscale word or equation, either polarity.
- (MWInkResult *)read:(const uint8_t *)gray width:(int)width height:(int)height stride:(int)stride;
@end
