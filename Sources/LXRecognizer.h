// Region → LaTeX and region → barcode text. Shared by the menu-bar app and lxcli.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import "ink_moe.h"

@interface LXLine : NSObject
@property CGRect box;               // pixels of the (padded, scaled) working image, top-left origin
@property(copy) NSString *text;     // what Vision or the MoE read
@property(copy) NSArray<NSNumber *> *marks;  // per UTF-16 unit of text: 1 superscript, -1 subscript, 0 baseline
@property float confidence;
@property(copy) NSString *source;   // "vision" or "ink"
@property(copy) NSArray<NSString *> *alternatives;  // Vision's other candidates, for debugging
@end

@interface LXResult : NSObject
@property(copy) NSString *latex;    // the text copied to the clipboard
@property(strong) NSArray<LXLine *> *lines;
@property double visionMs, inkMs, totalMs;
@property NSUInteger inkReads, inkKept;
@end

@interface LXCode : NSObject
@property(copy) NSString *text;     // decoded payload
@property CGRect box;               // pixels of the caller's image, top-left origin
@end

// Vision text + text regions; regions Vision can't read confidently go to the MoE (as in Muly's
// screen watch). Lines are assembled in reading order; math becomes $…$, or \[…\] on a line of its own.
LXResult *LXRecognize(CGImageRef image, MWInk *ink);
// The same, with codes from LXFindCodes: their areas are blanked before reading, and each code
// becomes its own line in reading order (\url{…} for links, escaped text otherwise).
LXResult *LXRecognizeWithCodes(CGImageRef image, MWInk *ink, NSArray<LXCode *> *codes);

// Every QR code / barcode with its position, top to bottom, left to right, duplicates dropped.
NSArray<LXCode *> *LXFindCodes(CGImageRef image);

// Every QR code / barcode in the image, top to bottom, left to right.
NSArray<NSString *> *LXBarcodes(CGImageRef image);

// Exposed for tests: one assembled row of text (with script marks) → LaTeX.
NSString *LXRowToLatex(NSString *text, NSArray<NSNumber *> *marks, BOOL *allMath);

CGImageRef LXLoadImage(NSString *path);  // +1

// Design switches, for benchmarking the pipeline's cost against its accuracy (tests/lxvariants.m).
// The app uses the defaults; LXOptionsFromEnvironment() reads LX_* variables for the tools.
typedef NS_ENUM(int, LXDevice) { LXDeviceDefault = 0, LXDeviceCPU, LXDeviceGPU, LXDeviceNeuralEngine };
typedef struct {
    int upscaleSide;      // LaTeX: upscale so the short side reaches this many px (≤ 4×); 0 = no upscaling (default)
    BOOL fast;            // Vision recognition level fast instead of accurate
    LXDevice visionDevice;// where Vision's text recogniser runs
    BOOL moe;             // run the MoE at all (regions, weak lines, second opinion, script glyphs)
    BOOL secondOpinion;   // MoE re-read of short all-math lines Vision read confidently
    BOOL scriptReads;     // extra reads of superscript glyphs Vision dropped
    int codeUpscaleSide;  // QR: as upscaleSide, for the barcode pass (default 0)
    BOOL codeRetries;     // QR: Core Image retry variants when the first pass finds nothing
} LXOptions;
extern LXOptions LXOpts;
LXOptions LXDefaultOptions(void);
void LXOptionsFromEnvironment(void);
