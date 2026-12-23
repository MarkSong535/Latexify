// Latexify: a menu-bar app. ⌘⇧2 drag-selects a screen region and copies it as LaTeX;
// ⌘⌥⇧2 drag-selects a region and copies the QR codes / barcodes in it. Silent, like a screenshot:
// no hints, no popups; the result goes to the clipboard only. Both shortcuts can be changed in
// the menu's Shortcuts… window (stored in NSUserDefaults, re-registered as Carbon hot keys).
// Capture: ScreenCaptureKit SCScreenshotManager. Recognition: LXRecognizer (Vision + Muly's MoE).
#import <AppKit/AppKit.h>
#import <Carbon/Carbon.h>
#include <dlfcn.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <ServiceManagement/ServiceManagement.h>
#import "LXRecognizer.h"

typedef NS_ENUM(NSInteger, LXMode) { LXModeLatex = 1, LXModeCode = 2 };

static NSString *log_path(void) {
    NSString *dir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/Latexify"];
    [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir stringByAppendingPathComponent:@"latexify.log"];
}

static void LXLog(NSString *format, ...) {
    va_list args; va_start(args, format);
    NSString *s = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    NSString *line = [NSString stringWithFormat:@"%@ %@\n", [NSDate.date descriptionWithLocale:nil], s];
    NSFileHandle *h = [NSFileHandle fileHandleForWritingAtPath:log_path()];
    if (!h) { [line writeToFile:log_path() atomically:NO encoding:NSUTF8StringEncoding error:nil]; return; }
    [h seekToEndOfFile];
    [h writeData:[line dataUsingEncoding:NSUTF8StringEncoding]];
    [h closeFile];
}

#pragma mark - Selection overlay

@class LXOverlay;
@protocol LXOverlayDelegate
- (void)overlayFinished:(NSRect)screenRect;  // NSZeroRect when cancelled
@end

@interface LXOverlayView : NSView
@property NSPoint start, end;
@property BOOL dragging;
@property LXMode mode;
@property(weak) id<LXOverlayDelegate> delegate;
@end

@implementation LXOverlayView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent *)event { return YES; }
// The app stays in the background during a selection, so cursor rects don't apply: a tracking area
// that is active even when the app isn't sets the crosshair on every move.
- (void)updateTrackingAreas {
    for (NSTrackingArea *t in self.trackingAreas) [self removeTrackingArea:t];
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds
        options:NSTrackingMouseMoved | NSTrackingCursorUpdate | NSTrackingActiveAlways | NSTrackingInVisibleRect owner:self userInfo:nil]];
    [super updateTrackingAreas];
}
- (void)cursorUpdate:(NSEvent *)e { [NSCursor.crosshairCursor set]; }
- (void)mouseMoved:(NSEvent *)e { [NSCursor.crosshairCursor set]; }
- (NSRect)selection {
    return NSMakeRect(MIN(_start.x, _end.x), MIN(_start.y, _end.y), fabs(_start.x - _end.x), fabs(_start.y - _end.y));
}
- (void)drawRect:(NSRect)dirty {
    // Like the system screenshot tool: no dimming and no text, only the selection while dragging.
    // A near-invisible fill keeps the window taking the mouse everywhere.
    [[NSColor colorWithWhite:0 alpha:.004] setFill];
    NSRectFill(self.bounds);
    if (!self.dragging) return;
    NSRect r = self.selection;
    [[NSColor colorWithWhite:.5 alpha:.25] setFill];
    NSRectFill(r);
    [[NSColor colorWithWhite:1 alpha:.8] setStroke];
    NSBezierPath *p = [NSBezierPath bezierPathWithRect:NSInsetRect(r, .5, .5)];
    p.lineWidth = 1;
    [p stroke];
}
- (void)mouseDown:(NSEvent *)e { _start = _end = [self convertPoint:e.locationInWindow fromView:nil]; _dragging = YES; self.needsDisplay = YES; }
- (void)mouseDragged:(NSEvent *)e { [NSCursor.crosshairCursor set]; _end = [self convertPoint:e.locationInWindow fromView:nil]; self.needsDisplay = YES; }
- (void)mouseUp:(NSEvent *)e {
    _end = [self convertPoint:e.locationInWindow fromView:nil];
    NSRect r = self.selection;
    if (r.size.width < 4 || r.size.height < 4) { [self.delegate overlayFinished:NSZeroRect]; return; }
    [self.delegate overlayFinished:[self.window convertRectToScreen:r]];
}
- (void)keyDown:(NSEvent *)e { if (e.keyCode == kVK_Escape) [self.delegate overlayFinished:NSZeroRect]; }
- (void)cancelOperation:(id)sender { [self.delegate overlayFinished:NSZeroRect]; }
@end

// A non-activating panel that never becomes key: the app you were using keeps focus (its window
// stays key, its menu bar stays up) while you drag. Esc is a temporary hot key, see -begin:.
@interface LXOverlayWindow : NSPanel
@end
@implementation LXOverlayWindow
- (BOOL)canBecomeKeyWindow { return NO; }
- (BOOL)canBecomeMainWindow { return NO; }
@end

// Private window-server switch that lets a background app set the cursor (used by screenshot
// tools). Looked up at run time; without it the cursor just stays an arrow.
static void allowBackgroundCursor(void) {
    typedef int (*ConnFn)(void);
    typedef int (*SetFn)(int, int, CFStringRef, CFTypeRef);
    ConnFn conn = (ConnFn)dlsym(RTLD_DEFAULT, "_CGSDefaultConnection");
    SetFn set = (SetFn)dlsym(RTLD_DEFAULT, "CGSSetConnectionProperty");
    if (conn && set) set(conn(), conn(), CFSTR("SetsCursorInBackground"), kCFBooleanTrue);
}

#pragma mark - App

@interface LXApp : NSObject <NSApplicationDelegate, LXOverlayDelegate>
@property(strong) NSStatusItem *item;
@property(strong) NSMutableArray<NSWindow *> *overlays;
@property LXMode mode;
@property(strong) MWInk *ink;
@property(copy) NSString *inkError;
@property(strong) NSMenuItem *loginItem;
@property(strong) NSMenuItem *latexItem, *codeItem;
@property(strong) NSWindow *settings;
@property(strong) NSTextField *settingsStatus;
@property(strong) dispatch_queue_t work;
- (void)begin:(LXMode)mode;
- (void)pauseShortcuts;
- (void)registerShortcuts;
- (NSString *)setShortcut:(NSDictionary *)s forMode:(LXMode)mode;
- (void)showStatus:(NSString *)text;
- (void)capture:(CGRect)global mode:(LXMode)mode anchor:(NSRect)anchor quiet:(BOOL)quiet done:(void (^)(NSDictionary *))done;
@end

static LXApp *gApp;
static EventHotKeyRef gKeys[2], gEscape;
enum { kEscapeID = 99 };

#pragma mark - Shortcuts

// A shortcut is @{code: virtual key code, mods: Carbon modifier mask}, kept in NSUserDefaults.
static NSString *shortcutDefaultsKey(LXMode m) { return m == LXModeLatex ? @"shortcutLatex" : @"shortcutCode"; }
static NSDictionary *defaultShortcut(LXMode m) {
    return @{@"code": @(kVK_ANSI_2), @"mods": @(m == LXModeLatex ? cmdKey | shiftKey : cmdKey | optionKey | shiftKey)};
}
static NSDictionary *shortcutFor(LXMode m) {
    NSDictionary *d = [NSUserDefaults.standardUserDefaults dictionaryForKey:shortcutDefaultsKey(m)];
    return [d[@"code"] isKindOfClass:NSNumber.class] && [d[@"mods"] isKindOfClass:NSNumber.class] ? d : defaultShortcut(m);
}
static UInt32 carbonMods(NSEventModifierFlags f) {
    return (f & NSEventModifierFlagCommand ? cmdKey : 0) | (f & NSEventModifierFlagOption ? optionKey : 0) |
           (f & NSEventModifierFlagControl ? controlKey : 0) | (f & NSEventModifierFlagShift ? shiftKey : 0);
}
static NSEventModifierFlags cocoaMods(UInt32 m) {
    return (m & cmdKey ? NSEventModifierFlagCommand : 0) | (m & optionKey ? NSEventModifierFlagOption : 0) |
           (m & controlKey ? NSEventModifierFlagControl : 0) | (m & shiftKey ? NSEventModifierFlagShift : 0);
}
static const UInt16 kFKeys[] = {kVK_F1, kVK_F2, kVK_F3, kVK_F4, kVK_F5, kVK_F6, kVK_F7, kVK_F8, kVK_F9, kVK_F10,
                                kVK_F11, kVK_F12, kVK_F13, kVK_F14, kVK_F15, kVK_F16, kVK_F17, kVK_F18, kVK_F19, kVK_F20};
static int functionKeyNumber(UInt16 code) {
    for (int i = 0; i < 20; i++) if (kFKeys[i] == code) return i + 1;
    return 0;
}
// The key's unshifted character in the current keyboard layout (so ⇧⌘2 shows as 2, not @).
static NSString *layoutCharacter(UInt16 code) {
    TISInputSourceRef src = TISCopyCurrentKeyboardLayoutInputSource();
    if (!src) return nil;
    CFDataRef data = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData);
    NSString *out = nil;
    if (data) {
        UInt32 dead = 0;
        UniChar chars[4];
        UniCharCount len = 0;
        if (UCKeyTranslate((const UCKeyboardLayout *)CFDataGetBytePtr(data), code, kUCKeyActionDisplay, 0, LMGetKbdType(),
                           kUCKeyTranslateNoDeadKeysBit, &dead, 4, &len, chars) == noErr && len)
            out = [NSString stringWithCharacters:chars length:len];
    }
    CFRelease(src);
    return out;
}
static NSString *keyName(UInt16 code) {
    int f = functionKeyNumber(code);
    if (f) return [NSString stringWithFormat:@"F%d", f];
    switch (code) {
        case kVK_Space: return @"Space";
        case kVK_Return: return @"↩";
        case kVK_Tab: return @"⇥";
        case kVK_Delete: return @"⌫";
        case kVK_ForwardDelete: return @"⌦";
        case kVK_Escape: return @"⎋";
        case kVK_LeftArrow: return @"←";
        case kVK_RightArrow: return @"→";
        case kVK_UpArrow: return @"↑";
        case kVK_DownArrow: return @"↓";
        case kVK_Home: return @"↖";
        case kVK_End: return @"↘";
        case kVK_PageUp: return @"⇞";
        case kVK_PageDown: return @"⇟";
    }
    return layoutCharacter(code).uppercaseString ?: [NSString stringWithFormat:@"key %u", code];
}
static NSString *modsLabel(UInt32 m) {
    return [NSString stringWithFormat:@"%@%@%@%@", m & controlKey ? @"⌃" : @"", m & optionKey ? @"⌥" : @"",
                                      m & shiftKey ? @"⇧" : @"", m & cmdKey ? @"⌘" : @""];
}
static NSString *shortcutLabel(NSDictionary *s) {
    return [modsLabel([s[@"mods"] unsignedIntValue]) stringByAppendingString:keyName([s[@"code"] unsignedShortValue])];
}
// Menu key equivalent for display in the status menu ("" when the key has no menu form).
static NSString *menuKey(UInt16 code) {
    int f = functionKeyNumber(code);
    if (f) return [NSString stringWithFormat:@"%C", (unichar)(NSF1FunctionKey + f - 1)];
    switch (code) {
        case kVK_Space: return @" ";
        case kVK_Return: return @"\r";
        case kVK_Tab: return @"\t";
        case kVK_LeftArrow: return [NSString stringWithFormat:@"%C", (unichar)NSLeftArrowFunctionKey];
        case kVK_RightArrow: return [NSString stringWithFormat:@"%C", (unichar)NSRightArrowFunctionKey];
        case kVK_UpArrow: return [NSString stringWithFormat:@"%C", (unichar)NSUpArrowFunctionKey];
        case kVK_DownArrow: return [NSString stringWithFormat:@"%C", (unichar)NSDownArrowFunctionKey];
        case kVK_Delete: case kVK_ForwardDelete: case kVK_Escape: return @"";
    }
    NSString *c = layoutCharacter(code);
    return c.length == 1 ? c.lowercaseString : @"";
}

// Click to record, then press the new combination. Esc cancels. The current hot keys are paused
// while recording so pressing the old combination is seen here instead of starting a capture.
@interface LXRecorder : NSButton
@property LXMode mode;
@property BOOL recording;
@end
@implementation LXRecorder
- (BOOL)acceptsFirstResponder { return YES; }
- (void)refresh { self.title = self.recording ? @"Type shortcut…" : shortcutLabel(shortcutFor(self.mode)); }
- (void)startRecording {
    if (self.recording) return;
    self.recording = YES;
    [gApp pauseShortcuts];
    [self.window makeFirstResponder:self];
    [gApp showStatus:@"Press the new shortcut with ⌘, ⌃ or ⌥ (or an F-key). Esc cancels."];
    [self refresh];
}
- (void)stopRecording {
    if (!self.recording) return;
    self.recording = NO;
    [gApp registerShortcuts];
    [self refresh];
}
- (BOOL)resignFirstResponder { [self stopRecording]; return YES; }
- (void)flagsChanged:(NSEvent *)e {
    if (self.recording) {
        NSString *m = modsLabel(carbonMods(e.modifierFlags));
        self.title = m.length ? [m stringByAppendingString:@"…"] : @"Type shortcut…";
    } else [super flagsChanged:e];
}
- (BOOL)performKeyEquivalent:(NSEvent *)e {
    if (!self.recording || self.window.firstResponder != self) return [super performKeyEquivalent:e];
    [self record:e];
    return YES;
}
- (void)keyDown:(NSEvent *)e { if (self.recording) [self record:e]; else [super keyDown:e]; }
- (void)record:(NSEvent *)e {
    UInt32 mods = carbonMods(e.modifierFlags);
    if (e.keyCode == kVK_Escape && !mods) { [self stopRecording]; [gApp showStatus:@""]; return; }
    if (!(mods & (cmdKey | controlKey | optionKey)) && !functionKeyNumber(e.keyCode)) {
        NSBeep();
        [gApp showStatus:@"Add ⌘, ⌃ or ⌥ — a plain key would fire while you type."];
        return;
    }
    NSDictionary *s = @{@"code": @(e.keyCode), @"mods": @(mods)};
    self.recording = NO;
    NSString *problem = [gApp setShortcut:s forMode:self.mode];
    [gApp showStatus:problem ?: [NSString stringWithFormat:@"Saved %@.", shortcutLabel(s)]];
    [self refresh];
}
@end

static OSStatus hotKeyHandler(EventHandlerCallRef next, EventRef event, void *data) {
    EventHotKeyID hk;
    GetEventParameter(event, kEventParamDirectObject, typeEventHotKeyID, NULL, sizeof hk, NULL, &hk);
    dispatch_async(dispatch_get_main_queue(), ^{
        if (hk.id == kEscapeID) [gApp overlayFinished:NSZeroRect];
        else [gApp begin:(LXMode)hk.id];
    });
    return noErr;
}

@implementation LXApp

- (void)applicationDidFinishLaunching:(NSNotification *)n {
    self.work = dispatch_queue_create("latexify.recognize", DISPATCH_QUEUE_SERIAL);
    // Handwriting MoE: the ternary CPU-only build by default; `defaults write com.marksongtech.latex
    // handwritingModel fp16` switches to the Core ML fp16 models.
    BOOL fp16 = [[NSUserDefaults.standardUserDefaults stringForKey:@"handwritingModel"] isEqual:@"fp16"];
    NSString *models = [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:fp16 ? @"moe" : @"moe-ternary"];
    dispatch_async(self.work, ^{
        NSString *err = nil;
        MWInk *ink = [MWInk readerAt:models error:&err];
        dispatch_async(dispatch_get_main_queue(), ^{ self.ink = ink; self.inkError = err; LXLog(@"MoE %@ (%@)", ink ? @"loaded" : err, models.lastPathComponent); });
    });

    self.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSSquareStatusItemLength];
    NSImage *icon = [NSImage imageWithSystemSymbolName:@"function" accessibilityDescription:@"Latexify"];
    icon.template = YES;
    self.item.button.image = icon;
    NSMenu *menu = [NSMenu new];
    self.latexItem = [menu addItemWithTitle:@"Copy Region as LaTeX" action:@selector(menuLatex:) keyEquivalent:@""];
    self.codeItem = [menu addItemWithTitle:@"Copy QR Code or Barcode" action:@selector(menuCode:) keyEquivalent:@""];
    self.latexItem.target = self.codeItem.target = self;
    [menu addItem:NSMenuItem.separatorItem];
    NSMenuItem *keys = [menu addItemWithTitle:@"Shortcuts…" action:@selector(openShortcuts:) keyEquivalent:@""];
    keys.target = self;
    NSMenuItem *perm = [menu addItemWithTitle:@"Screen Recording Settings…" action:@selector(openSettings:) keyEquivalent:@""];
    perm.target = self;
    self.loginItem = [menu addItemWithTitle:@"Open at Login" action:@selector(toggleLogin:) keyEquivalent:@""];
    self.loginItem.target = self;
    [menu addItem:NSMenuItem.separatorItem];
    [menu addItemWithTitle:@"Quit Latexify" action:@selector(terminate:) keyEquivalent:@"q"];
    self.item.menu = menu;
    if (![NSProcessInfo.processInfo.arguments containsObject:@"--selftest"]) [self setupLogin];

    // Carbon hot keys need no Accessibility permission. The defaults, ⌘⇧2 / ⌘⌥⇧2, sit next to the
    // system's screenshot keys (⇧⌘3, ⇧⌘4, ⇧⌘5, and ⌃⇧⌘3 / ⌃⇧⌘4) without taking any of them.
    EventTypeSpec spec = {kEventClassKeyboard, kEventHotKeyPressed};
    InstallApplicationEventHandler(&hotKeyHandler, 1, &spec, NULL, NULL);
    allowBackgroundCursor();
    [self registerShortcuts];
    LXLog(@"launched; hot keys %@ / %@; screen recording preflight=%d", shortcutLabel(shortcutFor(LXModeLatex)),
          shortcutLabel(shortcutFor(LXModeCode)), CGPreflightScreenCaptureAccess());

    // Test hook: --capture latex|qr x,y,w,h out.json captures a rect (global, top-left origin, points)
    // through the same path as a drag and writes the result, then quits.
    NSArray *args = NSProcessInfo.processInfo.arguments;
    NSUInteger i = [args indexOfObject:@"--capture"];
    if (i != NSNotFound && i + 3 < args.count) {
        NSArray *v = [args[i + 2] componentsSeparatedByString:@","];
        CGRect rect = CGRectMake([v[0] doubleValue], [v[1] doubleValue], [v[2] doubleValue], [v[3] doubleValue]);
        LXMode mode = [args[i + 1] isEqual:@"qr"] ? LXModeCode : LXModeLatex;
        NSString *out = args[i + 3];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            [self capture:rect mode:mode anchor:NSZeroRect done:^(NSDictionary *d) {
                [[NSJSONSerialization dataWithJSONObject:d options:NSJSONWritingPrettyPrinted error:nil] writeToFile:out atomically:YES];
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ [NSApp terminate:nil]; });
            }];
        });
    }
    // Focus test: --focus-test opens the selection overlay, checks which app is frontmost and whether
    // Latexify became active, then cancels. Results go to the log.
    if ([args containsObject:@"--focus-test"])
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            NSRunningApplication *before = NSWorkspace.sharedWorkspace.frontmostApplication;
            [self begin:LXModeLatex];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                NSRunningApplication *during = NSWorkspace.sharedWorkspace.frontmostApplication;
                NSUInteger visible = 0, key = 0;
                for (NSWindow *w in self.overlays) { visible += w.isVisible; key += w.isKeyWindow; }
                LXLog(@"focus test: frontmost before=%@ during=%@ latexifyActive=%d overlays visible=%lu key=%lu escapeKey=%d",
                      before.localizedName, during.localizedName, NSApp.isActive, (unsigned long)visible, (unsigned long)key, gEscape != NULL);
                [self overlayFinished:NSZeroRect];
                LXLog(@"focus test: after cancel frontmost=%@ overlays=%lu escapeKey=%d", NSWorkspace.sharedWorkspace.frontmostApplication.localizedName,
                      (unsigned long)self.overlays.count, gEscape != NULL);
                [NSApp terminate:nil];
            });
        });
    // Shortcut test: --shortcut-test opens the Shortcuts window and feeds key events to its recorders
    // (in-process NSEvents, no Accessibility needed), logs each outcome, restores the saved pair, quits.
    if ([args containsObject:@"--shortcut-test"])
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            NSDictionary *savedL = [NSUserDefaults.standardUserDefaults dictionaryForKey:shortcutDefaultsKey(LXModeLatex)];
            NSDictionary *savedC = [NSUserDefaults.standardUserDefaults dictionaryForKey:shortcutDefaultsKey(LXModeCode)];
            [self openShortcuts:nil];
            LXRecorder *rl = [self.settings.contentView viewWithTag:LXModeLatex], *rc = [self.settings.contentView viewWithTag:LXModeCode];
            NSEvent *(^key)(UInt16, NSString *, NSEventModifierFlags) = ^(UInt16 code, NSString *ch, NSEventModifierFlags f) {
                return [NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint modifierFlags:f timestamp:0
                                    windowNumber:self.settings.windowNumber context:nil characters:ch charactersIgnoringModifiers:ch isARepeat:NO keyCode:code];
            };
            LXLog(@"shortcut test: window key=%d titles '%@' '%@' menu '%@'+%lu", self.settings.isKeyWindow, rl.title, rc.title,
                  self.latexItem.keyEquivalent, (unsigned long)self.latexItem.keyEquivalentModifierMask);
            [rl startRecording];
            LXLog(@"shortcut test: recording title '%@' hot keys paused=%d", rl.title, gKeys[0] == NULL && gKeys[1] == NULL);
            [rl performKeyEquivalent:key(kVK_ANSI_L, @"l", 0)];
            LXLog(@"shortcut test: plain L → '%@' still recording=%d", self.settingsStatus.stringValue, rl.recording);
            [rl performKeyEquivalent:key(kVK_ANSI_L, @"l", NSEventModifierFlagControl | NSEventModifierFlagOption)];
            LXLog(@"shortcut test: ⌃⌥L → '%@' title '%@' registered=%d menu '%@'+%lu", self.settingsStatus.stringValue, rl.title, gKeys[0] != NULL,
                  self.latexItem.keyEquivalent, (unsigned long)self.latexItem.keyEquivalentModifierMask);
            [rc startRecording];
            [rc performKeyEquivalent:key(kVK_ANSI_L, @"l", NSEventModifierFlagControl | NSEventModifierFlagOption)];
            LXLog(@"shortcut test: same keys for QR → '%@' title '%@'", self.settingsStatus.stringValue, rc.title);
            [rc startRecording];
            [rc keyDown:key(kVK_Escape, @"\x1b", 0)];
            LXLog(@"shortcut test: Esc → recording=%d title '%@' both registered=%d", rc.recording, rc.title, gKeys[0] && gKeys[1]);
            [rc startRecording];
            [rc performKeyEquivalent:key(kVK_F5, [NSString stringWithFormat:@"%C", (unichar)NSF5FunctionKey], NSEventModifierFlagFunction)];
            LXLog(@"shortcut test: F5 → '%@' title '%@' menu key U+%04X", self.settingsStatus.stringValue, rc.title,
                  self.codeItem.keyEquivalent.length ? [self.codeItem.keyEquivalent characterAtIndex:0] : 0);
            [self restoreShortcuts:nil];
            LXLog(@"shortcut test: restore → '%@' titles '%@' '%@'", self.settingsStatus.stringValue, rl.title, rc.title);
            if (savedL) [NSUserDefaults.standardUserDefaults setObject:savedL forKey:shortcutDefaultsKey(LXModeLatex)];
            if (savedC) [NSUserDefaults.standardUserDefaults setObject:savedC forKey:shortcutDefaultsKey(LXModeCode)];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC / 2), dispatch_get_main_queue(), ^{
                LXLog(@"shortcut test: after 0.5 s window key=%d app active=%d frontmost=%@ windowNumber=%ld", self.settings.isKeyWindow, NSApp.isActive,
                      NSWorkspace.sharedWorkspace.frontmostApplication.localizedName, (long)self.settings.windowNumber);
                [[NSString stringWithFormat:@"%ld", (long)self.settings.windowNumber] writeToFile:[NSTemporaryDirectory() stringByAppendingPathComponent:@"latexify-shortcuts-window"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
            });
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                [self.settings close];
                [NSApp terminate:nil];
            });
        });
    // End-to-end test: --selftest <cases.json> <out.json> shows each fixture image on screen at
    // 1 image pixel per screen pixel, captures it with SCScreenshotManager exactly as a drag would
    // (clipboard untouched), and writes what was recognized.
    i = [args indexOfObject:@"--selftest"];
    if (i != NSNotFound && i + 2 < args.count)
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            [self selftest:args[i + 1] out:args[i + 2]];
        });
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-retain-cycles"  // the test runs once, then the app quits
- (void)selftest:(NSString *)casesPath out:(NSString *)out {
    NSArray *cases = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:casesPath] options:0 error:nil];
    NSString *root = casesPath.stringByDeletingLastPathComponent;
    NSScreen *screen = NSScreen.screens.firstObject;
    CGFloat scale = screen.backingScaleFactor;
    NSWindow *w = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 100, 100) styleMask:NSWindowStyleMaskBorderless
                                                backing:NSBackingStoreBuffered defer:NO];
    // Same placement rules as the selection overlay: above everything, on whichever Space is active.
    w.level = NSScreenSaverWindowLevel;
    w.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary |
                           NSWindowCollectionBehaviorStationary;
    w.backgroundColor = NSColor.whiteColor;
    w.releasedWhenClosed = NO;
    NSImageView *view = [NSImageView new];
    view.imageScaling = NSImageScaleNone;  // pixels 1:1, centred; the window is rounded up to whole points
    w.contentView = view;
    NSMutableArray *results = [NSMutableArray array];
    __block NSUInteger k = 0;
    __block void (^next)(void);
    __weak typeof(self) weakSelf = self;
    next = ^{
        if (k >= cases.count) {
            [w orderOut:nil];
            [[NSJSONSerialization dataWithJSONObject:results options:NSJSONWritingPrettyPrinted error:nil] writeToFile:out atomically:YES];
            LXLog(@"selftest wrote %lu results to %@", (unsigned long)results.count, out);
            [NSApp terminate:nil];
            return;
        }
        NSDictionary *c = cases[k++];
        NSImage *img = [[NSImage alloc] initWithContentsOfFile:[root stringByAppendingPathComponent:c[@"file"]]];
        NSBitmapImageRep *rep = (NSBitmapImageRep *)img.representations.firstObject;
        img.size = NSMakeSize(rep.pixelsWide / scale, rep.pixelsHigh / scale);
        NSSize pts = NSMakeSize(ceil(img.size.width), ceil(img.size.height));
        view.image = img;
        NSRect vis = screen.visibleFrame;
        NSRect frame = NSMakeRect(NSMinX(vis) + 40, NSMaxY(vis) - pts.height - 40, pts.width, pts.height);
        [w setFrame:frame display:YES];
        [w orderFrontRegardless];
        LXMode mode = [c[@"kind"] isEqual:@"code"] ? LXModeCode : LXModeLatex;
        CGFloat primary = screen.frame.size.height;
        CGRect global = CGRectMake(frame.origin.x, primary - NSMaxY(frame), frame.size.width, frame.size.height);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            [weakSelf capture:global mode:mode anchor:NSZeroRect quiet:YES done:^(NSDictionary *d) {
                NSMutableDictionary *r = [NSMutableDictionary dictionaryWithDictionary:c];
                r[@"output"] = d[@"text"] ?: @"";
                r[@"codes"] = d[@"codes"] ?: @[];
                r[@"error"] = d[@"error"] ?: @"";
                r[@"captured"] = d[@"size"] ?: @"";
                r[@"ms"] = d[@"ms"] ?: @0;
                [results addObject:r];
                next();
            }];
        });
    };
    next();
}
#pragma clang diagnostic pop

- (void)menuLatex:(id)s { [self begin:LXModeLatex]; }
- (void)menuCode:(id)s { [self begin:LXModeCode]; }
// Open at login (SMAppService, the app itself as the login item). Turned on by default the first
// time the app runs from /Applications; the menu toggle is remembered after that.
- (void)setupLogin {
    SMAppService *svc = SMAppService.mainAppService;
    NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
    BOOL installed = [NSBundle.mainBundle.bundlePath hasPrefix:@"/Applications/"];
    if (installed && ![d boolForKey:@"loginChoiceMade"] && svc.status != SMAppServiceStatusEnabled) {
        NSError *e = nil;
        BOOL ok = [svc registerAndReturnError:&e];
        LXLog(@"open at login: register %@ %@", ok ? @"ok" : @"failed", e ?: @"");
        [d setBool:YES forKey:@"loginChoiceMade"];
    }
    self.loginItem.state = svc.status == SMAppServiceStatusEnabled ? NSControlStateValueOn : NSControlStateValueOff;
    LXLog(@"open at login status %ld", (long)svc.status);
}

- (void)toggleLogin:(id)sender {
    SMAppService *svc = SMAppService.mainAppService;
    NSError *e = nil;
    if (svc.status == SMAppServiceStatusEnabled) [svc unregisterAndReturnError:&e];
    else [svc registerAndReturnError:&e];
    if (e) LXLog(@"open at login toggle: %@", e);
    [NSUserDefaults.standardUserDefaults setBool:YES forKey:@"loginChoiceMade"];
    self.loginItem.state = svc.status == SMAppServiceStatusEnabled ? NSControlStateValueOn : NSControlStateValueOff;
}

- (void)openSettings:(id)s {
    [NSWorkspace.sharedWorkspace openURL:[NSURL URLWithString:@"x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"]];
}

#pragma mark Shortcut settings

static OSStatus registerOne(LXMode m, NSDictionary *s) {
    if (gKeys[m - 1]) { UnregisterEventHotKey(gKeys[m - 1]); gKeys[m - 1] = NULL; }
    return RegisterEventHotKey([s[@"code"] unsignedIntValue], [s[@"mods"] unsignedIntValue], (EventHotKeyID){'LTXF', (UInt32)m},
                               GetApplicationEventTarget(), 0, &gKeys[m - 1]);
}
- (void)pauseShortcuts {
    for (int i = 0; i < 2; i++) if (gKeys[i]) { UnregisterEventHotKey(gKeys[i]); gKeys[i] = NULL; }
}
- (void)registerShortcuts {
    for (LXMode m = LXModeLatex; m <= LXModeCode; m++) {
        NSDictionary *s = shortcutFor(m);
        OSStatus st = registerOne(m, s);
        if (st) LXLog(@"shortcut %@ not registered (%d): taken by another app; the menu item still works", shortcutLabel(s), (int)st);
        NSMenuItem *item = m == LXModeLatex ? self.latexItem : self.codeItem;
        item.keyEquivalent = menuKey([s[@"code"] unsignedShortValue]);
        item.keyEquivalentModifierMask = cocoaMods([s[@"mods"] unsignedIntValue]);
    }
}
// Saves and registers a new shortcut; returns why it was refused, or nil.
- (NSString *)setShortcut:(NSDictionary *)s forMode:(LXMode)mode {
    LXMode other = mode == LXModeLatex ? LXModeCode : LXModeLatex;
    NSString *problem = nil;
    if ([shortcutFor(other) isEqual:s])
        problem = [NSString stringWithFormat:@"%@ is already the %@ shortcut.", shortcutLabel(s), other == LXModeLatex ? @"LaTeX" : @"QR code"];
    else if (registerOne(mode, s) != noErr)
        problem = [NSString stringWithFormat:@"%@ is taken by another app. Try another.", shortcutLabel(s)];
    else [NSUserDefaults.standardUserDefaults setObject:s forKey:shortcutDefaultsKey(mode)];
    [self registerShortcuts];  // the saved pair (the old one if refused), plus the menu's key equivalents
    LXLog(@"shortcut %@ → %@%@", mode == LXModeLatex ? @"latex" : @"code", shortcutLabel(s), problem ? [@" refused: " stringByAppendingString:problem] : @"");
    return problem;
}
- (void)showStatus:(NSString *)text { self.settingsStatus.stringValue = text ?: @""; }

- (void)openShortcuts:(id)sender {
    if (!self.settings) {
        NSWindow *w = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 420, 196)
                                                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
                                                    backing:NSBackingStoreBuffered defer:NO];
        w.title = @"Latexify Shortcuts";
        w.releasedWhenClosed = NO;
        NSView *v = w.contentView;
        NSArray *names = @[@"Copy Region as LaTeX", @"Copy QR Code or Barcode"];
        for (LXMode m = LXModeLatex; m <= LXModeCode; m++) {
            CGFloat y = 196 - 52 - (m - 1) * 40;
            NSTextField *label = [NSTextField labelWithString:names[m - 1]];
            label.frame = NSMakeRect(20, y + 4, 200, 20);
            [v addSubview:label];
            LXRecorder *r = [[LXRecorder alloc] initWithFrame:NSMakeRect(230, y, 170, 28)];
            r.bezelStyle = NSBezelStyleRounded;
            r.mode = m;
            r.target = r;
            r.action = @selector(startRecording);
            r.tag = m;
            [r refresh];
            [v addSubview:r];
        }
        NSTextField *status = [NSTextField wrappingLabelWithString:@"Click a shortcut, then press the new keys."];
        status.frame = NSMakeRect(20, 52, 380, 34);
        status.textColor = NSColor.secondaryLabelColor;
        status.font = [NSFont systemFontOfSize:NSFont.smallSystemFontSize];
        [v addSubview:status];
        self.settingsStatus = status;
        NSButton *reset = [NSButton buttonWithTitle:@"Restore Defaults" target:self action:@selector(restoreShortcuts:)];
        reset.frame = NSMakeRect(14, 12, 150, 32);
        [v addSubview:reset];
        NSButton *done = [NSButton buttonWithTitle:@"Done" target:w action:@selector(performClose:)];
        done.frame = NSMakeRect(320, 12, 86, 32);
        [v addSubview:done];
        [NSNotificationCenter.defaultCenter addObserverForName:NSWindowWillCloseNotification object:w queue:nil usingBlock:^(NSNotification *note) {
            [w makeFirstResponder:nil];  // a recorder still listening stops and the hot keys come back
            [gApp registerShortcuts];
        }];
        [w center];
        self.settings = w;
    }
    for (NSView *sub in self.settings.contentView.subviews)
        if ([sub isKindOfClass:LXRecorder.class]) [(LXRecorder *)sub refresh];
    // Opening a settings window is the one place Latexify takes focus, since typing a shortcut needs it.
    [NSApp activateIgnoringOtherApps:YES];
    [self.settings makeKeyAndOrderFront:nil];
    [self.settings makeFirstResponder:nil];
}
- (void)restoreShortcuts:(id)sender {
    [self.settings makeFirstResponder:nil];
    for (LXMode m = LXModeLatex; m <= LXModeCode; m++) [NSUserDefaults.standardUserDefaults removeObjectForKey:shortcutDefaultsKey(m)];
    [self registerShortcuts];
    for (NSView *sub in self.settings.contentView.subviews)
        if ([sub isKindOfClass:LXRecorder.class]) [(LXRecorder *)sub refresh];
    [self showStatus:[NSString stringWithFormat:@"Restored %@ and %@.", shortcutLabel(defaultShortcut(LXModeLatex)), shortcutLabel(defaultShortcut(LXModeCode))]];
}

- (void)begin:(LXMode)mode {
    if (self.overlays.count) { self.mode = mode; for (NSWindow *w in self.overlays) ((LXOverlayView *)w.contentView).mode = mode, w.contentView.needsDisplay = YES; return; }
    if (!CGPreflightScreenCaptureAccess()) {
        // The system shows its own prompt; granting it is the user's decision, and takes effect after a relaunch.
        CGRequestScreenCaptureAccess();
        LXLog(@"capture blocked: no screen recording permission");
        return;
    }
    self.mode = mode;
    self.overlays = [NSMutableArray array];
    for (NSScreen *screen in NSScreen.screens) {
        LXOverlayWindow *w = [[LXOverlayWindow alloc] initWithContentRect:screen.frame
            styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel backing:NSBackingStoreBuffered defer:NO];
        w.floatingPanel = YES;
        w.hidesOnDeactivate = NO;
        w.becomesKeyOnlyIfNeeded = YES;
        w.acceptsMouseMovedEvents = YES;
        w.level = NSScreenSaverWindowLevel;
        w.opaque = NO;
        w.backgroundColor = NSColor.clearColor;
        w.ignoresMouseEvents = NO;
        w.releasedWhenClosed = NO;
        w.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;
        LXOverlayView *v = [[LXOverlayView alloc] initWithFrame:NSMakeRect(0, 0, screen.frame.size.width, screen.frame.size.height)];
        v.mode = mode;
        v.delegate = self;
        w.contentView = v;
        [w orderFrontRegardless];  // shown without activating Latexify or taking key focus
        [self.overlays addObject:w];
    }
    // Esc cancels: a hot key only while selecting, since the overlay never receives key events.
    if (!gEscape) RegisterEventHotKey(kVK_Escape, 0, (EventHotKeyID){'LTXF', kEscapeID}, GetApplicationEventTarget(), 0, &gEscape);
    [NSCursor.crosshairCursor set];
}

- (void)overlayFinished:(NSRect)r {
    if (gEscape) { UnregisterEventHotKey(gEscape); gEscape = NULL; }
    if (!self.overlays) return;
    for (NSWindow *w in self.overlays) [w orderOut:nil];
    [NSCursor.arrowCursor set];
    self.overlays = nil;
    if (NSIsEmptyRect(r)) return;
    // AppKit screen space (bottom-left origin) → global display space (top-left origin of the main display).
    CGFloat primary = NSScreen.screens.firstObject.frame.size.height;
    CGRect global = CGRectMake(r.origin.x, primary - NSMaxY(r), r.size.width, r.size.height);
    // Let the window server drop the overlay before capturing.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.08 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [self capture:global mode:self.mode anchor:r done:nil];
    });
}

- (void)capture:(CGRect)global mode:(LXMode)mode anchor:(NSRect)anchor done:(void (^)(NSDictionary *))done {
    [self capture:global mode:mode anchor:anchor quiet:NO done:done];
}

- (void)capture:(CGRect)global mode:(LXMode)mode anchor:(NSRect)anchor quiet:(BOOL)quiet done:(void (^)(NSDictionary *))done {
    double t0 = NSProcessInfo.processInfo.systemUptime;
    global = CGRectIntegral(global);  // ScreenCaptureKit can return no image for a fractional rect
    [SCScreenshotManager captureImageInRect:global completionHandler:^(CGImageRef image, NSError *error) {
        if (!image) {
            LXLog(@"capture failed: %@ (rect %@)", error, NSStringFromRect(global));
            [SCShareableContent getShareableContentWithCompletionHandler:^(SCShareableContent *c, NSError *e) {
                LXLog(@"  shareable content: %lu displays, error %@", (unsigned long)c.displays.count, e);
            }];
            dispatch_async(dispatch_get_main_queue(), ^{
                if (done) done(@{@"error": error.localizedDescription ?: @"no image"});
            });
            return;
        }
        CGImageRetain(image);
        if (getenv("LX_SAVE") || [NSProcessInfo.processInfo.arguments containsObject:@"--save-captures"]) {
            static int n = 0;
            NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:@"latexify-captures"];
            [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
            NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:image];
            [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:[dir stringByAppendingFormat:@"/%03d.png", n++] atomically:YES];
        }
        dispatch_async(self.work, ^{
            NSDictionary *d = [self recognize:image mode:mode];
            CGImageRelease(image);
            dispatch_async(dispatch_get_main_queue(), ^{
                NSString *text = d[@"text"];
                if (quiet) {
                    NSMutableDictionary *m = [d mutableCopy];
                    m[@"ms"] = @((NSProcessInfo.processInfo.systemUptime - t0) * 1000);
                    if (done) done(m);
                    return;
                }
                if (text.length) {
                    [NSPasteboard.generalPasteboard clearContents];
                    [NSPasteboard.generalPasteboard setString:text forType:NSPasteboardTypeString];
                }
                LXLog(@"%@ %@ → %@", mode == LXModeLatex ? @"latex" : @"code", NSStringFromRect(global), text);
                if (done) { NSMutableDictionary *m = [d mutableCopy]; m[@"rect"] = NSStringFromRect(global); done(m); }
            });
        });
    }];
}

- (NSDictionary *)recognize:(CGImageRef)image mode:(LXMode)mode {
    NSString *size = [NSString stringWithFormat:@"%zu×%zu px", CGImageGetWidth(image), CGImageGetHeight(image)];
    if (mode == LXModeCode) {  // ⌘⌥⇧2: only the decoded codes, one per line
        NSArray *codes = LXBarcodes(image);
        return @{@"text": [codes componentsJoinedByString:@"\n"], @"codes": codes, @"size": size};
    }
    LXResult *r = LXRecognize(image, self.ink);  // ⌘⇧2: LaTeX only
    return @{@"text": r.latex ?: @"", @"size": size};
}
@end

int main(int argc, const char **argv) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyAccessory;
        gApp = [LXApp new];
        app.delegate = gApp;
        [app run];
    }
    return 0;
}
