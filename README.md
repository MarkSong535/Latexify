<img src="assets/logo.svg" width="96" alt="Latexify logo">

# Latexify

Select part of your screen and paste the math or text as LaTeX. Latexify lives in the macOS menu bar
and can also copy the contents of QR codes and barcodes. Recognition runs on your Mac, and the app
keeps no clipboard history.

## Quick start

[Download Latexify for Mac](https://github.com/MarkSong535/Latexify/releases/latest) · Apple silicon · macOS 15.2 or later

1. Under **Assets**, download the `.dmg` file and open it.
2. Drag **Latexify** onto **Applications**, eject the disk image, then open Latexify from Applications.
3. Press **⌘⇧2** and allow Screen Recording in **System Settings → Privacy & Security**.
4. Quit and reopen Latexify. Press **⌘⇧2**, drag over an equation and paste with **⌘V**.

Release builds are ad hoc signed and have not been notarized by Apple. If macOS blocks the first
launch, review the warning in **System Settings → Privacy & Security**.

| Default Shortcut | Action |
|---|---|
| **⌘⇧2** | Copy math or text as LaTeX. |
| **⌘⌥⇧2** | Copy decoded QR codes or barcodes, one per line. |
| **Esc** | Cancel the selection. |

Use **$ƒ(x)$ → Shortcuts…** to change either shortcut. Both capture actions are also available from the menu.

## Tech stack

| Component | Implementation |
|---|---|
| Menu bar and shortcuts | Objective-C with AppKit for the interface and Carbon for global hotkeys. |
| Screen capture | ScreenCaptureKit captures the selected region at the display’s native resolution. |
| Text and codes | Apple Vision reads text and detects barcodes. Core Image retries difficult codes with sharpening, scaling and rotation. |
| Handwriting | A C kernel runs Muly’s 57 KB ternary mixture-of-experts model on the CPU by default. A Core ML FP16 model is also bundled. |
| LaTeX formatting | The app and CLI share `Sources/LXRecognizer.m`, which uses glyph positions to identify superscripts and subscripts and groups text into inline or display math. |

[Full documentation](https://marksong.tech/project/latexify/) · [Recognition pipeline](https://marksong.tech/project/latexify/recognition/) · [Benchmark results](https://marksong.tech/project/latexify/results/)

## License

Latexify is licensed under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).
