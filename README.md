# Latexify

Select part of your screen and paste the math or text as LaTeX. Latexify lives in the macOS menu bar
and can also copy the contents of QR codes and barcodes. Recognition runs on your Mac, and the app
keeps no clipboard history.

## Quick start

You'll need **macOS 15.2 or later** and the **Xcode Command Line Tools**. Both handwriting models
are included in the repository. From the repository root, run:

```sh
./build.sh install
```

The script builds Latexify, installs it in `/Applications` and launches it.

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

## Build and test

To try the formatter without installing the app or granting screen access, build locally and pass
a line of text to the command-line tool:

```sh
./build.sh
build/lxcli row 'x² ≤ 9'
# x^{2} \leq 9
```

Run the regression suite with Python 3 and the included fixtures:

```sh
python3 tests/ci/run_tests.py -v
```

[Full documentation](https://marksong.tech/project/latexify/) · [Recognition pipeline](https://marksong.tech/project/latexify/recognition/) · [Benchmark results](https://marksong.tech/project/latexify/results/)

## License

Latexify is licensed under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).
