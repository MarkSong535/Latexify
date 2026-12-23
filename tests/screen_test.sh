#!/bin/sh
# End-to-end on-screen test: the app shows every fixture in a window, captures it with
# SCScreenshotManager (the same call a drag uses), recognizes it and writes the results.
# Needs Screen Recording permission for Latexify (grant it, then relaunch). Leaves the clipboard alone.
set -e
cd "$(dirname "$0")/.."
[ -f tests/fixtures/cases.json ] || { python3 -B tests/make_fixtures.py && swift tests/make_codes.swift tests/fixtures/codes; }
python3 -B tests/evaluate.py --screen-cases tests/fixtures/screen_cases.json
rm -f build/screen_results.json
pkill -f "Latexify.app/Contents/MacOS/Latexify" 2>/dev/null || true
open -W -n build/Latexify.app --args --selftest "$(pwd)/tests/fixtures/screen_cases.json" "$(pwd)/build/screen_results.json"
python3 -B tests/evaluate.py --screen build/screen_results.json "$@"
