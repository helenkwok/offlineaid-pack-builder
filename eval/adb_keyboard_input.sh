#!/usr/bin/env bash
# ADBKeyboard fallback for Maestro CJK/RTL inputText.
# Sets the ADB IME and broadcasts a base64-encoded UTF-8 string to be typed.
# Caller passes PROMPT_B64 via env (see eval/maestro/prompt-04.yaml + prompt-05.yaml).
#
# Prereq: install ADBKeyboard apk on the device first:
#   curl -L -o /tmp/adbkeyboard.apk https://github.com/senzhk/ADBKeyBoard/raw/master/ADBKeyboard.apk
#   adb install -r /tmp/adbkeyboard.apk
set -euo pipefail
adb shell ime enable com.android.adbkeyboard/.AdbIME >/dev/null
adb shell ime set com.android.adbkeyboard/.AdbIME >/dev/null
adb shell am broadcast -a ADB_INPUT_B64 --es msg "${PROMPT_B64:?PROMPT_B64 must be set}"
