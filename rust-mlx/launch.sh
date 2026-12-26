#!/bin/bash
# Start one user job on macOS. Run from the checkout with a built release binary.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  isolated) name=mlx-100m-isolated ;;
  full) name=mlx-100m ;;
  *) echo "Usage: bash rust-mlx/launch.sh isolated|full" >&2; exit 2 ;;
esac
run="$PWD/outputs/$name"
label="au.aisoc.modelTrainingSample.$name"
domain="gui/$(id -u)"
if launchctl print "$domain/$label" 2>/dev/null | grep 'state = running' >/dev/null; then
    echo "$label is already running" >&2; exit 1
fi
mkdir -p "$run/bin"
cp rust-mlx/target/release/{mlx.metallib,looped-mlx} "$run/bin/"
plist="$run/training.plist"
plutil -create xml1 "$plist"
plutil -insert Label -string "$label" "$plist"
plutil -insert RunAtLoad -bool YES "$plist"
plutil -insert WorkingDirectory -string "$PWD" "$plist"
plutil -insert StandardOutPath -string "$run/training.log" "$plist"
plutil -insert StandardErrorPath -string "$run/training.log" "$plist"
plutil -insert ProgramArguments -array "$plist"
if [[ "$1" = isolated ]]; then
  cp rust-mlx/pipeline.sh "$run/bin/"
  args=(/usr/bin/caffeinate -i /bin/bash "$run/bin/pipeline.sh" "$run")
else
  args=(/usr/bin/caffeinate -i "$run/bin/looped-mlx" train --size "$1" --run "$run")
  if [[ -f "$run/latest.safetensors" ]]; then args+=(--resume); fi
fi
for i in "${!args[@]}"; do
  plutil -insert "ProgramArguments.$i" -string "${args[$i]}" "$plist"
done
plutil -lint "$plist"
launchctl bootout "$domain/$label" 2>/dev/null || true
launchctl bootstrap "$domain" "$plist"
echo "$label writes $run/training.log"
