#!/bin/bash
# One model, sequential pretraining, instruction tuning, then paired scoring.
set -euo pipefail
run="${1:?supply an absolute run directory}"
bin="$run/bin/looped-mlx"
base="$run/latest.safetensors"
chat="$run/chat.safetensors"
if [[ -f "$run/complete" ]]; then exit 0; fi
status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$run/status.txt"
}
trap 'status "Interrupted at line $LINENO"' ERR
status "Pretraining"
args=(train --size isolated --run "$run")
if [[ -f "$base" ]]; then args+=(--resume); fi
"$bin" "${args[@]}"
status "Instruction tuning with natural text replay"
args=(tune --size isolated --base "$base" --run "$run" --replay)
if [[ -f "$chat" ]]; then args+=(--resume); fi
"$bin" "${args[@]}"
status "Evaluating"
for stage in base chat; do
    checkpoint="$base"
    if [[ "$stage" = chat ]]; then checkpoint="$chat"; fi
    "$bin" score --size isolated --checkpoint "$checkpoint" > "$run/$stage.json.tmp"
    mv "$run/$stage.json.tmp" "$run/$stage.json"
done
status "Complete"
touch "$run/complete"
