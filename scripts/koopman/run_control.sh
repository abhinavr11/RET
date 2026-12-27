#!/usr/bin/env bash
# Steering as a control input for the GPT-OSS-20B Koopman experiment (KOOPMAN.md, section 6).
# Run from the repo root with the ret environment active, on one GPU. Every stage skips finished
# work, so after a timeout just submit the same command again.
#
#   bash scripts/koopman/run_control.sh excite      # generate with random steering, re-encode to z
#   bash scripts/koopman/run_control.sh fit         # fit B, held-out tests, reachability
#   bash scripts/koopman/run_control.sh closedloop  # steer to target clusters: RET's gradient, a vector, K and B
#   bash scripts/koopman/run_control.sh all
#
# Environment variables [defaults]:
#   CFG [configs/koopman/gptoss20b.yaml]   MODEL [<experiment_dir>/runs/N512_dense_linear_fixed_H32_s0]
#   PY [python]    FORCE_FIT [0: skip the fit if control.pt is newer than the steered data]
#   EXCITE_ARGS / FIT_ARGS / LOOP_ARGS [""]  extra flags, e.g. EXCITE_ARGS="--batch-size 32"
#     LOOP_ARGS="--budget 0.5 --n-prompts 256" steers with the edit size of the RET paper
set -euo pipefail

STAGE=${1:?usage: run_control.sh excite|fit|closedloop|all}
CFG=${CFG:-configs/koopman/gptoss20b.yaml}
PY=${PY:-python}
FORCE_FIT=${FORCE_FIT:-0}
EXCITE_ARGS=${EXCITE_ARGS:-}
FIT_ARGS=${FIT_ARGS:-}
LOOP_ARGS=${LOOP_ARGS:-}
EXP=$($PY -c "import yaml,sys; print((yaml.safe_load(open(sys.argv[1])) or {}).get('experiment_dir') or 'outputs/koopman/default')" "$CFG")
MODEL=${MODEL:-$EXP/runs/N512_dense_linear_fixed_H32_s0}
OUT=$EXP/control

log() { echo "[control] $(date '+%F %T') $*"; }

stage_excite() {
  log "excite"
  $PY scripts/koopman/steer_excite.py "$CFG" $EXCITE_ARGS
}

stage_fit() {
  if [ "$FORCE_FIT" != 1 ] && [ -f "$OUT/control_fit.md" ] && [ "$OUT/control_fit.md" -nt "$OUT/z/eval/meta.json" ]; then
    log "fit: done ($OUT/control_fit.md)"
    return
  fi
  log "fit"
  $PY scripts/koopman/fit_control.py "$CFG" --model "$MODEL" $FIT_ARGS
}

stage_closedloop() {
  log "closedloop"
  $PY scripts/koopman/steer_closed_loop.py "$CFG" $LOOP_ARGS
}

case $STAGE in
  excite) stage_excite ;;
  fit) stage_fit ;;
  closedloop) stage_closedloop ;;
  all) stage_excite; stage_fit; stage_closedloop ;;
  *) echo "unknown stage $STAGE (excite|fit|closedloop|all)" >&2; exit 1 ;;
esac
log "stage $STAGE done"
