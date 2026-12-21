#!/usr/bin/env bash
# OOD ladder + extra seeds for the GPT-OSS-20B Koopman experiment (KOOPMAN.md, section 5).
# Run from the repo root with the ret environment active. Every stage skips finished work,
# so a stage can simply be resubmitted after a timeout.
#
#   bash scripts/koopman/run_ood.sh data      # build the OOD datasets (GPU; generation runs in $VLLM_PY)
#   bash scripts/koopman/run_ood.sh export    # z for each OOD set (GPU; GPT-OSS up to layer 11)
#   bash scripts/koopman/run_ood.sh seeds     # baselines + deep Koopman sweep for the extra seeds
#   bash scripts/koopman/run_ood.sh eval      # level 0 (+ refit control), every OOD level, then summary
#   bash scripts/koopman/run_ood.sh summary   # only rebuild eval/ood/ from finished evals
#   bash scripts/koopman/run_ood.sh all       # data, export, seeds, eval
#
# Environment variables [defaults]:
#   CFG [configs/koopman/gptoss20b.yaml]      CKPT [GPT-OSS L11 RET checkpoint_final.pt]
#   SETS ["numina_high numina_t1 mmlu numina_ref tinystories"]
#   OOD_DATA [data/ood]                       ZROOT [<data.z_dir>_ood]
#   SEEDS ["1 2"]  NS ["256 512 1024"]  HS ["1 8 32"]   (extra seeds; seed 0 already exists)
#   PY [python]    VLLM_PY [~/venvs/vllm/bin/python]    FORCE_EVAL [0: skip evals already written]
#   GEN_ONLY [1]   score tokens after the prompt only -> eval/<split>_gen_*, eval/ood_gen (0: all tokens -> eval/ood)
#   GEN_ARGS [""]  extra prepare_ood.py flags, e.g. "--gpu-memory-utilization 0.7 --max-num-seqs 128"
set -euo pipefail

STAGE=${1:?usage: run_ood.sh data|export|seeds|eval|summary|all}
CFG=${CFG:-configs/koopman/gptoss20b.yaml}
CKPT=${CKPT:-outputs/GptOss20B/numina_math/ret_jepa_auth_l11/checkpoint_final.pt}
SETS=${SETS:-"numina_high numina_t1 mmlu numina_ref tinystories"}
OOD_DATA=${OOD_DATA:-data/ood}
SEEDS=${SEEDS:-"1 2"}
NS=${NS:-"256 512 1024"}
HS=${HS:-"1 8 32"}
PY=${PY:-python}
VLLM_PY=${VLLM_PY:-$HOME/venvs/vllm/bin/python}
FORCE_EVAL=${FORCE_EVAL:-0}
GEN_ARGS=${GEN_ARGS:-}
GEN_ONLY=${GEN_ONLY:-1}
if [ "$GEN_ONLY" = 1 ]; then PFX=gen_; ID_TAG=gen_id; EXCL=true; else PFX=""; ID_TAG=""; EXCL=false; fi

cfg_get() {  # dotted key from the Koopman config
  $PY -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])) or {}
for k in sys.argv[2].split('.'): c=(c or {}).get(k)
print(c if c is not None else sys.argv[3])" "$CFG" "$1" "$2"
}
EXP=$(cfg_get experiment_dir outputs/koopman/default)
ZDIR=$(cfg_get data.z_dir "")
SPLIT=$(cfg_get eval.split test)
ZROOT=${ZROOT:-${ZDIR%/}_ood}

stage_data() {
  if [ ! -x "$VLLM_PY" ]; then
    echo "[ood] VLLM_PY=$VLLM_PY not found (python of the environment with vllm installed)" >&2
    exit 1
  fi
  "$VLLM_PY" scripts/koopman/prepare_ood.py --out-dir "$OOD_DATA" --sets $SETS $GEN_ARGS
}

stage_export() {
  for s in $SETS; do
    if [ -f "$ZROOT/$s/val/meta.json" ] && [ -f "$ZROOT/$s/test/meta.json" ]; then
      echo "[ood] export $s: done"
      continue
    fi
    extra=()
    [ "$s" = tinystories ] && extra=(data.scaffolding=chatify)  # raw stories, wrapped as a user message
    echo "[ood] $(date '+%F %T') export $s"
    $PY scripts/koopman/export_z.py --checkpoint "$CKPT" --out-dir "$ZROOT/$s" --splits val test \
      --max-docs val=200 test=1000 --data-override "data.local_dir=$OOD_DATA/$s" ${extra[@]+"${extra[@]}"}
  done
}

stage_seeds() {
  for sd in $SEEDS; do
    echo "[ood] $(date '+%F %T') baselines seed $sd"
    $PY scripts/koopman/fit_baselines.py "$CFG" "train.seed=$sd" "baselines.mlp.hidden_dims=[512]" \
      --only dmd,edmd,mlp,direct
  done
  SEEDS="$SEEDS" NS="$NS" HS="$HS" DECODERS=linear_fixed PYTHON="$PY" bash scripts/koopman/sweep.sh "$CFG"
}

run_eval() {  # run_eval <tag or ""> [overrides / flags ...]
  local tag=$1
  shift
  local dir="$EXP/eval/$SPLIT${tag:+_$tag}"
  if [ "$FORCE_EVAL" != 1 ] && [ -f "$dir/summary_seeds.md" ]; then
    echo "[ood] eval ${tag:-level 0}: done ($dir)"
    return
  fi
  echo "[ood] $(date '+%F %T') eval ${tag:-level 0}"
  $PY scripts/koopman/eval_horizon.py "$CFG" "data.exclude_prompt=$EXCL" "$@" ${tag:+--tag "$tag"}
}

stage_summary() {
  $PY scripts/koopman/ood_summary.py "$CFG" --prefix "$PFX" --tags $SETS
}

stage_eval() {
  run_eval "$ID_TAG"                                          # level 0: every model and seed, spectrum analysis
  run_eval "${PFX}idrefit" eval.refit_split=val --no-analysis # control: K refit on 200 in-distribution val docs
  for s in $SETS; do
    run_eval "$PFX$s" "eval.z_dir=$ZROOT/$s" eval.refit_split=val --no-analysis
  done
  stage_summary
}

case $STAGE in
  data) stage_data ;;
  export) stage_export ;;
  seeds) stage_seeds ;;
  eval) stage_eval ;;
  summary) stage_summary ;;
  all) stage_data; stage_export; stage_seeds; stage_eval ;;
  *) echo "unknown stage $STAGE (data|export|seeds|eval|summary|all)" >&2; exit 1 ;;
esac
echo "[ood] $(date '+%F %T') stage $STAGE done"
