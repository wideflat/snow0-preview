#!/usr/bin/env bash
# Evaluate one checkpoint on LIBERO-X: start a policy server and run LIBERO-X's own evaluation client against it, then aggregate.
#
# Usage:   scripts/eval_liberox.sh <pretrained_model-dir> <step-label> <quarters> <out-dir> <hf-cache-dir>
#   <pretrained_model-dir>  the files of Snow0-Preview-LIBEROX (or a `pretrained_model` folder of your own run)
#   <step-label>            six digits, a label for the checkpoint (080000 for the released weights)
#   <quarters>              which quarters of the all-task evaluation to run: distinct digits 0-3 in ascending order. 0123 = all 3,452 episodes, 01 = the first half
#                           (1,726 episodes: what the tables of the model card use), 0 = one quarter. The episodes of a quarter are identical to those in the all-task run.
#   <out-dir>               must not exist
#   <hf-cache-dir>          a Hugging Face cache that already holds microsoft/Florence-2-large at revision 21a599d4... (the server runs offline); see docs/REPRODUCE.md
#
# Run it on the host (it starts Docker containers itself) from the root of this repository, with two images built from this repository:
#   snow0-train    docker/Dockerfile.train   (the policy server: torch, lerobot and the model code)
#   snow0-liberox  docker/Dockerfile.liberox (LIBERO-X's evaluation client, Python 3.9, pinned to commit f5287264...)
# and `python3` on the host (standard library only; the plan and the aggregation are plain Python).
#
# What it does, in order (details in docs/REPRODUCE_LIBEROX.md):
#   1. copies the task files (`bddl`, `LEVEL5` paraphrases, initial states) and LIBERO-X's `eval_template.py` out of the client image, and applies the one logging patch
#      (`data/liberox_eval_template_steps.json`: it records the step at which an episode succeeded; the evaluation itself is unchanged). The template is checked by sha256 before and after.
#   2. plans the evaluation (`tools/liberox_eval_plan.py plan`): one episode per task, the initial state of each task cut from LIBERO-X's recorded ones, the Level-5 paraphrases assigned in rotation.
#   3. starts the policy server (`tools/liberox_serve.py`) and waits until it has loaded the checkpoint (no timeout shorter than 20 minutes).
#   4. runs the clients in waves (3 in parallel) with a step limit of 800, `--replan-steps 10` (the whole predicted chunk of 10 actions is executed) and the template's default image flip.
#   5. aggregates (`tools/liberox_eval_plan.py aggregate`): per level success rates for the step limit 800 and, derived from the recorded success step, for the limit 640 (the 500-episode check
#      in the model card used 640). It fails if any episode is missing or duplicated.
# Time: plan for roughly a day for all 3,452 episodes on one GPU machine with 4 vCPUs (our estimate from earlier runs; this script itself has not been timed). The model card's first half was run
# as two single-quarter jobs (`0` and `1`, on separate machines); `01` in one run covers the same episodes.
set -euo pipefail
if [ "$#" -ne 5 ]; then echo "usage: $0 <pretrained_model-dir> <step-label> <quarters> <out-dir> <hf-cache-dir>" >&2; exit 2; fi
CKPT="$(cd "$1" && pwd)"; STEP="$2"; QUARTERS="$3"; OUT="$4"; HF="$(cd "$5" && pwd)"
if [[ ! "$QUARTERS" =~ ^0?1?2?3?$ ]] || [ -z "$QUARTERS" ]; then echo "the quarters must be distinct digits from 0-3 in ascending order (0123 is the full run), got '$QUARTERS'" >&2; exit 2; fi
if [ -e "$OUT" ]; then echo "output directory $OUT already exists" >&2; exit 2; fi
REPO="$(pwd)"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"

TRAIN_IMAGE=snow0-train
ENV_IMAGE=snow0-liberox
SHARDS=3; PORT=8000; SEED=0; REPLAN=10; MAX_STEPS=800
LIBEROX_IN_IMAGE=/opt/LIBERO-X/libero/libero_x
TEMPLATE_IN_IMAGE=/opt/LIBERO-X/eval_template.py
TEMPLATE_SHA256=5ebd3224df0a4f350ffe1d2a3a2aa6e3574b779bf74a2cf08c78d0da3636a7f8          # eval_template.py of meituan/LIBERO-X at commit f5287264...
TEMPLATE_PATCHED_SHA256=62daf8b67a7232a05bb7c184d291ea2f874b37738424dac7ba4df506b3efb77a  # after data/liberox_eval_template_steps.json
EXPECTED_TASKS=LEVEL1=600,LEVEL2=600,LEVEL3=600,LEVEL4=826
SERVER_READY_MARK="liberox_serve: metadata: "
SRC="$OUT/libero_src"; EV="$OUT/ev"; PATCHED="$OUT/eval_template.patched.py"; DEPS="$OUT/deps"
mkdir -p "$SRC" "$DEPS"
export PYTHONDONTWRITEBYTECODE=1

# 1. task files and the patched template
docker run --rm -v "$SRC:/libero_src" "$ENV_IMAGE" bash -c "cp -r $LIBEROX_IN_IMAGE/bddl /libero_src/bddl && cp -r $LIBEROX_IN_IMAGE/LEVEL5 /libero_src/LEVEL5 && cp $TEMPLATE_IN_IMAGE /libero_src/eval_template.orig.py"
python3 -m tools.liberox_template_patch --template "$SRC/eval_template.orig.py" --patch data/liberox_eval_template_steps.json \
  --output "$PATCHED" --expect-before "$TEMPLATE_SHA256" --expect-after "$TEMPLATE_PATCHED_SHA256"

# 2. plan, and the initial states (cut and verified inside the client image, which has torch and LIBERO-X's files)
python3 -m tools.liberox_eval_plan plan --source "$SRC" --out "$EV" --shards "$SHARDS" --expected-tasks "$EXPECTED_TASKS" --quarters "$QUARTERS"
for command in cut verify; do
  docker run --rm -v "$OUT:/outputs" -v "$REPO:/work:ro" -w /work -e PYTHONPATH=/work:/opt/LIBERO-X "$ENV_IMAGE" \
    python -m tools.liberox_init_cut "$command" --manifest /outputs/ev/manifest.json --init-src "$LIBEROX_IN_IMAGE/init" --init-out /outputs/ev/init \
    --report "/outputs/init_${command}_report.json"
done

# 3. the policy server (the two small pip packages it needs go outside the frozen training environment)
docker run --rm -v "$DEPS:/deps" "$TRAIN_IMAGE" pip install --quiet --target /deps websockets msgpack
docker run -d --rm --gpus all --network host --shm-size=8g --name liberox_server -e PYTHONPATH=/work:/deps -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$CKPT:/ckpt:ro" -v "$HF:/root/.cache/huggingface" -v "$REPO:/work:ro" -v "$DEPS:/deps:ro" -w /work "$TRAIN_IMAGE" \
  python3 -m tools.liberox_serve --checkpoint /ckpt --host 127.0.0.1 --port "$PORT" --device cuda --seed "$SEED" > /dev/null
trap 'docker kill liberox_server >/dev/null 2>&1 || true' EXIT
for _ in $(seq 1 40); do      # 40 x 30 s = 20 minutes
  if docker logs liberox_server 2>&1 | grep -qF "$SERVER_READY_MARK"; then break; fi
  if ! docker ps --format '{{.Names}}' | grep -qx liberox_server; then echo "the policy server exited while loading the checkpoint" >&2; docker logs liberox_server >&2 || true; exit 1; fi
  sleep 30
done
if ! docker logs liberox_server 2>&1 | grep -qF "$SERVER_READY_MARK"; then echo "the policy server did not finish loading within 20 minutes" >&2; exit 1; fi

# 4. clients in waves; jobs.tsv has one line per client: wave, level, name, bddl root, prompt root (or -)
run_client() {   # $1 level  $2 client name  $3 bddl root (relative to ev)  $4 prompt root (relative to ev, or -)
  local extra=()
  if [ "$4" != - ]; then extra=(--level5-prompt-root "/outputs/ev/$4"); fi
  docker run --rm --gpus all --network host -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl -v "$OUT:/outputs" -v "$PATCHED:/opt/LIBERO-X/eval_template.py:ro" "$ENV_IMAGE" \
    python eval_template.py --host 127.0.0.1 --port "$PORT" --resize-size 256 --replan-steps "$REPLAN" --scene-group "$1" --load-mode init \
    --bddl-root "/outputs/ev/$3" --init-root /outputs/ev/init "${extra[@]}" --num-trials-per-task 1 --max-steps "$MAX_STEPS" --no-save-all-videos --seed "$SEED" \
    --video-out-path "/outputs/ev_out/$2" > "$OUT/client_$2.log" 2>&1
}
for wave in $(cut -f1 "$EV/jobs.tsv" | uniq); do
  pids=(); rc=0
  while IFS=$'\t' read -r -u 3 w lvl name root prompt; do          # descriptor 3, so that a client cannot consume the table
    if [ "$w" = "$wave" ]; then run_client "$lvl" "$name" "$root" "$prompt" & pids+=($!); fi
  done 3< "$EV/jobs.tsv"
  for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
  if [ "$rc" -ne 0 ]; then echo "a client of wave $wave failed (see $OUT/client_*.log)" >&2; exit 1; fi
  echo "wave $wave done"
done

# 5. aggregate
python3 -m tools.liberox_eval_plan aggregate --manifest "$EV/manifest.json" --results "$OUT/ev_out" --output "$OUT/summary_$STEP.json" --rows-output "$OUT/results_restored_$STEP.jsonl"
echo "done: $OUT/summary_$STEP.json"
