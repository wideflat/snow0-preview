#!/usr/bin/env bash
# Evaluate one checkpoint on every task of a plan and summarise: cut the plan into jobs, run each job with scripts/eval.sh, merge and count.
#
# Usage:   scripts/eval_plan.sh <pretrained_model-dir> <plan.json> <step> <task_classification.json> <output-dir>
#   <plan.json>                  data/s700_plan.json for the 700-task subset of our tables
#   <step>                       six digits, a label for the checkpoint (040000 for the released weights)
#   <task_classification.json>   the benchmark's table (libero/libero/benchmark/task_classification.json of LIBERO-plus)
#   <output-dir>                 must not exist
#
# Run it from the root of this repository inside the evaluation image, with the same environment as scripts/eval.sh (see its header).
# The jobs run one after another. Results: <output-dir>/merged.jsonl (one line per task) and <output-dir>/summary.json
# (the README's tables use the `oft_limit` figures). The first failing job stops the script.
set -euo pipefail
if [ "$#" -ne 5 ]; then echo "usage: $0 <pretrained_model-dir> <plan.json> <step> <task_classification.json> <output-dir>" >&2; exit 2; fi
CKPT="$1"; PLAN="$2"; STEP="$3"; CLASSIFICATION="$4"; OUT="$5"
if [ -e "$OUT" ]; then echo "output directory $OUT already exists" >&2; exit 2; fi
mkdir -p "$OUT/jobs"

python3 -m tools.eval_jobs --plan "$PLAN" --steps "$STEP" --max-tasks 100 --shard 0/1 --out "$OUT/jobs.json" > "$OUT/jobs.txt"
# one line per job: name|step|suite|[id,id,...]|n_tasks  (read on descriptor 3 so that a job cannot consume the list)
while IFS='|' read -r name step suite ids count <&3; do
  ids="${ids#\[}"; ids="${ids%\]}"
  echo "job $name: $suite, $count tasks"
  mkdir "$OUT/jobs/$name"
  LIBERO_PLUS_EPISODES_JSONL="$OUT/jobs/$name/episodes.jsonl" scripts/eval.sh "$CKPT" "$suite" "$ids" "$OUT/jobs/$name/lerobot_eval"
done 3< "$OUT/jobs.txt"

python3 -m tools.merge_eval_shards collect --jobs "$OUT/jobs.json" --root "$OUT/jobs" --out-dir "$OUT/collect"
python3 -m tools.merge_eval_shards merge --plan "$PLAN" --step "$STEP" --shard-dirs "$OUT/collect" --out "$OUT/merged.jsonl"
python3 -m tools.eval_libero_plus summarize --classification "$CLASSIFICATION" --results "$OUT/merged.jsonl" --plan "$PLAN" --out "$OUT/summary.json"
