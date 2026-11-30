#!/usr/bin/env bash
# Submit an experiment to Slurm: per task, one job array that trains the
# grid's runs not yet in the store, then one report job once every array
# has finished.
#
#   scripts/slurm.sh [--experiment E (experiments/alps.yaml)] [--tasks "parrot cameraman"]
#                    [--cpus C (8)] [--mem-per-cpu M (3G)] [--time T (24:00:00)]
#                    [--partition P] [--store S] [--fresh] [--plan] [key=value ...]
#
# Each array task gets C cores and runs C training runs at once, one per core
# (one thread each); an array has ceil(runs / C) tasks. Only the runs not in
# the store are submitted: they are listed in slurm/todo/ when the jobs are
# queued, and the array's tasks split that list. If every run is in the
# store, only the report job is submitted. Every run checkpoints every 10
# minutes, so resubmitting after a job is killed resumes where it stopped.
#
# --partition, --cpus, --mem-per-cpu and --time are passed to sbatch: set them
# for your cluster (by default Slurm's own default partition is used).
# Anything else sbatch needs (an account, a QOS, ...) goes in SBATCH_EXTRA,
# e.g. SBATCH_EXTRA="--account=myproject". --plan prints the jobs it would
# submit without submitting anything. Logs: slurm/logs/.
#
# Environment: PYTHON (default .venv/bin/python), SBATCH_EXTRA (extra sbatch flags).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1

EXPERIMENT=experiments/alps.yaml TASKS="" CPUS=8 MEM=3G TIME=24:00:00 PARTITION=""
STORE="" FRESH="" PLAN="" OV=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) EXPERIMENT=$2; shift 2;;
    --tasks) TASKS=$2; shift 2;;
    --cpus) CPUS=$2; shift 2;;
    --mem-per-cpu) MEM=$2; shift 2;;
    --time) TIME=$2; shift 2;;
    --partition) PARTITION=$2; shift 2;;
    --store) STORE=${2%/}; shift 2;;
    --fresh) FRESH=--fresh; shift;;
    --plan) PLAN=1; shift;;
    -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0"; exit 0;;
    *=*) OV+=("$1"); shift;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[[ -f "$EXPERIMENT" ]] || { echo "no experiment config $EXPERIMENT" >&2; exit 2; }
ST=(); [[ -n "$STORE" ]] && ST=(--store "$STORE")
OVS=("${OV[@]+"${OV[@]}"}")
EXP=(--experiment "$EXPERIMENT" "${ST[@]+"${ST[@]}"}")
read -r -a TASK_LIST <<< "$("$PY" -m alps show tasks "${EXP[@]}" ${TASKS:+--tasks "$TASKS"})"
(( ${#TASK_LIST[@]} > 0 )) || { echo "no tasks" >&2; exit 2; }
TASKS="${TASK_LIST[*]}"

# The images must be on disk before anything is queued (compute nodes may have no internet).
"$PY" scripts/fetch_data.py

q() { printf '%q ' "$@"; }
mkdir -p slurm/logs
SB=(sbatch --parsable -N 1 -n 1 -t "$TIME" --mem-per-cpu "$MEM")
[[ -n "$PARTITION" ]] && SB+=(-p "$PARTITION")
# shellcheck disable=SC2206
[[ -n "${SBATCH_EXTRA:-}" ]] && SB+=($SBATCH_EXTRA)
ENVV="--export=ALL,PYTHONPATH=$PYTHONPATH,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=1"
STAMP=$(date +%Y%m%d-%H%M%S)
if [[ -n "$PLAN" ]]; then TODO_DIR=$(mktemp -d); echo "plan (nothing is submitted):" >&2
else TODO_DIR=slurm/todo; fi

submit() {  # name, dependency ("" or afterok:a:b...), cpus, command, what, [extra sbatch args...] -> job id
  local args=("${SB[@]}" -J "$1" -c "$3" "$ENVV" -o "slurm/logs/%x-%j.out") id
  [[ -n "$2" ]] && args+=(--dependency="$2" --kill-on-invalid-dep=yes)
  args+=("${@:6}" --wrap "$4")
  if [[ -n "$PLAN" ]]; then
    echo "  $(q "${args[@]}")" >&2
    id=$1
  else
    id=$("${args[@]}")
  fi
  printf '  %-24s %s\n' "$1" "$5" >&2
  echo "$id"
}

IDS=()
for t in "${TASK_LIST[@]}"; do
  if [[ -n "$FRESH" ]]; then
    n=$("$PY" -m alps grid "${EXP[@]}" --task "$t" --count "${OVS[@]+"${OVS[@]}"}"); src=()
  else
    todo=$TODO_DIR/$t-$STAMP.json
    n=$("$PY" -m alps grid "${EXP[@]}" --task "$t" --todo-out "$todo" "${OVS[@]+"${OVS[@]}"}")
    src=(--todo "$todo")
  fi
  (( n > 0 )) || { echo "  $t: every run is in the store" >&2; continue; }
  jobs=$(( (n + CPUS - 1) / CPUS ))
  IDS+=("$(submit "alps-$t-grid" "" "$CPUS" \
    "$(q "$PY" -m alps grid "${EXP[@]}" --task "$t" "${src[@]+"${src[@]}"}" $FRESH "${OVS[@]+"${OVS[@]}"}") --shard \$SLURM_ARRAY_TASK_ID/$jobs" \
    "$n runs, $jobs x $CPUS cpus" --array="0-$((jobs - 1))" -o "slurm/logs/%x-%A_%a.out")")
done
dep=""; if (( ${#IDS[@]} > 0 )); then dep="afterok:$(IFS=:; echo "${IDS[*]}")"; fi
submit "alps-report" "$dep" 4 \
  "$(q "$PY" -m alps report "${EXP[@]}" --tasks "$TASKS" "${OVS[@]+"${OVS[@]}"}")" \
  "the report, after the grids" > /dev/null
if [[ -n "$PLAN" ]]; then rm -rf "$TODO_DIR"; else echo "logs: slurm/logs/" >&2; fi
