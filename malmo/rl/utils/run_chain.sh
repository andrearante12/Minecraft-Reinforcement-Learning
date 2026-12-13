#!/usr/bin/env bash
# run_chain.sh — warm-up -> benchmark -> evaluation, unattended.
#
#   bash malmo/rl/utils/run_chain.sh <tag> <malmo_ports_csv> <workdir> [warm_steps] [bench_steps]
#
# Env servers exit when the training process disconnects, so each phase gets a
# fresh set pointed at the same (already running) Minecraft clients. Minecraft
# clients are NOT restarted: bring them up once with malmo_up.sh and pass the
# ports they actually bound.
#
# Everything the experiment changes about the reward lives in $MALMO_CFG and is
# passed to BOTH processes: the env server computes the reward, the trainer logs
# it, and a mismatch between them is silent.
set -u
TAG="${1:?tag}"
PORTS_CSV="${2:?comma-separated malmo ports}"
WORK="${3:?workdir}"
WARM_STEPS="${4:-20000}"
BENCH_STEPS="${5:-50000}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
export MALMO_XSD_PATH="${MALMO_XSD_PATH:-$REPO/malmo/Schemas}"
MPY=/home/andre/miniconda3/envs/malmo/bin/python
TPY=/home/andre/miniconda3/envs/train_env/bin/python
DEMOS="${DEMOS:-malmo/demos/hunting_vision_cow_L1}"
CFG_ENV="${MALMO_CFG:-}"
mkdir -p "$WORK"

IFS=',' read -r -a MPORTS <<< "$PORTS_CSV"
N=${#MPORTS[@]}

# --cfg flags for the trainer, mirroring MALMO_CFG
TRAIN_CFG=()
if [ -n "$CFG_ENV" ]; then
    IFS=',' read -r -a KVS <<< "$CFG_ENV"
    for kv in "${KVS[@]}"; do TRAIN_CFG+=(--cfg "$kv"); done
fi

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/chain.log"; }

kill_servers() {
    ps -eo pid,args --no-headers | grep "env_server.py" | grep -v grep \
        | awk '{print $1}' | while read -r p; do kill -9 "$p" 2>/dev/null; done
    sleep 3
}

start_servers() {     # start_servers <level> [world_seeds]
    local level="$1" seeds="${2:-}"
    kill_servers
    for i in $(seq 0 $((N - 1))); do
        local ep=$((9990 + i)) mp="${MPORTS[$i]}"
        ( cd "$REPO" && MALMO_HUNT_LEVEL="$level" MALMO_CFG="$CFG_ENV" \
            ${seeds:+MALMO_WORLD_SEEDS=$seeds} \
            nohup "$MPY" -u malmo/rl/envs/env_server.py --env hunting_vision \
            --port "$ep" --malmo-port "$mp" > "$WORK/es_${ep}_$3.log" 2>&1 & )
        sleep 3
    done
    sleep 12
    log "env servers up ($(ss -ltn 2>/dev/null | grep -cE '999[0-9]') listening), level=$level seeds=${seeds:-mix}"
}

newest_ckpt() {       # newest checkpoint whose name contains $1
    ls -t "$REPO"/malmo/rl/checkpoints/*"$1"*.pt 2>/dev/null | head -1
}

# ── Phase 1: warm-up ─────────────────────────────────────────────────────────
if [ ! -f "$WORK/.warm_done" ]; then
    start_servers 1 "" warm
    log "warm-up $WARM_STEPS steps, tag ${TAG}warm"
    "$TPY" -u malmo/rl/training/train.py --env hunting_vision --algo dreamer_video \
        --fair --num-envs "$N" --base-port 9990 --demo-path "$DEMOS" \
        --pretrain-wm-steps 2000 --bc-pretrain-steps 2000 \
        --max-env-steps "$WARM_STEPS" --seed 0 --run-tag "${TAG}warm" \
        "${TRAIN_CFG[@]}" > "$WORK/train_${TAG}warm.log" 2>&1
    log "warm-up exited ($?)"
    touch "$WORK/.warm_done"
fi

WARM_CKPT="$(newest_ckpt "${TAG}warm")"
log "warm checkpoint: ${WARM_CKPT:-NONE}"
[ -z "$WARM_CKPT" ] && { log "no warm checkpoint, stopping"; exit 1; }

# ── Phase 2: benchmark ───────────────────────────────────────────────────────
if [ ! -f "$WORK/.bench_done" ]; then
    start_servers 1 "" bench
    log "benchmark $BENCH_STEPS steps from $(basename "$WARM_CKPT")"
    "$TPY" -u malmo/rl/training/train.py --env hunting_vision --algo dreamer_video \
        --fair --num-envs "$N" --base-port 9990 --demo-path "$DEMOS" \
        --checkpoint "$WARM_CKPT" --max-env-steps "$BENCH_STEPS" \
        --seed 0 --run-tag "${TAG}bench" --cfg DEMO_BC_DECAY=False \
        "${TRAIN_CFG[@]}" > "$WORK/train_${TAG}bench.log" 2>&1
    log "benchmark exited ($?)"
    touch "$WORK/.bench_done"
fi

BENCH_CKPT="$(newest_ckpt "${TAG}bench")"
log "bench checkpoint: ${BENCH_CKPT:-NONE}"
[ -z "$BENCH_CKPT" ] && { log "no bench checkpoint, stopping"; exit 1; }

# ── Phase 3: evaluation, one world per client, in parallel ───────────────────
OUT="$REPO/malmo/docs/world_model/results/m5_guided/eval/$TAG"
mkdir -p "$OUT"
WORLDS=("" "plains" "forest")
NAMES=(trainmix plains forest)
kill_servers
for i in $(seq 0 $((N - 1))); do
    ep=$((9990 + i)); mp="${MPORTS[$i]}"; seeds="${WORLDS[$i]}"
    ( cd "$REPO" && MALMO_HUNT_LEVEL=1 MALMO_CFG="$CFG_ENV" \
        ${seeds:+MALMO_WORLD_SEEDS=$seeds} \
        nohup "$MPY" -u malmo/rl/envs/env_server.py --env hunting_vision \
        --port "$ep" --malmo-port "$mp" > "$WORK/es_${ep}_eval.log" 2>&1 & )
    sleep 3
done
sleep 12
log "evaluating $(basename "$BENCH_CKPT")"
for i in $(seq 0 $((N - 1))); do
    ep=$((9990 + i)); name="${NAMES[$i]}"
    ( cd "$REPO" && nohup "$TPY" -u malmo/rl/evaluation/evaluate_hunting.py \
        --algo dreamer_video --checkpoint "$BENCH_CKPT" --episodes 10 \
        --port "$ep" --csv "$OUT/greedy_${name}.csv" \
        "${TRAIN_CFG[@]}" > "$WORK/eval_${TAG}_${name}.log" 2>&1 & )
    sleep 4
done
while pgrep -f "evaluate_hunting.py" > /dev/null; do sleep 30; done
log "evaluation done -> $OUT"
log "CHAIN COMPLETE for $TAG"
