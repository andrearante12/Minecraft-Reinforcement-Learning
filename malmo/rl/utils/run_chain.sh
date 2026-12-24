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
CLIENT_BASE="${CLIENT_BASE:-10040}"
BENCH_STEPS="${5:-50000}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
export MALMO_XSD_PATH="${MALMO_XSD_PATH:-$REPO/malmo/Schemas}"
# Same virtual display the clients run on (see malmo_up.sh).
export DISPLAY="${MALMO_DISPLAY:-:99}"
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

# A Malmo client serves exactly one env-server session. When the env server
# goes away -- killed between phases, or exiting when the trainer disconnects --
# the client is left believing a mission is still running and refuses every
# later one, with no way back. Every attempt tonight that reused clients across
# a phase boundary wedged, including one minutes after a clean smoke test on
# the same ports. So each phase gets freshly launched clients; the ~7 minutes
# that costs is far cheaper than losing the phase.
start_servers() {     # start_servers <level> [world_seeds] <logtag>
    local level="$1" seeds="${2:-}"
    kill_servers
    restart_clients || { log "could not rebuild clients"; return 1; }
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

# A Minecraft client that loses a mission mid-run stays wedged: it keeps its
# socket but refuses every later mission, and the trainer dies on reset. That
# killed three runs in one night, so a phase that exits non-zero gets the
# clients rebuilt once and is retried from its latest checkpoint.
restart_clients() {
    log "restarting Minecraft clients"
    ps -eo pid,args --no-headers | grep -E "MalmoMod|GradleStart|gradle-wrapper" \
        | grep -v grep | awk '{print $1}' | while read -r p; do kill -9 "$p" 2>/dev/null; done
    sleep 10
    local map
    map="$(bash "$REPO/malmo/rl/utils/malmo_up.sh" "$N" "$CLIENT_BASE" "$WORK")"
    local ports
    ports="$(echo "$map" | awk '{print $2}' | paste -sd, -)"
    if [ -z "$ports" ]; then log "client restart FAILED"; return 1; fi
    IFS=',' read -r -a MPORTS <<< "$ports"
    N=${#MPORTS[@]}
    log "clients back on $ports"
}

run_phase() {         # run_phase <logfile> <cmd...>; one retry with fresh clients
    local logfile="$1"; shift
    "$@" > "$logfile" 2>&1 && return 0
    log "phase failed (see $(basename "$logfile")); retrying once with fresh clients"
    start_servers 1 "" retry || return 1
    "$@" >> "$logfile" 2>&1
}

# ── Phase 1: warm-up ─────────────────────────────────────────────────────────
if [ ! -f "$WORK/.warm_done" ]; then
    start_servers 1 "" warm
    log "warm-up $WARM_STEPS steps, tag ${TAG}warm"
    run_phase "$WORK/train_${TAG}warm.log" \
        "$TPY" -u malmo/rl/training/train.py --env hunting_vision --algo dreamer_video \
        --fair --num-envs "$N" --base-port 9990 --demo-path "$DEMOS" \
        --pretrain-wm-steps 2000 --bc-pretrain-steps 2000 \
        --max-env-steps "$WARM_STEPS" --seed 0 --run-tag "${TAG}warm" \
        "${TRAIN_CFG[@]}"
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
    run_phase "$WORK/train_${TAG}bench.log" \
        "$TPY" -u malmo/rl/training/train.py --env hunting_vision --algo dreamer_video \
        --fair --num-envs "$N" --base-port 9990 --demo-path "$DEMOS" \
        --checkpoint "$WARM_CKPT" --max-env-steps "$BENCH_STEPS" \
        --seed 0 --run-tag "${TAG}bench" --cfg DEMO_BC_DECAY=False \
        "${TRAIN_CFG[@]}"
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
restart_clients || log "client rebuild before evaluation failed; trying anyway"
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
