#!/usr/bin/env bash
# malmo_up.sh — bring up N Minecraft clients and report the ports they ACTUALLY
# bound, one per line, as "slot port pid".
#
#   bash malmo/rl/utils/malmo_up.sh <count> <base_port> <logdir>
#
# Why this exists: launchClient.sh's -port is a request, not a guarantee. When a
# socket from a previous run is still in TIME_WAIT the Malmo mod silently binds
# the next free port, which cascades across clients started together, and a
# client that loses that race can end up listening on nothing at all. Trusting
# -port cost several hours of wedged evaluations, so this launches clients one
# at a time, waits for each to bind, and prints the real map.
set -u
COUNT="${1:-3}"
BASE="${2:-10040}"
LOGDIR="${3:-/tmp/malmo_logs}"
mkdir -p "$LOGDIR"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MC="$REPO/malmo/Minecraft"
export MALMO_XSD_PATH="${MALMO_XSD_PATH:-$REPO/malmo/Schemas}"

# Run the clients on a virtual X display by default. On a real desktop session
# the screen eventually locks, the compositor stops servicing the GL context,
# and Minecraft's render thread stalls: the integrated server reaches
# WAITING_FOR_AGENTS_TO_ASSEMBLE and the client sits in WAITING_FOR_SERVER_READY
# forever, which surfaces as "Failed to find an available client". Everything
# works while someone is at the machine and nothing works overnight. Xvfb has no
# lock screen. Set MALMO_DISPLAY=:0 to use the real desktop instead.
export DISPLAY="${MALMO_DISPLAY:-:99}"
if [ "$DISPLAY" != ":0" ] && ! xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then
    echo "starting Xvfb on $DISPLAY" >&2
    nohup Xvfb "$DISPLAY" -screen 0 1280x720x24 > "$LOGDIR/xvfb.log" 2>&1 &
    sleep 5
fi

bound_ports() { ss -ltn 2>/dev/null | grep -oE '\*:1[0-9]{4}' | tr -d '*:' | sort -u; }

for i in $(seq 0 $((COUNT - 1))); do
    before="$(bound_ports)"
    want=$((BASE + i * 10))          # spaced out so a +1 fallback cannot collide
    log="$LOGDIR/mc_slot${i}.log"
    ( cd "$MC" && nohup ./launchClient.sh -port "$want" > "$log" 2>&1 & )

    got=""
    for _ in $(seq 1 90); do         # up to 6 minutes per client
        sleep 4
        after="$(bound_ports)"
        new="$(comm -13 <(echo "$before") <(echo "$after"))"
        if [ -n "$new" ]; then
            got="$(echo "$new" | head -1)"
            break
        fi
    done

    if [ -z "$got" ]; then
        echo "slot $i FAILED (requested $want, see $log)" >&2
        continue
    fi

    # The socket binds well before the mod will accept a mission. Starting an
    # env server in that window makes the client refuse every mission that
    # follows and it never recovers, so wait for the mod to report DORMANT.
    ready=""
    for _ in $(seq 1 90); do
        if grep -aq "CLIENT enter state: DORMANT" "$log" 2>/dev/null; then ready=1; break; fi
        sleep 4
    done
    if [ -z "$ready" ]; then
        echo "slot $i bound $got but never reached DORMANT (see $log)" >&2
        continue
    fi
    pid="$(ss -ltnp 2>/dev/null | grep -oE "\*:$got[^0-9].*pid=[0-9]+" | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)"
    echo "$i $got ${pid:-?}"
done
