#!/usr/bin/env bash
# Run the RAG services as plain user processes: no Docker, no sudo (TS§13.1).
#
# Usage: scripts/proc.sh {start|stop|status} {qdrant|redis|models|mcp|all}
#
# Ports are machine-wide, so there is exactly one instance of each service however many
# worktrees exist: binaries (tools/), data, pid and log files (data/run/) always live in the
# main checkout. Configs come from the checkout this script is run from.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
DATA="$ROOT/data"
RUN="$DATA/run"
SERVICES=(qdrant redis models mcp)

port_of() {
    case "$1" in
        qdrant) echo 6333 ;; redis) echo 6380 ;; models) echo 8081 ;; mcp) echo 8765 ;;
    esac
}

# Services whose task has not landed yet are skipped, not failed.
pending_task() {
    case "$1" in
        models) echo T-111 ;; mcp) echo T-115 ;; *) return 1 ;;
    esac
}

# A substring of /proc/<pid>/cmdline, so a reused pid is never mistaken for our process.
cmd_marker() {
    case "$1" in
        qdrant) echo "$ROOT/tools/qdrant" ;; redis) echo "redis-server" ;;
        models) echo "rag models" ;; mcp) echo "rag serve" ;;
    esac
}

health_timeout() { [[ "$1" == models ]] && echo 180 || echo 60; }

healthy() {
    case "$1" in
        qdrant) curl -fsS --max-time 2 "http://127.0.0.1:6333/readyz" >/dev/null 2>&1 ;;
        redis) [[ "$(redis-cli -h 127.0.0.1 -p 6380 ping 2>/dev/null)" == "PONG" ]] ;;
        models) curl -fsS --max-time 2 "http://127.0.0.1:8081/health" >/dev/null 2>&1 ;;
        mcp) (exec 3<>/dev/tcp/127.0.0.1/8765) 2>/dev/null ;;
    esac
}

pidfile() { echo "$RUN/$1.pid"; }
logfile() { echo "$RUN/$1.log"; }

# Print the pid if the service is running from our pid file, else return 1.
running_pid() {
    local f pid
    f="$(pidfile "$1")"
    [[ -f "$f" ]] || return 1
    pid="$(<"$f")"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -qF "$(cmd_marker "$1")" || return 1
    echo "$pid"
}

port_busy() { [[ -n "$(ss -ltnH "sport = :$1" 2>/dev/null)" ]]; }

launch() {
    local svc="$1" log
    log="$(logfile "$svc")"
    case "$svc" in
        qdrant)
            [[ -x "$ROOT/tools/qdrant" ]] \
                || { echo "qdrant: binary missing, run scripts/get-qdrant.sh" >&2; return 1; }
            mkdir -p "$DATA/qdrant/storage" "$DATA/qdrant/snapshots"
            (
                cd "$DATA/qdrant"
                exec nohup setsid env \
                    QDRANT__STORAGE__STORAGE_PATH="$DATA/qdrant/storage" \
                    QDRANT__STORAGE__SNAPSHOTS_PATH="$DATA/qdrant/snapshots" \
                    "$ROOT/tools/qdrant" --config-path "$REPO/config/qdrant.yaml"
            ) >>"$log" 2>&1 </dev/null &
            ;;
        redis)
            mkdir -p "$DATA/redis"
            # Redis checks `dir` while parsing the config, relative to the cwd: run from ROOT.
            (
                cd "$ROOT"
                exec nohup setsid redis-server "$REPO/config/redis.conf" --dir "$DATA/redis"
            ) >>"$log" 2>&1 </dev/null &
            ;;
    esac
    echo $! >"$(pidfile "$svc")"
}

start_one() {
    local svc="$1" pid port task deadline
    if task="$(pending_task "$svc")"; then
        echo "$svc: skipped (not implemented yet, see $task)"
        return 0
    fi
    if pid="$(running_pid "$svc")"; then
        echo "$svc: already running (pid $pid)"
        return 0
    fi
    rm -f "$(pidfile "$svc")"
    port="$(port_of "$svc")"
    if port_busy "$port"; then
        echo "$svc: port $port is already used by another process" >&2
        return 1
    fi
    mkdir -p "$RUN"
    launch "$svc"
    deadline=$((SECONDS + $(health_timeout "$svc")))
    until healthy "$svc"; do
        if ! running_pid "$svc" >/dev/null || ((SECONDS >= deadline)); then
            echo "$svc: failed to become healthy; last log lines:" >&2
            tail -n 20 "$(logfile "$svc")" >&2 || true
            stop_one "$svc" >/dev/null
            return 1
        fi
        sleep 0.5
    done
    echo "$svc: started (pid $(running_pid "$svc"), port $port)"
}

stop_one() {
    local svc="$1" pid i
    if ! pid="$(running_pid "$svc")"; then
        rm -f "$(pidfile "$svc")"
        echo "$svc: not running"
        return 0
    fi
    kill -TERM "$pid" 2>/dev/null || true
    for ((i = 0; i < 20; i++)); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
        echo "$svc: did not stop in 10 s, killed"
    fi
    rm -f "$(pidfile "$svc")"
    echo "$svc: stopped (pid $pid)"
}

status_one() {
    local svc="$1" pid task state health
    if task="$(pending_task "$svc")"; then
        printf '%-7s %-11s %-8s %-6s %s\n' "$svc" "n/a" "-" "$(port_of "$svc")" "not implemented ($task)"
        return 0
    fi
    if pid="$(running_pid "$svc")"; then
        state=running
        healthy "$svc" && health=healthy || health=unhealthy
    else
        state=stopped pid=- health=-
    fi
    printf '%-7s %-11s %-8s %-6s %s\n' "$svc" "$state" "$pid" "$(port_of "$svc")" "$health"
}

usage() {
    echo "usage: $0 {start|stop|status} {qdrant|redis|models|mcp|all}" >&2
    exit 2
}

main() {
    [[ $# -eq 2 ]] || usage
    local action="$1" target="$2" svc rc=0
    local -a targets
    case "$target" in
        all) targets=("${SERVICES[@]}") ;;
        qdrant | redis | models | mcp) targets=("$target") ;;
        *) usage ;;
    esac
    case "$action" in
        start) for svc in "${targets[@]}"; do start_one "$svc" || rc=1; done ;;
        stop)
            for ((i = ${#targets[@]} - 1; i >= 0; i--)); do stop_one "${targets[i]}" || rc=1; done
            ;;
        status)
            printf '%-7s %-11s %-8s %-6s %s\n' SERVICE STATE PID PORT HEALTH
            for svc in "${targets[@]}"; do status_one "$svc"; done
            ;;
        *) usage ;;
    esac
    return "$rc"
}

main "$@"
