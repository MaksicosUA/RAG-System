#!/usr/bin/env bash
# Run the RAG services as plain user processes: no Docker, no sudo (TS§13.1).
#
# Usage: scripts/proc.sh {start|stop|status} {qdrant|redis|models|mcp|watch|all}
#
# Ports are machine-wide, so there is exactly one instance of each service however many
# worktrees exist: binaries (tools/), data, pid and log files (data/run/) always live in the
# main checkout. Configs come from the checkout this script is run from.
#
# For tests only, these environment variables run an isolated instance next to the real one:
#   RAG_PROC_DATA              data directory (default: <main checkout>/data)
#   RAG_QDRANT_HTTP_PORT       default 6333
#   RAG_QDRANT_GRPC_PORT       default 6334
#   RAG_REDIS_PORT             default 6380
#   RAG_MODELS_PORT            default 8081 (passed to `rag models` as RAG__MODEL_SERVER__PORT)
#   RAG_MCP_PORT               default 8765 (passed to `rag serve` as RAG__MCP__PORT)
#   RAG_PROC_HEALTH_TIMEOUT    seconds to wait for health (default 60, models 180)
#
# RAG_PROC_SKIP="models ..." leaves services out of `all` (a machine without the `models` group
# or GPU can still start Qdrant and Redis).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
DATA="${RAG_PROC_DATA:-$ROOT/data}"
RUN="$DATA/run"
SERVICES=(qdrant redis models mcp watch)

QDRANT_HTTP_PORT="${RAG_QDRANT_HTTP_PORT:-6333}"
QDRANT_GRPC_PORT="${RAG_QDRANT_GRPC_PORT:-6334}"
REDIS_PORT="${RAG_REDIS_PORT:-6380}"
MODELS_PORT="${RAG_MODELS_PORT:-8081}"
MCP_PORT="${RAG_MCP_PORT:-8765}"

# Every port a service listens on. All of them must be free before start and owned by the
# service's own process for it to count as healthy. The watcher listens on none.
ports_of() {
    case "$1" in
        qdrant) echo "$QDRANT_HTTP_PORT $QDRANT_GRPC_PORT" ;;
        redis) echo "$REDIS_PORT" ;; models) echo "$MODELS_PORT" ;; mcp) echo "$MCP_PORT" ;;
        watch) echo "" ;;
    esac
}

ports_label() { local p; p="$(ports_of "$1")"; p="${p// /,}"; echo "${p:--}"; }

# Services whose task has not landed yet are skipped, not failed (none at the moment).
pending_task() {
    case "$1" in
        *) return 1 ;;
    esac
}

health_timeout() {
    if [[ -n "${RAG_PROC_HEALTH_TIMEOUT:-}" ]]; then
        echo "$RAG_PROC_HEALTH_TIMEOUT"
    elif [[ "$1" == models ]]; then
        echo 180
    else
        echo 60
    fi
}

# Every probe is bounded: a service that accepts connections but never answers must not
# stall start/status.
probe() {
    case "$1" in
        qdrant)
            timeout 2 curl -fsS --max-time 2 "http://127.0.0.1:$QDRANT_HTTP_PORT/readyz" \
                >/dev/null 2>&1
            ;;
        redis)
            [[ "$(timeout 2 redis-cli -h 127.0.0.1 -p "$REDIS_PORT" ping 2>/dev/null)" == "PONG" ]]
            ;;
        models) timeout 2 curl -fsS --max-time 2 "http://127.0.0.1:$MODELS_PORT/health" >/dev/null 2>&1 ;;
        mcp) timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$MCP_PORT" 2>/dev/null ;;
        # `rag watch --ready-file` writes its pid there once it polls (ADR-013).
        watch) [[ "$(cat "$RUN/watch.ready" 2>/dev/null)" == "$(running_pid watch)" ]] ;;
    esac
}

# True if process $2 itself listens on every port of service $1. A probe alone is not enough:
# Qdrant keeps serving HTTP when another process holds its gRPC port.
owns_ports() {
    local svc="$1" pid="$2" port
    for port in $(ports_of "$svc"); do
        ss -ltnpH "sport = :$port" 2>/dev/null | grep -q "pid=$pid," || return 1
    done
}

healthy() {
    local pid
    pid="$(running_pid "$1")" || return 1
    probe "$1" && owns_ports "$1" "$pid"
}

# Kernel start time of a process (field 22 of /proc/<pid>/stat), stable for its lifetime.
start_time() {
    local stat
    stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
    stat="${stat##*) }" # drop "pid (comm) "; comm may contain spaces
    awk '{ print $20 }' <<<"$stat"
}

pidfile() { echo "$RUN/$1.pid"; }
logfile() { echo "$RUN/$1.log"; }

# True while process $1 is alive and still the one that started at kernel time $2.
same_process() {
    kill -0 "$1" 2>/dev/null && [[ "$(start_time "$1")" == "$2" ]]
}

# Print the pid if the process recorded in our pid file is still the one we started, else
# return 1. The pid file holds "<pid> <start time>": the kernel sets the start time at fork and
# keeps it across exec, so the pair identifies our process for its whole life, from the first
# instant (before the service has even rewritten its command line) to exit, and a pid reused
# for another process never matches.
running_pid() {
    local f pid started
    f="$(pidfile "$1")"
    [[ -f "$f" ]] || return 1
    read -r pid started <"$f" || true
    [[ "$pid" =~ ^[0-9]+$ && "$started" =~ ^[0-9]+$ ]] || return 1
    same_process "$pid" "$started" || return 1
    echo "$pid"
}

# Wait until the service is healthy; fail if its process dies or the timeout expires.
wait_healthy() {
    local svc="$1" deadline
    deadline=$((SECONDS + $(health_timeout "$svc")))
    until healthy "$svc"; do
        if ! running_pid "$svc" >/dev/null || ((SECONDS >= deadline)); then
            return 1
        fi
        sleep 0.5
    done
}

busy_ports() {
    local port busy=()
    for port in $(ports_of "$1"); do
        [[ -z "$(ss -ltnH "sport = :$port" 2>/dev/null)" ]] || busy+=("$port")
    done
    echo "${busy[*]}"
}

# Children get `9>&-`: they must not inherit the proc.lock descriptor (see main), or they would
# hold the lock for their whole lifetime.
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
                    QDRANT__SERVICE__HTTP_PORT="$QDRANT_HTTP_PORT" \
                    QDRANT__SERVICE__GRPC_PORT="$QDRANT_GRPC_PORT" \
                    "$ROOT/tools/qdrant" --config-path "$REPO/config/qdrant.yaml"
            ) >>"$log" 2>&1 </dev/null 9>&- &
            ;;
        redis)
            mkdir -p "$DATA/redis"
            # Redis checks `dir` while parsing the config, relative to the cwd: run from ROOT.
            (
                cd "$ROOT"
                exec nohup setsid redis-server "$REPO/config/redis.conf" \
                    --dir "$DATA/redis" --port "$REDIS_PORT"
            ) >>"$log" 2>&1 </dev/null 9>&- &
            ;;
        models)
            # The checkout's own environment (`uv sync --group models`), run directly rather
            # than through `uv run`: the pid file must name the process that owns the port.
            # Weights and caches are in the main checkout's data/ (`make models-fetch`).
            [[ -x "$REPO/.venv/bin/rag" ]] \
                || { echo "models: no $REPO/.venv, run uv sync --group models" >&2; return 1; }
            (
                cd "$REPO"
                exec nohup setsid env RAG__MODEL_SERVER__PORT="$MODELS_PORT" \
                    "$REPO/.venv/bin/rag" models
            ) >>"$log" 2>&1 </dev/null 9>&- &
            ;;
        mcp)
            # Like models: the checkout's own environment, so the pid file names the process
            # that owns the port. It needs no GPU; it calls the model server over HTTP.
            [[ -x "$REPO/.venv/bin/rag" ]] \
                || { echo "mcp: no $REPO/.venv, run uv sync" >&2; return 1; }
            (
                cd "$REPO"
                exec nohup setsid env RAG__MCP__PORT="$MCP_PORT" "$REPO/.venv/bin/rag" serve
            ) >>"$log" 2>&1 </dev/null 9>&- &
            ;;
        watch)
            # Auto-reindex (ADR-013): polls the sources and runs incremental ingest. It reaches
            # the model server and Qdrant over HTTP when it indexes, so it starts without them.
            [[ -x "$REPO/.venv/bin/rag" ]] \
                || { echo "watch: no $REPO/.venv, run uv sync" >&2; return 1; }
            rm -f "$RUN/watch.ready"
            (
                cd "$REPO"
                exec nohup setsid "$REPO/.venv/bin/rag" watch --ready-file "$RUN/watch.ready"
            ) >>"$log" 2>&1 </dev/null 9>&- &
            ;;
    esac
    local pid=$! started
    # The child may not have exec'ed yet; its start time is fixed at fork, so this is stable.
    started="$(start_time "$pid")" || started=0
    echo "$pid $started" >"$(pidfile "$svc")"
}

start_one() {
    local svc="$1" pid task busy ports
    if task="$(pending_task "$svc")"; then
        echo "$svc: skipped (not implemented yet, see $task)"
        return 0
    fi
    if pid="$(running_pid "$svc")"; then
        if wait_healthy "$svc"; then
            echo "$svc: already running (pid $pid)"
            return 0
        fi
        echo "$svc: running (pid $pid) but not healthy; last lines of $(logfile "$svc"):" >&2
        tail -n 20 "$(logfile "$svc")" >&2 || true
        echo "$svc: to restart: scripts/proc.sh stop $svc && scripts/proc.sh start $svc" >&2
        return 1
    fi
    rm -f "$(pidfile "$svc")"
    busy="$(busy_ports "$svc")"
    if [[ -n "$busy" ]]; then
        echo "$svc: port(s) ${busy// /, } already used by another process" >&2
        return 1
    fi
    mkdir -p "$RUN"
    launch "$svc"
    if ! wait_healthy "$svc"; then
        echo "$svc: failed to become healthy (ports $(ports_label "$svc")); last log lines:" >&2
        tail -n 20 "$(logfile "$svc")" >&2 || true
        stop_one "$svc" >/dev/null
        return 1
    fi
    ports="$(ports_of "$svc")"
    echo "$svc: started (pid $(running_pid "$svc")${ports:+, port $(ports_label "$svc")})"
}

# Every signal goes out only after re-checking pid + start time, so a pid the kernel hands to
# another process while we wait is never signalled. (The check and kill(2) are still two steps;
# the remaining window is microseconds, and bash has no pidfd to close it.)
stop_one() {
    local svc="$1" pid started i
    if ! pid="$(running_pid "$svc")"; then
        rm -f "$(pidfile "$svc")"
        echo "$svc: not running"
        return 0
    fi
    read -r _ started <"$(pidfile "$svc")"
    same_process "$pid" "$started" && kill -TERM "$pid" 2>/dev/null || true
    for ((i = 0; i < 20; i++)); do
        same_process "$pid" "$started" || break
        sleep 0.5
    done
    if same_process "$pid" "$started"; then
        kill -KILL "$pid" 2>/dev/null || true
        echo "$svc: did not stop in 10 s, killed"
    fi
    rm -f "$(pidfile "$svc")"
    echo "$svc: stopped (pid $pid)"
}

STATUS_FMT='%-7s %-11s %-8s %-10s %s\n'

status_one() {
    local svc="$1" pid task state health
    if task="$(pending_task "$svc")"; then
        # shellcheck disable=SC2059
        printf "$STATUS_FMT" "$svc" "n/a" "-" "$(ports_label "$svc")" "not implemented ($task)"
        return 0
    fi
    if pid="$(running_pid "$svc")"; then
        state=running
        healthy "$svc" && health=healthy || health=unhealthy
    else
        state=stopped pid=- health=-
    fi
    # shellcheck disable=SC2059
    printf "$STATUS_FMT" "$svc" "$state" "$pid" "$(ports_label "$svc")" "$health"
}

usage() {
    echo "usage: $0 {start|stop|status} {qdrant|redis|models|mcp|watch|all}" >&2
    exit 2
}

main() {
    [[ $# -eq 2 ]] || usage
    local action="$1" target="$2" svc rc=0
    local -a targets
    case "$target" in
        all)
            for svc in "${SERVICES[@]}"; do
                [[ " ${RAG_PROC_SKIP:-} " == *" $svc "* ]] || targets+=("$svc")
            done
            ;;
        qdrant | redis | models | mcp | watch) targets=("$target") ;;
        *) usage ;;
    esac
    # start/stop share one machine-wide lock: concurrent `make up` from two worktrees must not
    # launch two instances or overwrite each other's pid files.
    if [[ "$action" == start || "$action" == stop ]]; then
        mkdir -p "$RUN"
        exec 9>"$RUN/proc.lock"
        if ! flock -w 300 9; then
            echo "another scripts/proc.sh start/stop is still running" >&2
            return 1
        fi
    fi
    case "$action" in
        start) for svc in "${targets[@]}"; do start_one "$svc" || rc=1; done ;;
        stop)
            for ((i = ${#targets[@]} - 1; i >= 0; i--)); do stop_one "${targets[i]}" || rc=1; done
            ;;
        status)
            # shellcheck disable=SC2059
            printf "$STATUS_FMT" SERVICE STATE PID PORTS HEALTH
            for svc in "${targets[@]}"; do status_one "$svc"; done
            ;;
        *) usage ;;
    esac
    return "$rc"
}

main "$@"
