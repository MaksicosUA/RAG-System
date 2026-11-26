#!/usr/bin/env bash
# Greeting helpers used as a chunker fixture.
set -euo pipefail

GREETING="Hello"

greet() {
    local name="$1"
    echo "${GREETING}, ${name}"
}

function shout {
    greet "$1" | tr '[:lower:]' '[:upper:]'
}

shout "world"
