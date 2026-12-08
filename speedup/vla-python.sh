#!/usr/bin/env bash
set -eu
if [[ "${1:-}" != "-u" || "${2##*/}" != "run_vla_ondemand.py" ]]; then
    echo "Unexpected interpreter request for the accelerated on-demand policy." >&2
    exit 2
fi
shift 2
exec "${RSIVLA_REAL_VLA_PYTHON:?}" -u "$(dirname "$0")/run_vla_ondemand.py" "$@"
