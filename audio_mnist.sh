#!/usr/bin/env bash

cd -- "$(dirname -- "$0")" || exit 1
mkdir -p logs || exit 1
path_log="logs/run_$(date +%Y%m%d).log"

exec >> "$path_log" 2>&1 || exit 1

printf 'Started at %s\n' "$(date +'%Y-%m-%d %T')"
AUDIOMNIST_LOG=1 python -u run.py
status=$?
printf 'Finished at %s (exit code: %s)\n' "$(date +'%Y-%m-%d %T')" "$status"

exit "$status"
