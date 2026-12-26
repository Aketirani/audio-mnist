#!/usr/bin/env bash

path_repo="$(cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p "$path_repo/logs"
path_log="$path_repo/logs/run_$(date +%Y%m%d).log"

printf 'Started at %s\n' "$(date +'%Y-%m-%d %T')" >> "$path_log"
AUDIOMNIST_LOG=1 python "$path_repo/run.py" >> "$path_log" 2>&1
status=$?
printf 'Finished at %s\n' "$(date +'%Y-%m-%d %T')" >> "$path_log"
exit "$status"
