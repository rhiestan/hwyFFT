#!/usr/bin/env bash
# Runs Intel SDE, $SDE_PATH/sde64, with the arguments of this script.
#
# Sometimes SDE aborts because memory of the program collides with its own
# ("mmap request overlapping"). Only then it is started again, at most twice:
# failures of the program itself are never repeated.
set -uo pipefail

output=$(mktemp)
trap 'rm -f "$output"' EXIT
for attempt in 1 2 3; do
  "$SDE_PATH/sde64" "$@" 2>&1 | tee "$output"
  status=${PIPESTATUS[0]}
  if [ "$status" = 0 ] ||
     ! grep -q "mmap request overlapping with existing Pin mapping" "$output"
  then
    break
  fi
  echo "SDE aborted in attempt $attempt."
done
exit "$status"
