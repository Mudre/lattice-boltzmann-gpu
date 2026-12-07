#!/usr/bin/env bash
# MPI test: the Poiseuille profile computed with several processes must match
# the profile of a single process (largest difference below a limit).
# Used for the CPU version (step 16: 1, 2, 4 processes, 1e-12) and the GPU
# version (step 17: 1 and 2 processes, 1e-10).
# A script and not GoogleTest, because the program has to be started by mpirun.
#
# ny = 30 so that 4 processes get unequal strips (8, 8, 7, 7 rows) and the
# uneven split is tested too; 2 processes get 15 + 15.
#
# Usage: tests/test_poiseuille_mpi.sh <program> [mpirun] [processes] [limit]
#   processes: list in quotes, the first one is the reference, default "1 2 4"
#   limit:     largest allowed difference, default 1e-12
# Prints PASSED or FAILED, exit code 0 or 1 (that is all ctest needs).
set -euo pipefail

PROGRAM="$1"
MPIRUN="${2:-mpirun}"
PROCESSES="${3:-1 2 4}"
LIMIT="${4:-1e-12}"
NY=30
REFERENCE="${PROCESSES%% *}"  # the first entry of the list

# Colab and Kaggle run everything as root; Open MPI refuses that without this flag.
# (A plain string, not a bash array: the old bash 3.2 of macOS treats an empty
# array as an unset variable under "set -u".)
MPI_FLAGS="--oversubscribe"
if [ "$(id -u)" -eq 0 ]; then
    MPI_FLAGS="$MPI_FLAGS --allow-run-as-root"
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

for p in $PROCESSES; do
    # --oversubscribe: Open MPI otherwise refuses more processes than it
    # counts cores, which can happen on small cloud machines.
    # $MPI_FLAGS is unquoted on purpose, so it splits into separate flags.
    if ! "$MPIRUN" $MPI_FLAGS -np "$p" "$PROGRAM" "$NY" > "$WORK/p$p.csv"; then
        echo "run with $p processes failed -> FAILED"
        exit 1
    fi
    head -n 1 "$WORK/p$p.csv"
    # An empty or short output would compare as "no difference": catch that.
    lines=$(grep -c -E '^[0-9]+,' "$WORK/p$p.csv" || true)
    if [ "$lines" -ne "$NY" ]; then
        echo "run with $p processes printed $lines profile rows instead of $NY -> FAILED"
        exit 1
    fi
done

status=0
for p in $PROCESSES; do
    if [ "$p" = "$REFERENCE" ]; then
        continue
    fi
    # Skip the '#' lines and the header, then compare column 2 (u_numerical)
    # line by line with the reference run.
    largest=$(paste -d, <(grep -v '^#' "$WORK/p$REFERENCE.csv" | tail -n +2) \
                        <(grep -v '^#' "$WORK/p$p.csv" | tail -n +2) |
              awk -F, '{ d = $2 - $5; if (d < 0) d = -d; if (d > m) m = d } END { printf "%.3e", m }')
    if awk -v d="$largest" -v limit="$LIMIT" 'BEGIN { exit !(d < limit) }'; then
        echo "$p processes vs $REFERENCE: largest difference $largest -> PASSED"
    else
        echo "$p processes vs $REFERENCE: largest difference $largest -> FAILED"
        status=1
    fi
done
exit $status
