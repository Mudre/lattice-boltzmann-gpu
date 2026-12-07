#!/usr/bin/env bash
# MPI test: the Poiseuille profile computed with 2 and 4 processes must match
# the profile of a single process (largest difference below 1e-12).
# A script and not GoogleTest, because the program has to be started by mpirun.
#
# ny = 30 so that 4 processes get unequal strips (8, 8, 7, 7 rows) and the
# uneven split is tested too; 2 processes get 15 + 15.
#
# Usage: tests/test_poiseuille_mpi.sh <poiseuille_mpi> [mpirun]
# Prints PASSED or FAILED, exit code 0 or 1 (that is all ctest needs).
set -euo pipefail

PROGRAM="$1"
MPIRUN="${2:-mpirun}"
NY=30
LIMIT=1e-12

# Colab and Kaggle run everything as root; Open MPI refuses that without this flag.
# (A plain string, not a bash array: the old bash 3.2 of macOS treats an empty
# array as an unset variable under "set -u".)
MPI_FLAGS="--oversubscribe"
if [ "$(id -u)" -eq 0 ]; then
    MPI_FLAGS="$MPI_FLAGS --allow-run-as-root"
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

for p in 1 2 4; do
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
for p in 2 4; do
    # Skip the '#' lines and the header, then compare column 2 (u_numerical)
    # line by line with the single-process run.
    largest=$(paste -d, <(grep -v '^#' "$WORK/p1.csv" | tail -n +2) \
                        <(grep -v '^#' "$WORK/p$p.csv" | tail -n +2) |
              awk -F, '{ d = $2 - $5; if (d < 0) d = -d; if (d > m) m = d } END { printf "%.3e", m }')
    if awk -v d="$largest" -v limit="$LIMIT" 'BEGIN { exit !(d < limit) }'; then
        echo "$p processes vs 1: largest difference $largest -> PASSED"
    else
        echo "$p processes vs 1: largest difference $largest -> FAILED"
        status=1
    fi
done
exit $status
