#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
# Differential check of kind MX: builds wnr4/tests/diff_mx_percell.c against wnr4/wnr4.h and against the wnr4.h of
# a reference commit whose kind-MX decode is still the per-cell loop (default: main 3cf2450, the last main commit
# before the 32-lane path), then runs it. Needs that commit in the local git history (a shallow clone does not
# have it: git fetch --unshallow, or set WNR4_PERCELL_REF). CC, WEX_CFLAGS and WEX4_MARCH as in
# scripts/build_wnr4_check.sh (WEX4_MARCH= builds the scalar table search). Everything built goes to out/wnr4-diff.
# Usage: bash wnr4/tests/diff_mx_percell.sh [mutations_per_geometry]   (last line on success: MX differential check passed)
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REF=${WNR4_PERCELL_REF:-3cf2450cc26172d0d4e0dad5489c63ec25d2259a}
O=$ROOT/out/wnr4-diff
rm -rf "$O" && mkdir -p "$O/ref"
# gcc from Git Bash cannot create temporary files under C:\WINDOWS
export TMP="$O" TEMP="$O"
CC=${CC:-gcc}
case $(uname -m) in
  x86_64|amd64) MARCH=${WEX4_MARCH--march=haswell} ;;
  *) MARCH=${WEX4_MARCH-} ;;
esac
git -C "$ROOT" show "$REF:wnr4/wnr4.h" > "$O/ref/wnr4.h"
echo "compiler: $("$CC" --version | sed -n 1p), -O2 $MARCH; reference wnr4.h from $REF"
W="-O2 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function $MARCH ${WEX_CFLAGS-}"
SRC=$ROOT/wnr4/tests/diff_mx_percell.c
# shellcheck disable=SC2086
"$CC" $W -I"$O/ref" -DWNR4_DIFF_SIDE=old_decode -c "$SRC" -o "$O/old.o"
# shellcheck disable=SC2086
"$CC" $W -I"$ROOT/wnr4" -DWNR4_DIFF_SIDE=new_decode -c "$SRC" -o "$O/new.o"
# shellcheck disable=SC2086
"$CC" $W -I"$ROOT/wnr4" -c "$SRC" -o "$O/main.o"
# shellcheck disable=SC2086
"$CC" $W "$O/old.o" "$O/new.o" "$O/main.o" -o "$O/diff_mx_percell"
"$O/diff_mx_percell" "${1:-300}"
echo "MX differential check passed"
