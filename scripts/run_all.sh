#!/usr/bin/env bash
# =============================================================================
# Build every lab, run each program once, and save the output with the GPU
# details, so results are reproducible.
#   bash scripts/run_all.sh                 # all programs
#   bash scripts/run_all.sh stencil         # only programs whose name matches
# Output: benchmarks/results/<gpu-name>/<program>.txt  + summary.txt
# =============================================================================
set -uo pipefail
FILTER="${1:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null || exit 1

# Target names = .cu file stems (main.cu -> its folder name), as in CMakeLists.txt.
TARGETS=()
while IFS= read -r f; do
  t="$(basename "$f" .cu)"; [ "$t" = "main" ] && t="$(basename "$(dirname "$f")")"
  [[ -z "$FILTER" || "$t" == *"$FILTER"* ]] && TARGETS+=("$t")
done < <(find labs -name '*.cu' | sort)
[ ${#TARGETS[@]} -gt 0 ] || { echo "No program matches '$FILTER'"; exit 1; }
echo "Building ${#TARGETS[@]} program(s)..."
# keep going if one file fails to compile; the summary shows which ones are missing
for t in "${TARGETS[@]}"; do
  cmake --build build -j "$(nproc)" --target "$t" > "build/$t.build.log" 2>&1 \
    || echo "  COMPILE FAILED: $t (see build/$t.build.log)"
done

GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' /' '__')"
OUT="benchmarks/results/${GPU:-unknown-gpu}"
mkdir -p "$OUT"
{
  echo "date:    $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit:  $(git rev-parse --short HEAD 2>/dev/null)"
  echo "nvcc:    $(nvcc --version | tail -1)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
} > "$OUT/environment.txt"

: > "$OUT/summary.txt"
for name in "${TARGETS[@]}"; do
  exe="build/bin/$name"
  if [[ ! -x "$exe" ]]; then printf '%-45s %s\n' "$name" "NOT BUILT" | tee -a "$OUT/summary.txt"; continue; fi
  echo "== $name"
  start=$(date +%s)
  if timeout 900 "$exe" > "$OUT/$name.txt" 2>&1; then status="OK"; else status="FAILED($?)"; fi
  secs=$(( $(date +%s) - start ))
  # the labs print "All strategies correct." or "SOME STRATEGIES FAILED."
  verdict="$(grep -Eo 'All strategies correct[^.]*\.|SOME STRATEGIES FAILED\.' "$OUT/$name.txt" | tail -1)"
  printf '%-45s %-12s %5ss  %s\n' "$name" "$status" "$secs" "$verdict" | tee -a "$OUT/summary.txt"
done
echo
echo "Results in $OUT/  (commit them: git add $OUT && git commit -m \"results: $GPU\")"
