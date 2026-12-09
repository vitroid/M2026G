#!/usr/bin/env bash
set -euo pipefail

# One-command build & run script for 128 GB Max+ 395 (WSL2 Ubuntu) or 128-core Linux server!
# Compiles and runs BOTH:
#   1. Theorem 2D Sliced Open-Tube Lower Bounds: 5x6 (A=30, ~13 GB RAM) and optionally 4x8 (A=32, ~52 GB RAM)
#   2. Theorem 2B Full-D3 12-T-Site Upper Bound: RosetteExt_12T (24.3M orbits, ~20 GB RAM)

CXX="${CXX:-g++}"
FLAGS="-O3 -std=c++20 -march=native -fopenmp"
mkdir -p bin data

echo "=== Building Theorem 2D Sliced Lower-Bound Engine ==="
$CXX $FLAGS src/theorem2d_dual_sliced.cpp -o bin/theorem2d_dual_sliced

echo "=== Building Theorem 2B 12-T-Site Upper-Bound Engine + Standalone Verifier ==="
$CXX $FLAGS src/max395_theorem2b_12t.cpp -o bin/max395_theorem2b_12t
$CXX $FLAGS scripts/verify_theorem2b_12t_standalone.cpp -o bin/verify_12t

echo ""
echo "=== [1/2] Running Theorem 2D Lower Bound: 5x6 (A=30, ~12.9 GB RAM) ==="
./bin/theorem2d_dual_sliced 5 6 12 4 | tee data/max395_2d_5x6.log

echo ""
echo "=== [2/2] Running Theorem 2B Upper Bound: Rosette12T (24.3M orbits, ~20 GB RAM) ==="
./bin/max395_theorem2b_12t 12 24 | tee data/max395_2b_12t.log
./bin/verify_12t data/theorem2b_12t_cert.txt | tee data/max395_2b_12t_verify.log

echo ""
echo "=== Optional (needs ~52 GB RAM): Theorem 2D Lower Bound 4x8 (A=32) ==="
echo "Run manually when ready:  ./bin/theorem2d_dual_sliced 4 8 12 4 | tee data/max395_2d_4x8.log"
