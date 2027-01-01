#!/usr/bin/env bash
# Convolution test: your RTL against your Python reference model.
# Run from anywhere:  bash scripts/run_conv_test.sh
# Needs verilator, a C++ compiler, python3 and numpy.
set -euo pipefail
cd "$(dirname "$0")/.."

for tool in verilator python3; do
    command -v "$tool" > /dev/null || { echo "Missing: $tool"; exit 1; }
done
python3 -c "import numpy" 2> /dev/null || { echo "Missing: numpy"; exit 1; }

build=obj_dir/conv_layer
mkdir -p "$build"
python3 python/verification/make_conv_vectors.py "$build/vectors" > "$build/cases.txt"

if ! verilator --binary --timing --trace -Wno-fatal -Wno-WIDTH \
    --top-module conv_layer_tb -Mdir "$build" \
    tb/conv_layer_tb.sv rtl/memory/weight_buffer.sv rtl/compute/mac_unit.sv \
    rtl/compute/processing_element.sv rtl/compute/pe_array.sv \
    > "$build/build.log" 2>&1; then
    grep -m 5 "%Error" "$build/build.log" || tail -5 "$build/build.log"
    exit 1
fi

failed=0
while read -r name; do
    result=$("$build/Vconv_layer_tb" "+dir=$build/vectors/$name" | grep -v '\$finish' || true)
    printf '%-15s %s\n' "$name" "$result"
    [[ "$result" == PASS* ]] || failed=1
done < "$build/cases.txt"

[ "$failed" -eq 0 ] && echo "ALL CASES PASSED" || { echo "SOME CASES FAILED"; exit 1; }
