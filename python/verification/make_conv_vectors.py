"""Create convolution test cases for tb/conv_layer_tb.sv.

The expected outputs come from python/reference/conv2d_ref.py.

Usage: python3 python/verification/make_conv_vectors.py OUTPUT_FOLDER
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "reference"))
from conv2d_ref import conv2d_ref  # noqa: E402

LANES = 16
WEIGHT_WORDS = 1024

# name: input channels, output channels, height, width, kernel, stride, padding
CASES = {
    "basic_3x3": (1, 16, 12, 12, 3, 1, 0),
    "six_filters": (1, 6, 12, 12, 3, 1, 0),
    "odd_width": (1, 16, 9, 9, 3, 1, 0),
    "padding": (2, 16, 10, 10, 3, 1, 1),
    "stride_2": (3, 16, 13, 13, 3, 2, 1),
    "kernel_5x5": (2, 16, 11, 11, 5, 1, 2),
    "kernel_1x1": (8, 16, 8, 8, 1, 1, 0),
    "two_passes": (3, 32, 10, 10, 3, 1, 1),
    "576_words": (64, 16, 6, 6, 3, 1, 1),
    "all_minus_128": (1, 16, 8, 8, 3, 1, 0),
}


def to_hex(values, bits):
    return [f"{int(v) & ((1 << bits) - 1):0{bits // 4}x}" for v in values]


def main():
    out = Path(sys.argv[1])
    rng = np.random.default_rng(1)

    for name, (cin, cout, h, w, k, stride, pad) in CASES.items():
        image = rng.integers(-128, 128, (cin, h, w)).astype(np.int8)
        kernel = rng.integers(-128, 128, (cout, cin, k, k)).astype(np.int8)
        if name == "all_minus_128":
            image[:] = -128
            kernel[:] = -128

        expected = conv2d_ref(image, kernel, stride=stride, padding=pad)
        _, oh, ow = expected.shape

        # One weight word per (pass, input channel, row, column).
        # Lane 0 is in the lowest byte.
        words = []
        for first in range(0, cout, LANES):
            for ic in range(cin):
                for m in range(k):
                    for n in range(k):
                        lanes = [
                            int(kernel[first + i, ic, m, n]) if first + i < cout else 0
                            for i in range(LANES)
                        ]
                        words.append("".join(reversed(to_hex(lanes, 8))))
        assert len(words) <= WEIGHT_WORDS, f"{name} needs {len(words)} weight words"

        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        config = [cin, cout, h, w, k, stride, pad, oh, ow, len(words)]
        (folder / "config.txt").write_text(" ".join(map(str, config)) + "\n")
        (folder / "image.hex").write_text("\n".join(to_hex(image.flat, 8)) + "\n")
        (folder / "weights.hex").write_text("\n".join(words) + "\n")
        (folder / "expected.hex").write_text("\n".join(to_hex(expected.flat, 32)) + "\n")
        print(name)


if __name__ == "__main__":
    main()
