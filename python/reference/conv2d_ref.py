import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ============================================================
# CNN ACCELERATOR
# Convolution Golden Reference Model
# ============================================================

def conv2d_ref(image, kernel, stride=1, padding=0,
               bias=None, relu=False):

    image = np.asarray(image)
    kernel = np.asarray(kernel)

    # Preserve compatibility with single-channel 2D inputs
    simple_2d = image.ndim == 2 and kernel.ndim == 2

    if image.ndim == 2:
        image = image[np.newaxis, :, :]

    if kernel.ndim == 2:
        kernel = kernel[np.newaxis, np.newaxis, :, :]

    elif kernel.ndim == 3:
        kernel = kernel[np.newaxis, :, :, :]

    # --------------------------------------------------------
    # Configuration validation
    # --------------------------------------------------------

    if image.ndim != 3 or kernel.ndim != 4:
        raise ValueError("Invalid tensor dimensions")

    if image.dtype != np.int8 or kernel.dtype != np.int8:
        raise TypeError("Inputs and weights must be INT8")

    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("Stride must be a positive integer")

    if not isinstance(padding, (int, np.integer)) or padding < 0:
        raise ValueError("Padding must be a nonnegative integer")

    Cin, H, W = image.shape

    Cout, Kcin, KH, KW = kernel.shape

    if min(Cin, H, W, Cout, KH, KW) <= 0:
        raise ValueError("Tensor dimensions must be positive")

    if Cin != Kcin:
        raise ValueError("Input channel mismatch")

    # --------------------------------------------------------
    # Output dimensions
    # --------------------------------------------------------

    OH = (H + 2 * padding - KH) // stride + 1
    OW = (W + 2 * padding - KW) // stride + 1

    if OH <= 0 or OW <= 0:
        raise ValueError("Kernel larger than padded input")

    # --------------------------------------------------------
    # Bias configuration
    # --------------------------------------------------------

    if bias is None:
        bias = np.zeros(Cout, dtype=np.int32)

    else:
        bias = np.asarray(bias)

        if bias.shape != (Cout,):
            raise ValueError("Invalid bias dimensions")

        if not np.issubdtype(bias.dtype, np.integer):
            raise TypeError("Bias must contain integers")

    # --------------------------------------------------------
    # Output memory
    # --------------------------------------------------------

    output = np.zeros((Cout, OH, OW), dtype=np.int32)

    limits = np.iinfo(np.int32)

    # --------------------------------------------------------
    # Convolution computation
    # --------------------------------------------------------

    for oc in range(Cout):

        for i in range(OH):

            for j in range(OW):

                acc = int(bias[oc])

                for ic in range(Cin):

                    for m in range(KH):

                        for n in range(KW):

                            row = i * stride + m - padding
                            col = j * stride + n - padding

                            # Virtual zero padding
                            if 0 <= row < H and 0 <= col < W:

                                pixel = int(image[ic, row, col])

                            else:

                                pixel = 0

                            weight = int(kernel[oc, ic, m, n])

                            # Multiply and accumulate
                            acc += pixel * weight

                # Check accumulator result
                if acc < limits.min or acc > limits.max:
                    raise OverflowError("INT32 overflow")

                # Optional ReLU activation
                if relu:
                    acc = max(0, acc)

                output[oc, i, j] = acc

    if simple_2d:
        return output[0]

    return output


# ============================================================
# Independent NumPy Reference
# ============================================================

def numpy_reference(image, kernel, stride=1, padding=0,
                    bias=None, relu=False):

    image = np.asarray(image)
    kernel = np.asarray(kernel)

    simple_2d = image.ndim == 2 and kernel.ndim == 2

    if image.ndim == 2:
        image = image[np.newaxis, :, :]

    if kernel.ndim == 2:
        kernel = kernel[np.newaxis, np.newaxis, :, :]

    elif kernel.ndim == 3:
        kernel = kernel[np.newaxis, :, :, :]

    image = image.astype(np.int64)
    kernel = kernel.astype(np.int64)

    KH, KW = kernel.shape[-2:]

    padded = np.pad(
        image,
        ((0, 0), (padding, padding), (padding, padding)),
        mode="constant"
    )

    windows = sliding_window_view(
        padded,
        (KH, KW),
        axis=(1, 2)
    )

    windows = windows[:, ::stride, ::stride, :, :]

    output = np.einsum(
        "cijmn,ocmn->oij",
        windows,
        kernel
    )

    if bias is not None:
        output += np.asarray(bias, dtype=np.int64)[:, None, None]

    if relu:
        output = np.maximum(output, 0)

    if simple_2d:
        return output[0]

    return output


# ============================================================
# Testbench
# ============================================================

def run_test(name, image, kernel, expected=None,
             stride=1, padding=0, bias=None, relu=False,
             verbose=True):

    result = conv2d_ref(
        image, kernel, stride, padding, bias, relu
    )

    reference = numpy_reference(
        image, kernel, stride, padding, bias, relu
    )

    # Compare against independent implementation
    np.testing.assert_array_equal(result, reference)

    # Compare against manually calculated values
    if expected is not None:
        np.testing.assert_array_equal(result, expected)

    if result.dtype != np.int32:
        raise AssertionError("Incorrect output precision")

    if verbose:

        print(f"\n{name}")
        print("Input shape  :", image.shape)
        print("Kernel shape :", kernel.shape)
        print("Output shape :", result.shape)
        print("Stride       :", stride)
        print("Padding      :", padding)
        print("Result       : PASS")

        if result.size <= 25:
            print("Output:\n", result)


# ============================================================
# Main Verification Suite
# ============================================================

if __name__ == "__main__":

    rng = np.random.default_rng(42)

    count = 0

    # --------------------------------------------------------
    # TEST 1: Basic convolution
    # --------------------------------------------------------

    image = np.arange(1, 26, dtype=np.int8).reshape(5, 5)

    kernel = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ], dtype=np.int8)

    expected = np.full((3, 3), -6, dtype=np.int32)

    run_test("TEST 1: Basic convolution",
             image, kernel, expected)

    count += 1

    # --------------------------------------------------------
    # TEST 2: Signed arithmetic
    # --------------------------------------------------------

    image2 = np.array([
        [1,  2,  3,  4],
        [5, -6,  7,  8],
        [9, 10, 11, 12]
    ], dtype=np.int8)

    kernel2 = np.array([
        [1,  2],
        [0, -1]
    ], dtype=np.int8)

    expected2 = np.array([
        [11, 1, 3],
        [-17, -3, 11]
    ], dtype=np.int32)

    run_test("TEST 2: Signed arithmetic",
             image2, kernel2, expected2)

    count += 1

    # --------------------------------------------------------
    # TESTS 3–5: Arithmetic boundary conditions
    # --------------------------------------------------------

    boundary_cases = [
        (127, 127, 145161),
        (-128, -128, 147456),
        (-128, 127, -146304)
    ]

    for number, (x, w, y) in enumerate(boundary_cases, 3):

        img = np.full((3, 3), x, dtype=np.int8)
        ker = np.full((3, 3), w, dtype=np.int8)
        exp = np.array([[y]], dtype=np.int32)

        run_test(f"TEST {number}: Arithmetic boundary",
                 img, ker, exp)

        count += 1

    # --------------------------------------------------------
    # TEST 6: Stride
    # --------------------------------------------------------

    kernel6 = np.ones((3, 3), dtype=np.int8)

    expected6 = np.array([
        [63, 81],
        [153, 171]
    ], dtype=np.int32)

    run_test("TEST 6: Stride",
             image, kernel6, expected6,
             stride=2)

    count += 1

    # --------------------------------------------------------
    # TEST 7: Padding
    # --------------------------------------------------------

    image7 = np.arange(1, 10, dtype=np.int8).reshape(3, 3)

    kernel7 = np.ones((3, 3), dtype=np.int8)

    expected7 = np.array([
        [12, 21, 16],
        [27, 45, 33],
        [24, 39, 28]
    ], dtype=np.int32)

    run_test("TEST 7: Padding",
             image7, kernel7, expected7,
             padding=1)

    count += 1

    # --------------------------------------------------------
    # TEST 8: Stride and padding
    # --------------------------------------------------------

    expected8 = np.array([
        [12, 16],
        [24, 28]
    ], dtype=np.int32)

    run_test("TEST 8: Stride and padding",
             image7, kernel7, expected8,
             stride=2, padding=1)

    count += 1

    # --------------------------------------------------------
    # TEST 9: Multiple input channels
    # --------------------------------------------------------

    image9 = np.ones((3, 5, 5), dtype=np.int8)

    kernel9 = np.ones((1, 3, 3, 3), dtype=np.int8)

    expected9 = np.full((1, 3, 3), 27, dtype=np.int32)

    run_test("TEST 9: Multiple input channels",
             image9, kernel9, expected9)

    count += 1

    # --------------------------------------------------------
    # TEST 10: Multiple output channels
    # --------------------------------------------------------

    image10 = np.ones((3, 5, 5), dtype=np.int8)

    kernel10 = np.ones((4, 3, 3, 3), dtype=np.int8)

    for oc in range(4):
        kernel10[oc] *= (oc + 1)

    expected10 = np.stack([
        np.full((3, 3), 27, dtype=np.int32),
        np.full((3, 3), 54, dtype=np.int32),
        np.full((3, 3), 81, dtype=np.int32),
        np.full((3, 3), 108, dtype=np.int32)
    ])

    run_test("TEST 10: Multiple output channels",
             image10, kernel10, expected10)

    count += 1

    # --------------------------------------------------------
    # TEST 11: Bias
    # --------------------------------------------------------

    bias11 = np.array([10], dtype=np.int32)

    expected11 = np.array([[55]], dtype=np.int32)

    run_test("TEST 11: Bias",
             image7, kernel7, expected11,
             bias=bias11)

    count += 1

    # --------------------------------------------------------
    # TEST 12: ReLU
    # --------------------------------------------------------

    expected12 = np.zeros((3, 3), dtype=np.int32)

    run_test("TEST 12: ReLU",
             image, kernel, expected12,
             relu=True)

    count += 1

    # --------------------------------------------------------
    # TEST 13: 1x1 convolution
    # --------------------------------------------------------

    kernel13 = np.array([[2]], dtype=np.int8)

    expected13 = image7.astype(np.int32) * 2

    run_test("TEST 13: 1x1 convolution",
             image7, kernel13, expected13)

    count += 1

    # --------------------------------------------------------
    # Randomised regression testing
    # --------------------------------------------------------

    print("\nRunning randomised regression tests...")

    random_tests = 100

    for test_id in range(random_tests):

        H = int(rng.integers(5, 13))
        W = int(rng.integers(5, 13))

        Cin = int(rng.integers(1, 5))
        Cout = int(rng.integers(1, 5))

        KH = int(rng.choice([1, 3, 5]))
        KW = int(rng.choice([1, 3, 5]))

        stride = int(rng.choice([1, 2]))
        padding = int(rng.choice([0, 1, 2]))

        relu = bool(rng.integers(0, 2))

        img = rng.integers(
            -128, 128,
            size=(Cin, H, W),
            dtype=np.int8
        )

        ker = rng.integers(
            -128, 128,
            size=(Cout, Cin, KH, KW),
            dtype=np.int8
        )

        bias = rng.integers(
            -1000, 1001,
            size=(Cout,),
            dtype=np.int32
        )

        run_test(
            f"Random test {test_id + 1}",
            img,
            ker,
            stride=stride,
            padding=padding,
            bias=bias,
            relu=relu,
            verbose=False
        )

        count += 1

        if (test_id + 1) % 20 == 0:
            print(f"{test_id + 1}/100 passed")

    # --------------------------------------------------------
    # Verification summary
    # --------------------------------------------------------

    print("\n========================================")
    print(" CNN GOLDEN REFERENCE VERIFICATION")
    print("========================================")
    print(" Directed tests   :", count - random_tests)
    print(" Randomised tests :", random_tests)
    print(" Total passed     :", count)
    print("========================================")
    print(" ALL TESTS PASSED")
    print("========================================")
