import numpy as np


# ==========================================================
# Generic 2D Convolution Golden Reference Model
# ==========================================================

def conv2d_ref(image, kernel,stride=1,padding=0):

    # Input dimensions
    H, W = image.shape

    # Kernel dimensions
    KH, KW = kernel.shape

    # Output dimensions
    OH = H - KH + 1
    OW = W - KW + 1

    # Allocate output memory
    output = np.zeros((OH, OW), dtype=np.int32)

    # Traverse output rows
    for i in range(OH):

        # Traverse output columns
        for j in range(OW):

            # Reset accumulator
            acc = 0
    # Allocate output memory
    output = np.zeros((OH, OW), dtype=np.int32)

    # Traverse output rows
    for i in range(OH):

        # Traverse output columns
        for j in range(OW):

            # Reset accumulator
            acc = 0

            for m in range(KH):
                for n in range(KW):

                    row = i * stride + m - padding
                    col = j * stride + n - padding

                    if 0 <= row < H and 0 <= col < W:
                        pixel = int(image[row, col])
                    else:
                        pixel = 0

                    weight = int(kernel[m, n])

                    acc += pixel * weight

            # Store accumulated result
            output[i, j] = acc

    return output
# Self-Checking Testbench
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # TEST 1: Basic 3x3 convolution
    # ------------------------------------------------------

    image = np.arange(1, 26, dtype=np.int8).reshape(5, 5)

    kernel = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ], dtype=np.int8)

    result = conv2d_ref(image, kernel)

    expected = np.full((3, 3), -6, dtype=np.int32)

    print("\nTEST 1: Basic Convolution")
    print("Input image:\n", image)
    print("Kernel:\n", kernel)
    print("Output:\n", result)

    np.testing.assert_array_equal(result, expected)

    print("TEST 1 PASSED")


    # ------------------------------------------------------
    # TEST 2: Different dimensions and signed arithmetic
    # ------------------------------------------------------

    image2 = np.array([
        [1,  2,  3,  4],
        [5, -6,  7,  8],
        [9, 10, 11, 12]
    ], dtype=np.int8)

    kernel2 = np.array([
        [1,  2],
        [0, -1]
    ], dtype=np.int8)

    result2 = conv2d_ref(image2, kernel2)

    expected2 = np.array([
        [ 11,  1,  3],
        [-17, -3, 11]
    ], dtype=np.int32)

    print("\nTEST 2: Signed Arithmetic")
    print("Input image:\n", image2)
    print("Kernel:\n", kernel2)
    print("Output:\n", result2)

    np.testing.assert_array_equal(result2, expected2)

    print("TEST 2 PASSED")


    # ------------------------------------------------------
    # TEST 3: Large positive accumulation
    # ------------------------------------------------------

    image3 = np.full((3, 3), 127, dtype=np.int8)

    kernel3 = np.full((3, 3), 127, dtype=np.int8)

    result3 = conv2d_ref(image3, kernel3)

    expected3 = np.array([[145161]], dtype=np.int32)

    print("\nTEST 3: Large Positive Accumulation")
    print("Output:\n", result3)

    np.testing.assert_array_equal(result3, expected3)

    print("TEST 3 PASSED")


    # ------------------------------------------------------
    # TEST 4: Maximum positive signed INT8 product
    # ------------------------------------------------------

    image4 = np.full((3, 3), -128, dtype=np.int8)

    kernel4 = np.full((3, 3), -128, dtype=np.int8)

    result4 = conv2d_ref(image4, kernel4)

    expected4 = np.array([[147456]], dtype=np.int32)

    print("\nTEST 4: Maximum Positive Product")
    print("Output:\n", result4)

    np.testing.assert_array_equal(result4, expected4)

    print("TEST 4 PASSED")


    # ------------------------------------------------------
    # TEST 5: Maximum negative accumulation
    # ------------------------------------------------------

    image5 = np.full((3, 3), -128, dtype=np.int8)

    kernel5 = np.full((3, 3), 127, dtype=np.int8)

    result5 = conv2d_ref(image5, kernel5)

    expected5 = np.array([[-146304]], dtype=np.int32)

    print("\nTEST 5: Maximum Negative Accumulation")
    print("Output:\n", result5)

    np.testing.assert_array_equal(result5, expected5)

    print("TEST 5 PASSED")

    # ------------------------------------------------------
    # TEST 6: Stride = 2
    # ------------------------------------------------------

    image6 = np.arange(1, 26, dtype=np.int8).reshape(5, 5)

    kernel6 = np.ones((3, 3), dtype=np.int8)

    result6 = conv2d_ref(image6, kernel6, stride=2, padding=0)

    expected6 = np.array([
        [63, 81],
        [153, 171]
    ], dtype=np.int32)

    print("\nTEST 6: Stride = 2")
    print("Output:\n", result6)

    np.testing.assert_array_equal(result6, expected6)

    print("TEST 6 PASSED")
    # ------------------------------------------------------
    # TEST 7: Padding = 1
    # ------------------------------------------------------

    image7 = np.arange(1, 10, dtype=np.int8).reshape(3, 3)

    kernel7 = np.ones((3, 3), dtype=np.int8)

    result7 = conv2d_ref(image7, kernel7, stride=1, padding=1)

    expected7 = np.array([
        [12, 21, 16],
        [27, 45, 33],
        [24, 39, 28]
    ], dtype=np.int32)

    print("\nTEST 7: Padding = 1")
    print("Output:\n", result7)

    np.testing.assert_array_equal(result7, expected7)

    print("TEST 7 PASSED")
    # ------------------------------------------------------
    # TEST 8: Stride = 2 and Padding = 1
    # ------------------------------------------------------

    image8 = np.arange(1, 10, dtype=np.int8).reshape(3, 3)

    kernel8 = np.ones((3, 3), dtype=np.int8)

    result8 = conv2d_ref(image8, kernel8, stride=2, padding=1)

    expected8 = np.array([
        [12, 16],
        [24, 28]
    ], dtype=np.int32)

    print("\nTEST 8: Stride and Padding")
    print("Output:\n", result8)

    np.testing.assert_array_equal(result8, expected8)

    print("TEST 8 PASSED")
