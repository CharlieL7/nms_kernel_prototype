#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    hipGetErrorString(err));                                    \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct box_score_pair {
    float score;
    float box[4];
};

// Sorts box-score pairs by score in descending order.
// Single block, single batch, single class.
//   boxes:  [num_boxes, 4]              (read-only)
//   scores: [num_boxes]                 (read-only)
//   output: [aligned_num_boxes]         of box_score_pair
__global__ void bitonic_sort_boxes(float* boxes, float* scores,
                                   box_score_pair* output,
                                   int num_boxes, int aligned_num_boxes,
                                   float score_threshold) {
    int n_threads = blockDim.x;
    int tid = threadIdx.x;

    for (int idx = tid; idx < aligned_num_boxes; idx += n_threads) {
        if (idx < num_boxes) {
            int bi = idx * 4;
            output[idx].score = scores[idx];
            output[idx].box[0] = boxes[bi];
            output[idx].box[1] = boxes[bi + 1];
            output[idx].box[2] = boxes[bi + 2];
            output[idx].box[3] = boxes[bi + 3];
        } else {
            output[idx].score = -FLT_MAX;
            output[idx].box[0] = 0.f;
            output[idx].box[1] = 0.f;
            output[idx].box[2] = 0.f;
            output[idx].box[3] = 0.f;
        }
    }
    __syncthreads();

    for (int k = 2; k <= aligned_num_boxes; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < aligned_num_boxes; idx += n_threads) {
                int partner = idx ^ j;
                if (partner > idx) {
                    box_score_pair pair_a = output[idx];
                    box_score_pair pair_b = output[partner];
                    bool descending = ((idx & k) == 0);
                    if ((descending && pair_a.score < pair_b.score) ||
                        (!descending && pair_a.score > pair_b.score)) {
                        output[idx] = pair_b;
                        output[partner] = pair_a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

static unsigned int next_power_of_two(unsigned int n) {
    if (n <= 1) return 1;
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    return n + 1;
}

// ---------------------------------------------------------------------------
// Test harness for bitonic_sort_boxes
// ---------------------------------------------------------------------------

static bool run_box_sort_test(const char* name,
                              const float* init_scores, const float* init_boxes,
                              int num_boxes) {
    printf("  %-45s ", name);

    unsigned int aligned = next_power_of_two(num_boxes);
    int total_box_floats = num_boxes * 4;

    float* orig_scores = static_cast<float*>(malloc(num_boxes * sizeof(float)));
    float* orig_boxes  = static_cast<float*>(malloc(total_box_floats * sizeof(float)));
    float* h_scores    = static_cast<float*>(malloc(num_boxes * sizeof(float)));
    float* h_boxes     = static_cast<float*>(malloc(total_box_floats * sizeof(float)));
    auto*  h_output    = static_cast<box_score_pair*>(malloc(aligned * sizeof(box_score_pair)));

    memcpy(orig_scores, init_scores, num_boxes * sizeof(float));
    memcpy(orig_boxes,  init_boxes,  total_box_floats * sizeof(float));
    memcpy(h_scores,    init_scores, num_boxes * sizeof(float));
    memcpy(h_boxes,     init_boxes,  total_box_floats * sizeof(float));

    float* d_scores = nullptr;
    float* d_boxes  = nullptr;
    box_score_pair* d_output = nullptr;

    HIP_CHECK(hipMalloc(&d_scores, num_boxes * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_boxes, total_box_floats * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, aligned * sizeof(box_score_pair)));

    HIP_CHECK(hipMemcpy(d_scores, h_scores, num_boxes * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_boxes, h_boxes, total_box_floats * sizeof(float), hipMemcpyHostToDevice));

    int block_size = (aligned < 1024) ? static_cast<int>(aligned) : 1024;
    hipLaunchKernelGGL(bitonic_sort_boxes, dim3(1), dim3(block_size), 0, 0,
                       d_boxes, d_scores, d_output,
                       num_boxes, static_cast<int>(aligned), 0.0f);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_scores, d_scores, num_boxes * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_boxes, d_boxes, total_box_floats * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_output, d_output, aligned * sizeof(box_score_pair), hipMemcpyDeviceToHost));

    bool passed = true;

    // Verify inputs were not modified.
    if (memcmp(h_scores, orig_scores, num_boxes * sizeof(float)) != 0) {
        printf("FAIL (scores array was modified)\n");
        passed = false;
    }
    if (passed && memcmp(h_boxes, orig_boxes, total_box_floats * sizeof(float)) != 0) {
        printf("FAIL (boxes array was modified)\n");
        passed = false;
    }

    // Verify output scores are in descending order.
    for (int i = 1; i < num_boxes && passed; i++) {
        float prev = h_output[i - 1].score;
        float curr = h_output[i].score;
        if (prev < curr) {
            printf("FAIL (not descending: idx %d: %.2f < %.2f)\n",
                   i - 1, prev, curr);
            passed = false;
        }
    }

    // Verify each sorted pair in output matches an original score-box pair.
    for (int i = 0; i < num_boxes && passed; i++) {
        box_score_pair& p = h_output[i];
        bool found = false;
        for (int j = 0; j < num_boxes; j++) {
            if (orig_scores[j] != p.score) continue;
            int oj = j * 4;
            if (orig_boxes[oj]     == p.box[0] &&
                orig_boxes[oj + 1] == p.box[1] &&
                orig_boxes[oj + 2] == p.box[2] &&
                orig_boxes[oj + 3] == p.box[3]) {
                found = true;
                break;
            }
        }
        if (!found) {
            printf("FAIL (box-score mismatch: idx %d)\n", i);
            passed = false;
        }
    }

    if (passed) printf("PASSED\n");

    // Print sorted output (truncate for large tests).
    int max_print = (num_boxes > 10) ? 10 : num_boxes;
    for (int i = 0; i < max_print; i++) {
        box_score_pair& p = h_output[i];
        printf("    [%d] score=%-8.2f box=(%.1f, %.1f, %.1f, %.1f)\n",
               i, p.score, p.box[0], p.box[1], p.box[2], p.box[3]);
    }
    if (max_print < num_boxes)
        printf("    ... (%d more)\n", num_boxes - max_print);

    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipFree(d_boxes));
    HIP_CHECK(hipFree(d_scores));
    free(h_output);
    free(h_boxes);
    free(h_scores);
    free(orig_boxes);
    free(orig_scores);

    return passed;
}

static bool test_bitonic_sort_boxes() {
    printf("=== Testing bitonic_sort_boxes ===\n");
    bool all_passed = true;

    // Test 1: Non-power-of-2 count
    {
        float scores[] = {3.f, 7.f, 1.f, 9.f, 5.f, 2.f, 8.f};
        float boxes[7 * 4];
        for (int i = 0; i < 7; i++)
            for (int c = 0; c < 4; c++)
                boxes[i * 4 + c] = static_cast<float>(i * 10 + c);

        if (!run_box_sort_test("Non-power-of-2 (7 boxes)", scores, boxes, 7))
            all_passed = false;
    }

    // Test 2: Power-of-2 count
    {
        float scores[] = {5.f, 3.f, 8.f, 1.f, 7.f, 2.f, 6.f, 4.f};
        float boxes[8 * 4];
        for (int i = 0; i < 8; i++)
            for (int c = 0; c < 4; c++)
                boxes[i * 4 + c] = static_cast<float>(i * 10 + c);

        if (!run_box_sort_test("Power-of-2 (8 boxes)", scores, boxes, 8))
            all_passed = false;
    }

    // Test 3: Already sorted (descending)
    {
        float scores[] = {10.f, 8.f, 6.f, 4.f, 2.f, 0.f};
        float boxes[6 * 4];
        for (int i = 0; i < 6; i++)
            for (int c = 0; c < 4; c++)
                boxes[i * 4 + c] = static_cast<float>(i * 10 + c);

        if (!run_box_sort_test("Already sorted descending (6 boxes)", scores, boxes, 6))
            all_passed = false;
    }

    // Test 4: Reverse sorted (ascending)
    {
        float scores[] = {0.f, 2.f, 4.f, 6.f, 8.f, 10.f};
        float boxes[6 * 4];
        for (int i = 0; i < 6; i++)
            for (int c = 0; c < 4; c++)
                boxes[i * 4 + c] = static_cast<float>(i * 10 + c);

        if (!run_box_sort_test("Reverse sorted ascending (6 boxes)", scores, boxes, 6))
            all_passed = false;
    }

    // Test 5: Single box
    {
        float scores[] = {42.f};
        float boxes[]  = {1.f, 2.f, 3.f, 4.f};

        if (!run_box_sort_test("Single box", scores, boxes, 1))
            all_passed = false;
    }

    // Test 6: Large random
    {
        const int nbox = 256;
        float scores[nbox];
        float boxes[nbox * 4];
        srand(123);
        for (int i = 0; i < nbox; i++)
            scores[i] = static_cast<float>(rand() % 100000) / 100.f;
        for (int i = 0; i < nbox * 4; i++)
            boxes[i] = static_cast<float>(rand() % 10000) / 10.f;

        if (!run_box_sort_test("Large random (256 boxes)", scores, boxes, nbox))
            all_passed = false;
    }

    printf("=== bitonic_sort_boxes: %s ===\n\n", all_passed ? "ALL PASSED" : "SOME FAILED");
    return all_passed;
}

// ---------------------------------------------------------------------------

int main() {
    bool boxes_ok = test_bitonic_sort_boxes();
    return boxes_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
