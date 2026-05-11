#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <vector>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    hipGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct nms_data
{
    float score;
    std::array<float, 4> box;
    int box_index;
};

// Sorts box-score pairs by score in descending order.
// Single block, single batch, single class.
// block size = min(aligned_num_boxes, 1024)
// aligned_num_boxes must be a power of 2.
//   boxes:  [num_boxes, 4]              (read-only)
//   scores: [num_boxes]                 (read-only)
//   output: [aligned_num_boxes]         of nms_dataa
//   TODO: Could sort on score and box_index and then gather boxes. Saves memory but then
//   needs to do the gather that would probably be slower.
__device__ void bitonic_sort_boxes(const float* boxes,
                                   const float* scores,
                                   nms_data* output,
                                   const int num_boxes,
                                   const int aligned_num_boxes)
{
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
            output[idx].box_index = idx;
        } else {
            output[idx].score = -FLT_MAX;
            output[idx].box[0] = 0.f;
            output[idx].box[1] = 0.f;
            output[idx].box[2] = 0.f;
            output[idx].box[3] = 0.f;
            output[idx].box_index = -1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= aligned_num_boxes; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < aligned_num_boxes; idx += n_threads) {
                int partner = idx ^ j;
                if (partner > idx) {
                    nms_data pair_a = output[idx];
                    nms_data pair_b = output[partner];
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

// a: [4] bounding box A
// b: [4] bounding box B
template <class T>
__device__ inline bool is_iou_over_threshold(const T* a, const T* b, const float threshold)
{
    T left = max(a[0], b[0]);
    T right = min(a[2], b[2]);
    T top = max(a[1], b[1]);
    T bottom = min(a[3], b[3]);
    T width = max(right - left, static_cast<T>(0));
    T height = max(bottom - top, static_cast<T>(0));
    // Do we need promoted type?
    T interS = static_cast<T>(width) * height;
    T Sa = (static_cast<T>(a[2]) - a[0]) * (a[3] - a[1]);
    T Sb = (static_cast<T>(b[2]) - b[0]) * (b[3] - b[1]);
    return (interS / (Sa + Sb - interS)) > threshold;
}   


// Generate IOU pair mask 
// block size = min(aligned_num_boxes, 1024)
// grid size = 1
// 
// sorted_data: dims[aligned_num_boxes] of nms_data (read-only). Only access dim[num_boxes] since rest are sentinal values.
// iou_mask: dims[num_boxes, num_boxes] output mask matrix for IOU values.
// TODO: Make iou_mask use uint32_t as bitmasks. Each thread will need exclusive access to each uint32_t.
// TODO: Distribute work better since doing by row each thread has 1 to num_boxes IoU calculations.
// TODO: Store only the part of the matrix used.
__device__ void old_make_iou_mask(const nms_data* sorted_data, bool* iou_mask, int num_boxes, float iou_threshold)
{
    int n_threads = blockDim.x;
    int tid = threadIdx.x;
    // Each thread does a row of the IoU mask
    for (int i = tid; i < num_boxes; i += n_threads)
    {
        int row_base = i * num_boxes;
        for (int j = i + 1; j < num_boxes; ++j)
        {
            // only need to fill upper triangular part of matrix
            iou_mask[row_base + j] = is_iou_over_threshold(
                sorted_data[i].box.data(),
                sorted_data[j].box.data(),
                iou_threshold
            ); 
        }
    }
}

__device__ inline int ceil_div (int x, int y)
{
    return (x + y - 1) / y;
}

// Packed upper triangular index calculation
// only works for j > i
__device__ inline int calc_idx (int i, int j, int N)
{
    assert(j > i);
    return (i * N - (i * (i + 1)) / 2) + j - (i + 1);
}

__device__ inline void fill_iou_mask_row (const nms_data* sorted_data, bool* iou_mask, int i, int N, float iou_threshold)
{
    for (int j = i + 1; j < N; ++j)
    {
        // only need to fill upper triangular part of matrix
        iou_mask[calc_idx(i, j, N)] = is_iou_over_threshold(
                sorted_data[i].box.data(),
                sorted_data[j].box.data(),
                iou_threshold
        ); 
    }
}

// Generate IOU pair mask 
// block size = min(aligned_num_boxes, 1024)
// NOTE: some tread inefficency possible because aligned_num_boxes >= num_boxes.
// grid size = 1
// 
// sorted_data: dims[aligned_num_boxes] of nms_data (read-only). Only access dim[num_boxes] since rest are sentinal values.
// iou_mask: dims[(N-1) * N / 2] output mask matrix for IOU values.
//  Storing only j > i indices of the triangular matrix. summation(g, 0, i) = (i * (i + 1)) / 2
//  N = num_boxes
// TODO: Make iou_mask use uint32_t as bitmasks. Each thread will need exclusive access to each uint32_t.
__device__ void make_iou_mask(const nms_data* sorted_data, bool* iou_mask, int N, float iou_threshold)
{
    int tid = threadIdx.x;
    int n_threads = blockDim.x;
    int half = N / 2;
    // Each thread does multiple of 2 rows to even out IoU work done by threads
    for (int i = tid; i < half; i += n_threads) {
        fill_iou_mask_row(sorted_data, iou_mask, i,         N, iou_threshold);
        fill_iou_mask_row(sorted_data, iou_mask, N - 1 - i, N, iou_threshold);
    }
    // Handling odd number of boxes
    if ((N & 1) and tid == 0) {
        fill_iou_mask_row(sorted_data, iou_mask, half, N, iou_threshold); // middle row
    }
}

// Filter out boxes in a sequential greedy manner.
// block size = min(aligned_num_boxes, 1024)
// grid size = 1
// nms_output:   [min(num_boxes, max_output_boxes_per_class), 3] as
//               [batch_index, class_index, box_index]. Only the first
//               *num_selected entries are written.
// num_selected: scalar count of kept boxes (written by thread 0).
__device__ void filter_nms_output(
    const nms_data* sorted_data,
    const bool* iou_mask,
    int64_t* nms_output,
    int64_t* num_selected,
    const int num_boxes,
    const int max_output_boxes_per_class,
    const float score_threshold)
{
    int n_threads = blockDim.x;
    int tid = threadIdx.x;

    // Initialize removed[] from score_threshold. nms_output is no longer
    // prefilled; the caller reads only the first *num_selected entries.
    extern __shared__ bool removed[];
    for (int idx = tid; idx < num_boxes; idx += n_threads)
    {
        removed[idx] = sorted_data[idx].score < score_threshold;
    }
    __syncthreads();

    int output_idx = 0;
    for (int i = 0; i < num_boxes; ++i)
    {
        if(output_idx >= max_output_boxes_per_class)
        {
            __syncthreads();
            break;
        }
        if (not removed[i])
        {
            if(tid == 0)
            {
                nms_output[output_idx * 3 + 0] = 0; // batch index
                nms_output[output_idx * 3 + 1] = 0; // class index
                nms_output[output_idx * 3 + 2] = sorted_data[i].box_index;
            }
            ++output_idx;
            for(int j = i + 1 + tid; j < num_boxes; j += n_threads)
            {
                removed[j] |= iou_mask[calc_idx(i, j, num_boxes)];
            }
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        *num_selected = static_cast<int64_t>(output_idx);
    }
}


// Fused NMS: sort + IoU mask + greedy filter in a single kernel launch.
// Single block, single batch, single class.
//   boxes:        [num_boxes, 4]                                       (read-only)
//   scores:       [num_boxes]                                          (read-only)
//   sorted_data:  [aligned_num_boxes]               of nms_data        (intermediate)
//   iou_mask:     [(num_boxes - 1) * num_boxes / 2] of bool, packed    (intermediate)
//   nms_output:   [min(num_boxes, max_output_boxes_per_class), 3]      (output)
//   num_selected: scalar int64_t count of kept boxes                   (output)
// Dynamic shared memory: num_boxes * sizeof(bool) for the removed[] array.
__global__ void nms_kernel(const float* boxes,
                           const float* scores,
                           nms_data* sorted_data,
                           bool* iou_mask,
                           int64_t* nms_output,
                           int64_t* num_selected,
                           int num_boxes,
                           int aligned_num_boxes,
                           int max_output_boxes_per_class,
                           float score_threshold,
                           float iou_threshold)
{
    bitonic_sort_boxes(boxes, scores, sorted_data, num_boxes, aligned_num_boxes);
    __syncthreads();
    make_iou_mask(sorted_data, iou_mask, num_boxes, iou_threshold);
    __syncthreads();
    filter_nms_output(sorted_data, iou_mask, nms_output, num_selected,
                      num_boxes, max_output_boxes_per_class, score_threshold);
}

/*
// serial version of filter_nms_output
// need to prefill nms_output with padding values
std::array<float, 4> selected_box;
std::array<bool, num_boxes> removed;
removed.fill(False);
int output_idx = 0;
for (int i = 0; i < num_boxes; ++i)
{
    if(not removed[i])
    {
        selected_box = sorted_data[i].box;
        nms_output[output_idx + 0] = 0;
        nms_output[output_idx + 1] = 0;
        nms_output[output_idx + 2] = sorted_data[i].box_index;
        ++output_idx;
        for (int j = 0; j < num_boxes; ++j)
        {
            removed[j] = not iou_mask[i*num_boxes + j];
        }
    }
}


// version iterating over output array (not sure it's any better)
std::array<float, 4> selected_box;
std::array<bool, num_boxes> removed;
removed.fill(False);
int box_idx = 0;
for (int out_idx = 0; out_idx < num_boxes; ++out_idx)
{
    if(box_idx >= num_boxes)
    {
        nms_output[out_idx] = pad;
    }
    else
    {
        selected_box = sorted_data[box_idx].box;
        nms_output[out_idx] = selected_box;
        for (int j = 0; j < num_boxes; ++j)
        {
            removed[j] = not iou_mask[box_idx*num_boxes + j];
        }
        do { ++box_idx } while (removed[box_idx] and box_idx < num_boxes);
    }
}
*/

static unsigned int next_power_of_two(unsigned int n)
{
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
// Test harness
// ---------------------------------------------------------------------------

// Host mirror of the device-side calc_idx for the packed upper-triangular
// iou_mask layout. Only valid for j > i.
static inline int host_calc_idx(int i, int j, int N)
{
    return (i * N - (i * (i + 1)) / 2) + j - (i + 1);
}

static bool run_nms_test(const char* name,
                         const std::vector<float>& h_boxes,
                         const std::vector<float>& h_scores,
                         float score_threshold,
                         float iou_threshold,
                         int max_output_boxes_per_class,
                         const std::vector<int>& expected_indices) {
    int num_boxes = static_cast<int>(h_scores.size());
    int expected_count = static_cast<int>(expected_indices.size());
    printf("  %-50s ", name);

    unsigned int aligned = next_power_of_two(num_boxes);
    int block_size = (aligned < 1024) ? static_cast<int>(aligned) : 1024;

    float *d_boxes, *d_scores;
    nms_data *d_sorted;
    bool *d_iou_mask;
    int64_t *d_nms_output;
    int64_t *d_num_selected;

    HIP_CHECK(hipMalloc(&d_boxes, num_boxes * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_scores, num_boxes * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sorted, aligned * sizeof(nms_data)));
    int iou_mat_size = (num_boxes - 1) * num_boxes / 2;
    // Avoid hipMalloc(0) for the N=1 case (no upper-triangular pairs).
    HIP_CHECK(hipMalloc(&d_iou_mask, std::max(iou_mat_size, 1) * sizeof(bool)));
    int output_capacity = std::min(num_boxes, max_output_boxes_per_class);
    // Avoid hipMalloc(0) when max_output_boxes_per_class == 0.
    HIP_CHECK(hipMalloc(&d_nms_output, std::max(output_capacity, 1) * 3 * sizeof(int64_t)));
    HIP_CHECK(hipMalloc(&d_num_selected, sizeof(int64_t)));

    HIP_CHECK(hipMemcpy(d_boxes, h_boxes.data(), num_boxes * 4 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_scores, h_scores.data(), num_boxes * sizeof(float), hipMemcpyHostToDevice));

    // assuming num_boxes < 64000  (64KB L2)
    size_t shared_bytes = num_boxes * sizeof(bool);
    hipLaunchKernelGGL(nms_kernel, dim3(1), dim3(block_size), shared_bytes, 0,
                       d_boxes, d_scores, d_sorted, d_iou_mask, d_nms_output,
                       d_num_selected,
                       num_boxes, static_cast<int>(aligned),
                       max_output_boxes_per_class, score_threshold, iou_threshold);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<nms_data> h_sorted(aligned);
    // iou_mask uses a packed upper-triangular layout: only (i, j) with j > i.
    std::vector<bool> h_iou_mask(iou_mat_size);
    std::vector<int64_t> h_nms_output(std::max(output_capacity, 1) * 3);
    int64_t h_num_selected = 0;

    HIP_CHECK(hipMemcpy(h_sorted.data(), d_sorted, aligned * sizeof(nms_data), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_nms_output.data(), d_nms_output,
                        std::max(output_capacity, 1) * 3 * sizeof(int64_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_num_selected, d_num_selected, sizeof(int64_t), hipMemcpyDeviceToHost));

    // std::vector<bool> is bit-packed; copy via a temporary byte buffer.
    if (iou_mat_size > 0) {
        std::vector<char> mask_buf(iou_mat_size);
        HIP_CHECK(hipMemcpy(mask_buf.data(), d_iou_mask, iou_mat_size * sizeof(bool), hipMemcpyDeviceToHost));
        for (int i = 0; i < iou_mat_size; i++)
            h_iou_mask[i] = mask_buf[i];
    }

    bool passed = true;

    if (h_num_selected != static_cast<int64_t>(expected_count)) {
        printf("FAIL (num_selected: expected %d, got %lld)\n",
               expected_count, (long long)h_num_selected);
        passed = false;
    }

    for (int i = 0; i < expected_count && passed; i++) {
        int64_t got = h_nms_output[i * 3 + 2];
        if (got != expected_indices[i]) {
            printf("FAIL (output[%d]: expected box %d, got %lld)\n",
                   i, expected_indices[i], (long long)got);
            passed = false;
        }
    }

    if (passed) printf("PASSED\n");

    printf("    Sorted order: ");
    for (int i = 0; i < num_boxes; i++)
        printf("[box%d s=%.1f] ", h_sorted[i].box_index, h_sorted[i].score);
    printf("\n");

    printf("    Params: score_threshold=%.2f  iou_threshold=%.2f  max_output=%d\n",
           score_threshold, iou_threshold, max_output_boxes_per_class);
    printf("    IoU mask (threshold=%.2f, packed upper triangular; '.' = unused):\n",
           iou_threshold);
    printf("        ");
    for (int j = 0; j < num_boxes; j++)
        printf(" %2d", j);
    printf("   (sorted position)\n");
    for (int i = 0; i < num_boxes; i++) {
        printf("      %d:", i);
        for (int j = 0; j < num_boxes; j++) {
            if (j > i)
                printf("  %d", h_iou_mask[host_calc_idx(i, j, num_boxes)] ? 1 : 0);
            else
                printf("  .");
        }
        printf("   (box%d)\n", h_sorted[i].box_index);
    }

    printf("    num_selected=%lld  Kept boxes: ", (long long)h_num_selected);
    for (int64_t i = 0; i < h_num_selected; i++)
        printf("box%lld ", (long long)h_nms_output[i * 3 + 2]);
    printf("\n");

    HIP_CHECK(hipFree(d_num_selected));
    HIP_CHECK(hipFree(d_nms_output));
    HIP_CHECK(hipFree(d_iou_mask));
    HIP_CHECK(hipFree(d_sorted));
    HIP_CHECK(hipFree(d_scores));
    HIP_CHECK(hipFree(d_boxes));

    return passed;
}

int main() {
    printf("=== NMS Pipeline Tests ===\n");
    bool all_passed = true;

    // Test 1: No overlap — all boxes kept
    if (!run_nms_test("No overlap (4 boxes, all kept)",
                      {0,0,10,10,  20,0,30,10,  0,20,10,30,  20,20,30,30},
                      {5.f, 3.f, 8.f, 1.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {2, 0, 1, 3}))
        all_passed = false;

    // Test 2: Identical boxes, unsorted — only highest score kept
    //   Scores shuffled: B1 has highest (9), sort → [B1, B3, B0, B2]
    //   All IoU=1.0 → only B1 kept
    if (!run_nms_test("Identical boxes, unsorted (1 kept)",
                      {0,0,10,10,  0,0,10,10,  0,0,10,10,  0,0,10,10},
                      {5.f, 9.f, 3.f, 7.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {1}))
        all_passed = false;

    // Test 3: Partial overlap, unsorted, thresh=0.3
    //   Scores: [5, 3, 9, 7] → sort: [B2(9), B3(7), B0(5), B1(3)]
    //   IoU(B2,B1)=0.333>0.3 → suppress B1. Keep B2, B3, B0.
    if (!run_nms_test("Partial overlap, unsorted, thresh=0.3",
                      {0,0,10,10,  5,0,15,10,  10,0,20,10,  30,0,40,10},
                      {5.f, 3.f, 9.f, 7.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.3f,
                      /*max_output=*/4, {2, 3, 0}))
        all_passed = false;

    // Test 4: Same boxes, unsorted, higher threshold 0.5
    //   IoU(B2,B1)=0.333<0.5 → all kept
    if (!run_nms_test("Same boxes, unsorted, thresh=0.5 (all kept)",
                      {0,0,10,10,  5,0,15,10,  10,0,20,10,  30,0,40,10},
                      {5.f, 3.f, 9.f, 7.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {2, 3, 0, 1}))
        all_passed = false;

    // Test 5: Chain overlap, unsorted scores
    //   5 boxes sliding right by 3 units, each 10 wide
    //   Scores: [6, 2, 10, 4, 8] → sort: [B2(10), B4(8), B0(6), B3(4), B1(2)]
    //   B2 kept → suppress B3(IoU≈0.54), B1(IoU≈0.54)
    //   B4 kept, B0 kept
    if (!run_nms_test("Chain overlap, unsorted, thresh=0.3",
                      {0,0,10,10,  3,0,13,10,  6,0,16,10,  9,0,19,10,  12,0,22,10},
                      {6.f, 2.f, 10.f, 4.f, 8.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.3f,
                      /*max_output=*/5, {2, 4, 0}))
        all_passed = false;

    // Test 6: Unsorted, high-score box in middle position
    //   B1,B3,B0 identical at [0,0,10,10], B2 isolated at [20,0,30,10]
    //   Scores: [1, 3, 7, 2] → sort: [B2(7), B1(3), B3(2), B0(1)]
    //   B2 kept. B1 kept → suppress B3,B0 (IoU=1.0>0.5).
    if (!run_nms_test("Unsorted, high score in middle (2 kept)",
                      {0,0,10,10,  0,0,10,10,  20,0,30,10,  0,0,10,10},
                      {1.f, 3.f, 7.f, 2.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {2, 1}))
        all_passed = false;

    // Test 7: Single box
    if (!run_nms_test("Single box",
                      {0,0,10,10},
                      {5.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/1, {0}))
        all_passed = false;

    // -----------------------------------------------------------------------
    // score_threshold tests
    // -----------------------------------------------------------------------

    // Test S1: score_threshold filters low-scoring boxes (no IoU overlap).
    //   4 disjoint boxes, scores [1, 5, 9, 3] → sort: [B2(9), B1(5), B3(3), B0(1)]
    //   With threshold=4.0 → B3 and B0 removed. Keep B2, B1.
    if (!run_nms_test("score_threshold filters low scores",
                      {0,0,10,10,  20,0,30,10,  0,20,10,30,  20,20,30,30},
                      {1.f, 5.f, 9.f, 3.f},
                      /*score_threshold=*/4.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {2, 1}))
        all_passed = false;

    // Test S2: score_threshold above all scores → no outputs.
    if (!run_nms_test("score_threshold above all scores (0 kept)",
                      {0,0,10,10,  20,0,30,10,  0,20,10,30,  20,20,30,30},
                      {1.f, 5.f, 9.f, 3.f},
                      /*score_threshold=*/100.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/4, {}))
        all_passed = false;

    // Test S3: score_threshold short-circuits boxes that IoU would have kept.
    //   Same chain layout as Test 5. sort: [B2(10), B4(8), B0(6), B3(4), B1(2)]
    //   threshold=5.0 pre-removes B3(4), B1(2). Surviving sweep keeps B2, B4, B0.
    if (!run_nms_test("score_threshold + IoU sweep",
                      {0,0,10,10,  3,0,13,10,  6,0,16,10,  9,0,19,10,  12,0,22,10},
                      {6.f, 2.f, 10.f, 4.f, 8.f},
                      /*score_threshold=*/5.0f, /*iou_threshold=*/0.3f,
                      /*max_output=*/5, {2, 4, 0}))
        all_passed = false;

    // -----------------------------------------------------------------------
    // max_output_boxes_per_class tests
    // -----------------------------------------------------------------------

    // Test M1: cap truncates below the natural NMS count.
    //   Same disjoint layout as Test 1. sort: [B2(8), B0(5), B1(3), B3(1)]
    //   With max=2 → only top-2 kept.
    if (!run_nms_test("max_output cap below natural count",
                      {0,0,10,10,  20,0,30,10,  0,20,10,30,  20,20,30,30},
                      {5.f, 3.f, 8.f, 1.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/2, {2, 0}))
        all_passed = false;

    // Test M2: cap above natural count is a no-op.
    //   Identical-boxes layout: only B1 survives NMS regardless of cap.
    if (!run_nms_test("max_output cap above natural count",
                      {0,0,10,10,  0,0,10,10,  0,0,10,10,  0,0,10,10},
                      {5.f, 9.f, 3.f, 7.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/10, {1}))
        all_passed = false;

    // Test M3: cap of 1 keeps only the top-scoring box.
    //   Disjoint layout, sort: [B2(8), B0(5), B1(3), B3(1)]. max=1 → only B2.
    if (!run_nms_test("max_output cap of 1",
                      {0,0,10,10,  20,0,30,10,  0,20,10,30,  20,20,30,30},
                      {5.f, 3.f, 8.f, 1.f},
                      /*score_threshold=*/0.0f, /*iou_threshold=*/0.5f,
                      /*max_output=*/1, {2}))
        all_passed = false;

    printf("=== NMS: %s ===\n", all_passed ? "ALL PASSED" : "SOME FAILED");
    return all_passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
