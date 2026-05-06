#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <array>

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
//   boxes:  [num_boxes, 4]              (read-only)
//   scores: [num_boxes]                 (read-only)
//   output: [aligned_num_boxes]         of nms_data
__global__ void bitonic_sort_boxes((const float)* boxes,
                                   (const float)* scores,
                                   nms_data* output,
                                   const int num_boxes,
                                   const int aligned_num_boxes,
                                   const float score_threshold)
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
            output[idx].box_index = bi;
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
    T Sb = (static<T>(b[2]) - b[0]) * (b[3] - b[1]);
    return (interS / (Sa + Sb - interS)) > threshold;
}   


// Generate IOU pair mask 
// block size = min(aligned_num_boxes, 1024)
// grid size = 1
// 
// sorted_data: dims[aligned_num_boxes] of nms_data (read-only). Only access dim[num_boxes] since rest are sentinal values.
// iou_mask: dims[num_boxes, num_boxes] output mask matrix for IOU values
// TODO: make iou_mask use uint32_t as bitmasks. Each thread will need exclusive access to each uint32_t.
__global__ void make_iou_mask(nms_data* sorted_data, bool* iou_mask, int num_boxes, float iou_threshold)
{
    int n_threads = blockDim.x;
    int tid = threadIdx.x;
    // Each thread does a row of the IoU mask
    for (int i = tid; i < num_boxes; i += n_threads)
    {
        int row_base = i * num_boxes;
        for (int j = 0; j < num_boxes; ++j)
        {
            if (j < i)
            {
                out_mask[row_base + j] = 0;
            }
            else
            {
                out_mask[row_base + j] = is_iou_over_threshold(
                    sorted_data[i].boxes.data(),
                    sorted_data[i + j].boxes.data(),
                    iou_threshold
                ); 
            }
        }
    }
}


// Filter out boxes in a sequential greedy manner.
// block size = min(aligned_num_boxes, 1024)
// grid size = 1
// nms_output : [num_boxes, 3] as [batch_index, class_index, box_index] with padded values after num_selected_boxes
__global__ void filter_nms_output(const nms_data* sorted_data, const bool* iou_mask, int64_t* nms_output, const int num_boxes)
{
    int n_threads = blockDim.x;
    int tid = threadIdx.x;

    // fill nms_output and removed with pad value
    __shared__ bool removed[num_boxes];
    for (int idx = tid; idx < num_boxes; idx += 3 * n_threads)
    {
        nms_output[idx + 0] = 0.f;
        nms_output[idx + 1] = 0.f;
        nms_output[idx + 2] = 0.f;
        removed[idx] = false;
    }
    __syncthreads();

    int output_idx = 0;
    for (int i = 0; i < num_boxes; ++i)
    {
        if (not removed[i])
        {
            nms_output[output_idx + 0] = 0; // batch index
            nms_output[output_idx + 1] = 0; // class index
            nms_output[output_idx + 2] = sorted_data[i].box_index;
            ++output_idx;
            for(int j = tid; j < num_boxes; j += n_threads)
            {
                removed[j] = not iou_mask[i * num_boxes + j];
            }
        }
        __syncthreads();
    }

}

/*
// serial version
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


int main(int argc, char** argv)
{
}
