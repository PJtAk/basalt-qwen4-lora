// The same MTP graph may be replayed cold, after a parked restore, or after a
// same-name reload. Only the step records change: verify the exact ids and width.
#include "basalt/models/qwen4exp/decode/draft_prefix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "lora_draft_window_parity: %s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t result) {
    require(result == cudaSuccess, cudaGetErrorString(result));
}

void replay(bool isolated, int window) {
    constexpr int n = 4;
    const int stride = window + 8;
    std::vector<int32_t> steps(n * 4), ids(n * stride);
    const size_t step_bytes = steps.size() * sizeof(int32_t), id_bytes = ids.size() * sizeof(int32_t);
    int32_t *dev_steps = nullptr, *dev_ids = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaMalloc(&dev_steps, step_bytes));
    check(cudaMalloc(&dev_ids, id_bytes));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    basalt::kernels::window_ids(dev_steps, n, window, dev_ids, stride, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    for (const int resume : {0, 4096, 4110, 32, 0}) {
        const int end[n] = {1, 4111, 4112, 8192};
        for (int i = 0; i < n; ++i) {
            steps[4 * i] = end[i] - 1;
            steps[4 * i + 1] = end[i];
            steps[4 * i + 2] = isolated ? basalt::core::mtp_floor_record(std::min(resume, end[i] - 1)) : end[i] / 4;
            steps[4 * i + 3] = end[i];
        }
        check(cudaMemcpyAsync(dev_steps, steps.data(), step_bytes, cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(dev_ids, 0xff, id_bytes, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(steps.data(), dev_steps, step_bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(ids.data(), dev_ids, id_bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            const int floor = isolated ? std::min(resume, end[i] - 1) : 0;
            const int start = std::max(floor, end[i] - window);
            const int width = end[i] - start;
            require(steps[4 * i] == end[i] - 1 && steps[4 * i + 1] == end[i], "absolute positions changed");
            require(steps[4 * i + 2] == (isolated ? ~floor : end[i] / 4), "step input overwritten");
            require(steps[4 * i + 3] == width, "wrong attention width");
            for (int j = 0; j < stride; ++j)
                require(ids[i * stride + j] == (j < width ? start + j : -1), "wrong cell id or write outside width");
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(dev_steps));
    check(cudaFree(dev_ids));
}
}  // namespace

int main() {
    int devices = 0;
    const cudaError_t result = cudaGetDeviceCount(&devices);
    if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver || (result == cudaSuccess && devices == 0)) {
        std::puts("SKIP: no CUDA device or driver");
        return 77;
    }
    check(result);
    replay(false, 1024);
    replay(true, 1024);
    replay(true, 8192);
    return 0;
}
