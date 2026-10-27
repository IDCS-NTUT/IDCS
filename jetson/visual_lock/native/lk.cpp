#include "lk.h"
#include "lk_kernels_cubin.h"
#include <stdexcept>
#include <string>

namespace idcs_lk {
namespace {
void cu(CUresult r, const char *what) {
    if (r == CUDA_SUCCESS) return;
    const char *name = nullptr; cuGetErrorName(r, &name);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : "CUDA error"));
}
}
Kernels::Current::Current(CUcontext c) { cu(cuCtxPushCurrent(c), "push context"); }
Kernels::Current::~Current() { CUcontext ignored; cuCtxPopCurrent(&ignored); }

void Kernels::create() {
    cu(cuInit(0), "cuInit");
    cu(cuDeviceGet(&device_, 0), "device");
    cu(cuDevicePrimaryCtxRetain(&context_, device_), "primary context");
    Current on(context_);
    cu(cuModuleLoadData(&module_, lk_kernels_cubin), "LK module");
    cu(cuModuleGetFunction(&flow_, module_, "idcs_lk_forward_backward"), "LK kernel");
    cu(cuModuleGetFunction(&downsample_, module_, "idcs_lk_downsample"), "pyramid kernel");
}
void Kernels::destroy() {
    if (!context_) return;
    { Current on(context_); if (module_) cuModuleUnload(module_); }
    cuDevicePrimaryCtxRelease(device_);
    context_ = nullptr; module_ = nullptr;
}
Pyramid Kernels::pyramid(int width, int height) {
    Current on(context_);
    Pyramid p{};
    for (auto &l : p.level) {
        CUdeviceptr pixels; size_t pitch;
        cu(cuMemAllocPitch(&pixels, &pitch, width, height, 4), "pyramid level");
        l = {pixels, (int)pitch, width, height};
        width = (width + 1) / 2; height = (height + 1) / 2;
    }
    return p;
}
void Kernels::release(Pyramid &p) {
    if (!context_) return;
    Current on(context_);
    for (auto &l : p.level) if (l.pixels) { cuMemFree(l.pixels); l.pixels = 0; }
}
Flow *Kernels::flow(CUdeviceptr &device) {
    Current on(context_);
    void *host = nullptr;
    cu(cuMemHostAlloc(&host, sizeof(Flow), CU_MEMHOSTALLOC_DEVICEMAP), "LK buffers");
    cu(cuMemHostGetDevicePointer(&device, host, 0), "LK buffer address");
    return static_cast<Flow *>(host);
}
void Kernels::release(Flow *host) {
    if (!context_ || !host) return;
    Current on(context_);
    cuMemFreeHost(host);
}
// The launches below run on VPI's worker thread inside a CUDA host function,
// where VPI's (primary) context is current.
void Kernels::build(const Pyramid &p, CUdeviceptr gray, int pitch, CUstream stream) {
    const Level &l0 = p.level[0];
    CUDA_MEMCPY2D c{};
    c.srcMemoryType = c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.srcDevice = gray; c.srcPitch = pitch; c.dstDevice = l0.pixels; c.dstPitch = l0.pitch;
    c.WidthInBytes = l0.width; c.Height = l0.height;
    cu(cuMemcpy2DAsync(&c, stream), "pyramid base");
    for (int l = 1; l < LEVELS; ++l) {
        Level from = p.level[l - 1], to = p.level[l];
        void *args[] = {&from, &to};
        cu(cuLaunchKernel(downsample_, (to.width + 31) / 32, (to.height + 7) / 8, 1, 32, 8, 1,
                          0, stream, args, nullptr), "pyramid kernel");
    }
}
void Kernels::copy(const Pyramid &from, const Pyramid &to, CUstream stream) {
    for (int l = 0; l < LEVELS; ++l) {
        CUDA_MEMCPY2D c{};
        c.srcMemoryType = c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        c.srcDevice = from.level[l].pixels; c.srcPitch = from.level[l].pitch;
        c.dstDevice = to.level[l].pixels; c.dstPitch = to.level[l].pitch;
        c.WidthInBytes = to.level[l].width; c.Height = to.level[l].height;
        cu(cuMemcpy2DAsync(&c, stream), "pyramid copy");
    }
}
void Kernels::forward_backward(const Pyramid &a, const Pyramid &b, CUdeviceptr flow, int n,
                               bool guess_forward, bool guess_backward, CUstream stream) {
    if (n <= 0) return;
    if (n > MAX_POINTS) throw std::runtime_error("too many LK points");
    Pyramid pa = a, pb = b;
    int gf = guess_forward, gb = guess_backward;
    void *args[] = {&pa, &pb, &flow, &gf, &gb};
    cu(cuLaunchKernel(flow_, n, 1, 1, 256, 1, 1, 0, stream, args, nullptr), "LK kernel");
}
}  // namespace idcs_lk
