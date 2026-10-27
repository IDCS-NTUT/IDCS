// Pyramidal LK flow for the visual lock on its own CUDA kernels. VPI runs each
// LK pass as several launches and needs a host wait between a forward pass and
// the backward pass that starts from its output (Orin 2026-10-27: 4.6 ms for
// forward + backward of 32 points against 0.36 ms here, both under live load).
// Here one block per point runs forward then backward in a single launch.
//
// Driver API only, like VPI: loading the CUDA runtime beside VPI made the
// NVIDIA EGL library initialise itself during process exit and double-free.
#pragma once
#include <cuda.h>
#include <cstdint>

namespace idcs_lk {
constexpr int LEVELS = 3, WINDOW = 15, ITERATIONS = 12, MAX_POINTS = 64;

// Shared with lk_kernels.cu (passed by value to the kernels).
struct Point { float x, y; };
struct Level { unsigned long long pixels; int pitch, width, height; };
struct Pyramid { Level level[LEVELS]; };   // level 0 is a copy of the frame's gray image
// Host-mapped (zero-copy) inputs and outputs of one forward+backward launch.
struct Flow {
    Point points[MAX_POINTS];    // start positions in A
    Point guess[MAX_POINTS];     // forward start positions in B (when guessed)
    Point forward[MAX_POINTS], backward[MAX_POINTS];
    uint8_t forward_lost[MAX_POINTS], backward_lost[MAX_POINTS];
};

// One per tracker, in the device's primary context (the one VPI uses).
class Kernels {
public:
    void create();
    void destroy();
    Pyramid pyramid(int width, int height);
    void release(Pyramid &p);
    // Host pointer of a mapped Flow; its device address goes to forward_backward.
    Flow *flow(CUdeviceptr &device);
    void release(Flow *host);
    // Gray (pitch linear, device-readable) -> level 0 copy, then 5x5 binomial
    // blur and 2x decimation with clamped borders: VPI's Gaussian pyramid,
    // bit for bit.
    void build(const Pyramid &p, CUdeviceptr gray, int pitch, CUstream stream);
    void copy(const Pyramid &from, const Pyramid &to, CUstream stream);
    // Forward A->B for n points (from `guess` when guess_forward, else from
    // the point itself), then backward B->A from each forward result (from
    // the original point when guess_backward, else from the forward result).
    void forward_backward(const Pyramid &a, const Pyramid &b, CUdeviceptr flow, int n,
                          bool guess_forward, bool guess_backward, CUstream stream);
private:
    CUdevice device_ = 0;
    CUcontext context_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction downsample_ = nullptr, flow_ = nullptr;
    struct Current { Current(CUcontext c); ~Current(); };
};
}
