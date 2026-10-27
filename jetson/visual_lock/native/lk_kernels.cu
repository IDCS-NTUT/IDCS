// Device code for lk.h, built into an embedded cubin (no CUDA runtime).
#include <cstdint>

namespace {
constexpr int LEVELS = 3, WINDOW = 15, ITERATIONS = 12, MAX_POINTS = 64, THREADS = 256;  // THREADS >= WINDOW^2
struct Point { float x, y; };
struct Level { unsigned long long pixels; int pitch, width, height; };
struct Pyramid { Level level[LEVELS]; };
struct Flow {
    Point points[MAX_POINTS], guess[MAX_POINTS], forward[MAX_POINTS], backward[MAX_POINTS];
    uint8_t forward_lost[MAX_POINTS], backward_lost[MAX_POINTS];
};

__device__ __forceinline__ float pixel(const Level &l, int x, int y) {
    x = min(max(x, 0), l.width - 1); y = min(max(y, 0), l.height - 1);
    return __ldg(reinterpret_cast<const uint8_t *>(l.pixels) + (size_t)y * l.pitch + x);
}
__device__ __forceinline__ float bilinear(const Level &l, float x, float y) {
    const float fx = floorf(x), fy = floorf(y), ax = x - fx, ay = y - fy;
    const int ix = (int)fx, iy = (int)fy;
    return (1 - ay) * ((1 - ax) * pixel(l, ix, iy) + ax * pixel(l, ix + 1, iy))
         + ay * ((1 - ax) * pixel(l, ix, iy + 1) + ax * pixel(l, ix + 1, iy + 1));
}
// Block-wide sums in a fixed order, so results are deterministic.
template<int N> __device__ void block_sum(float (&v)[N], float *shared) {
    for (int k = 0; k < N; ++k)
        for (int offset = 16; offset; offset >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], offset);
    const int warp = threadIdx.x >> 5;
    __syncthreads();
    if (!(threadIdx.x & 31)) for (int k = 0; k < N; ++k) shared[warp * N + k] = v[k];
    __syncthreads();
    for (int k = 0; k < N; ++k) {
        float s = 0;
        for (int w = 0; w < THREADS / 32; ++w) s += shared[w * N + k];
        v[k] = s;
    }
}
// Bouguet pyramidal LK for one point; false when lost (flat window or the
// result leaves the image).
__device__ bool track(const Pyramid &a, const Pyramid &b, Point p, bool guessed, Point guess,
                      Point &out, float *shared) {
    const int t = threadIdx.x, half = WINDOW / 2;
    const bool active = t < WINDOW * WINDOW;
    const float wx = active ? t % WINDOW - half : 0, wy = active ? t / WINDOW - half : 0;
    float scale = 1.f / (1 << (LEVELS - 1));
    float gx = guessed ? (guess.x - p.x) * scale : 0, gy = guessed ? (guess.y - p.y) * scale : 0;
    for (int l = LEVELS - 1; l >= 0; --l, scale *= 2) {
        const Level &la = a.level[l], &lb = b.level[l];
        const float qx = p.x * scale, qy = p.y * scale;
        float I = 0, Ix = 0, Iy = 0;
        if (active) {
            const float x = qx + wx, y = qy + wy;
            I = bilinear(la, x, y);
            Ix = .5f * (bilinear(la, x + 1, y) - bilinear(la, x - 1, y));
            Iy = .5f * (bilinear(la, x, y + 1) - bilinear(la, x, y - 1));
        }
        float G[3] = {Ix * Ix, Ix * Iy, Iy * Iy};
        block_sum(G, shared);
        const float det = G[0] * G[2] - G[1] * G[1];
        const float min_eigen = .5f * (G[0] + G[2] - sqrtf((G[0] - G[2]) * (G[0] - G[2]) + 4 * G[1] * G[1]))
                                / (WINDOW * WINDOW);
        if (!(min_eigen >= 1e-2f) || !(det > 0)) return false;
        float dx = 0, dy = 0;
        for (int i = 0; i < ITERATIONS; ++i) {
            const float e = active ? I - bilinear(lb, qx + gx + dx + wx, qy + gy + dy + wy) : 0;
            float m[2] = {e * Ix, e * Iy};
            block_sum(m, shared);
            const float ux = (G[2] * m[0] - G[1] * m[1]) / det, uy = (G[0] * m[1] - G[1] * m[0]) / det;
            dx += ux; dy += uy;
            if (ux * ux + uy * uy < 1e-4f) break;
        }
        gx += dx; gy += dy;
        if (l) { gx *= 2; gy *= 2; }
    }
    out = {p.x + gx, p.y + gy};
    return isfinite(out.x) && isfinite(out.y) && out.x >= 0 && out.y >= 0
        && out.x <= a.level[0].width - 1 && out.y <= a.level[0].height - 1;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS)
idcs_lk_forward_backward(Pyramid a, Pyramid b, Flow *flow, int guess_forward, int guess_backward) {
    __shared__ float shared[THREADS / 32 * 3];
    const int i = blockIdx.x;
    const Point p = flow->points[i];
    Point f = {NAN, NAN}, r = {NAN, NAN};
    const bool forward = track(a, b, p, guess_forward, flow->guess[i], f, shared);
    const bool backward = forward && track(b, a, f, guess_backward, p, r, shared);
    if (!threadIdx.x) {
        flow->forward[i] = f; flow->backward[i] = r;
        flow->forward_lost[i] = !forward; flow->backward_lost[i] = !backward;
    }
}
extern "C" __global__ void idcs_lk_downsample(Level from, Level to) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= to.width || y >= to.height) return;
    const int k[5] = {1, 4, 6, 4, 1};
    int sum = 0;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) sum += k[j + 2] * k[i + 2] * (int)pixel(from, 2 * x + i, 2 * y + j);
    reinterpret_cast<uint8_t *>(to.pixels)[(size_t)y * to.pitch + x] = (uint8_t)((sum + 128) >> 8);
}
