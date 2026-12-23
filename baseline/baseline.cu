// Unverified CUDA C++ / cuBLAS baseline for the Rattle-PTX kernels.
//
//   baseline fma    <GiB>   <iters>
//   baseline reduce <GiB>   <iters>
//   baseline gemm   <N>     <iters>
//
// fma/reduce use hand-written CUDA C++ kernels analogous to the verified PTX
// ones; gemm uses cuBLAS SGEMM. Timings are the mean and std dev over <iters>
// event-timed iterations after warmup; fma/reduce report GB/s (read+write and
// read respectively), gemm reports GFLOPS.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); std::exit(1); } } while (0)

__global__ void fma_kernel(float* x, unsigned long long n, float alpha) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = fmaf(x[i], alpha, alpha);
}

__global__ void reduce_kernel(const float* x, float* out, unsigned long long n) {
  __shared__ float s[256];
  int tid = threadIdx.x;
  unsigned long long base = (unsigned long long)blockIdx.x * 65536ull + tid;
  float sum = 0.0f;
  for (int k = 0; k < 256; ++k) {
    unsigned long long idx = base + (unsigned long long)k * 256ull;
    if (idx < n) sum += x[idx];
  }
  s[tid] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

__global__ void fill_kernel(float* x, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = (float)(i & 7) * 0.015625f;
}

struct Stats { double mean, sd; };

static Stats stats(const std::vector<float>& v) {
  double m = 0.0;
  for (float x : v) m += x;
  m /= (double)v.size();
  double var = 0.0;
  for (float x : v) var += (x - m) * (x - m);
  var /= (double)v.size();
  return Stats{m, std::sqrt(var)};
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: baseline fma|reduce <GiB> <iters> | gemm <N> <iters>\n");
    return 2;
  }
  std::string kernel = argv[1];
  int iters = argc > 3 ? std::atoi(argv[3]) : 20;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (kernel == "gemm") {
    int n = std::atoi(argv[2]);
    size_t bytes = (size_t)n * n * sizeof(float);
    float *A, *B, *C;
    CK(cudaMalloc(&A, bytes));
    CK(cudaMalloc(&B, bytes));
    CK(cudaMalloc(&C, bytes));
    CK(cudaMemset(A, 0, bytes));
    CK(cudaMemset(B, 0, bytes));
    int threads = 256, blocks = (int)((n * (long long)n + threads - 1) / threads);
    fill_kernel<<<blocks, threads>>>(A, (unsigned long long)n * n);
    fill_kernel<<<blocks, threads>>>(B, (unsigned long long)n * n);
    CK(cudaDeviceSynchronize());

    cublasHandle_t h;
    cublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < 3; ++i)
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A, n, B, n, &beta, C, n);
    CK(cudaDeviceSynchronize());

    std::vector<float> times;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < iters; ++i) {
      cudaEventRecord(a);
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A, n, B, n, &beta, C, n);
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, a, b);
      times.push_back(ms);
    }
    Stats s = stats(times);
    double flops = 2.0 * (double)n * (double)n * (double)n;
    std::printf("gemm n=%d mean_ms=%.4f sd_ms=%.4f gflops=%.2f\n",
                n, s.mean, s.sd, flops / (s.mean * 1e-3) / 1e9);
    return 0;
  }

  unsigned long long gib = (unsigned long long)std::atoi(argv[2]);
  unsigned long long n = gib << 28; // GiB * 2^28 f32
  size_t bytes = (size_t)n * sizeof(float);
  float* x;
  CK(cudaMalloc(&x, bytes));
  CK(cudaMemset(x, 0, bytes));

  int threads = 256;
  std::vector<float> times;
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);

  if (kernel == "fma") {
    unsigned long long blocks = (n + threads - 1) / threads;
    for (int i = 0; i < 3; ++i) fma_kernel<<<(unsigned)blocks, threads>>>(x, n, 2.0f);
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; ++i) {
      cudaEventRecord(a);
      fma_kernel<<<(unsigned)blocks, threads>>>(x, n, 2.0f);
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, a, b);
      times.push_back(ms);
    }
    Stats s = stats(times);
    double traffic = (double)n * 8.0; // read + write
    std::printf("fma gib=%llu mean_ms=%.4f sd_ms=%.4f bandwidth_gbs=%.2f\n",
                gib, s.mean, s.sd, traffic / (s.mean * 1e-3) / 1e9);
  } else if (kernel == "reduce") {
    unsigned long long ctas = (n + 65535ull) / 65536ull;
    float* out;
    CK(cudaMalloc(&out, (size_t)ctas * sizeof(float)));
    CK(cudaMemset(out, 0, (size_t)ctas * sizeof(float)));
    for (int i = 0; i < 3; ++i) reduce_kernel<<<(unsigned)ctas, threads>>>(x, out, n);
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; ++i) {
      cudaEventRecord(a);
      reduce_kernel<<<(unsigned)ctas, threads>>>(x, out, n);
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, a, b);
      times.push_back(ms);
    }
    Stats s = stats(times);
    double read = (double)n * 4.0;
    std::printf("reduce gib=%llu mean_ms=%.4f sd_ms=%.4f bandwidth_gbs=%.2f\n",
                gib, s.mean, s.sd, read / (s.mean * 1e-3) / 1e9);
  } else {
    std::fprintf(stderr, "unknown kernel '%s'\n", kernel.c_str());
    return 2;
  }
  return 0;
}
