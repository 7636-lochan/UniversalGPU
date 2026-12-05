#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__   __attribute__((host))
#define __shared__ __attribute__((shared))

struct uint3 { unsigned int x, y, z; };
struct dim3  { unsigned int x, y, z; };

extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const dim3  blockDim;
extern __device__ const dim3  gridDim;

extern __device__ void __syncthreads();
extern __device__ void __syncwarp(unsigned mask = 0xffffffff);
extern __device__ float atomicAdd(float* addr, float val);
extern __device__ int   atomicAdd(int* addr, int val);
extern __device__ float __shfl_sync(unsigned mask, float val, int srcLane, int width = 32);
extern __device__ float __shfl_down_sync(unsigned mask, float val, unsigned delta, int width = 32);
extern __device__ float __shfl_up_sync(unsigned mask, float val, unsigned delta, int width = 32);
extern __device__ float __shfl_xor_sync(unsigned mask, float val, int laneMask, int width = 32);
