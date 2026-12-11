// cuda_check.h - stop with a clear message as soon as any CUDA call fails.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// Kernel launches do not return an error code, so ask for the last error instead.
#define CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())
