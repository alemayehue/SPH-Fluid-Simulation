// device_info.cu - print the GPU properties the study depends on (above all, the L2 size).
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { printf("No CUDA device found\n"); return 1; }
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    printf("device_name: %s\n", p.name);
    printf("compute_capability: %d.%d\n", p.major, p.minor);
    printf("sm_count: %d\n", p.multiProcessorCount);
    printf("l2_cache_bytes: %d\n", p.l2CacheSize);
    printf("persisting_l2_max_bytes: %zu\n", p.persistingL2CacheMaxSize);
    printf("global_memory_bytes: %zu\n", p.totalGlobalMem);
    printf("memory_bus_width_bits: %d\n", p.memoryBusWidth);
    printf("memory_clock_khz: %d\n", p.memoryClockRate);
    printf("gpu_clock_khz: %d\n", p.clockRate);
    printf("cuda_driver_version: %d.%d\n", driver / 1000, driver % 1000 / 10);
    printf("cuda_runtime_version: %d.%d\n", runtime / 1000, runtime % 1000 / 10);
    return 0;
}
