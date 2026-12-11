// particles.cu - allocate and initialize the particle arrays.
#include "particles.h"
#include "cuda_check.h"
#include <random>
#include <vector>

Particles create_particles(const SimBox& box, unsigned int seed) {
    Particles p;
    size_t n = box.n;
    CUDA_CHECK(cudaMalloc(&p.pos, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.vel, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.density, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p.pressure, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p.force, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.pos_tmp, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.vel_tmp, n * sizeof(float4)));

    // A fixed seed makes every run start from exactly the same particles.
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> random_coord(0.0f, box.side);
    std::vector<float4> start(n);
    for (size_t i = 0; i < n; i++) {
        float x = random_coord(rng), y = random_coord(rng), z = random_coord(rng);
        start[i] = make_float4(x, y, z, 0.0f);
    }
    CUDA_CHECK(cudaMemcpy(p.pos, start.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(p.vel, 0, n * sizeof(float4)));
    return p;
}

void free_particles(Particles& p) {
    CUDA_CHECK(cudaFree(p.pos));
    CUDA_CHECK(cudaFree(p.vel));
    CUDA_CHECK(cudaFree(p.density));
    CUDA_CHECK(cudaFree(p.pressure));
    CUDA_CHECK(cudaFree(p.force));
    CUDA_CHECK(cudaFree(p.pos_tmp));
    CUDA_CHECK(cudaFree(p.vel_tmp));
}
