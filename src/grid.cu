// grid.cu - build the neighbor-search grid and reorder particles by cell.
#include "grid.h"
#include "cuda_check.h"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <utility>

Grid create_grid(const SimBox& box) {
    Grid g;
    CUDA_CHECK(cudaMalloc(&g.cell_id, box.n * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&g.particle_index, box.n * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&g.cell_start, box.total_cells * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&g.cell_end, box.total_cells * sizeof(unsigned int)));
    return g;
}

void free_grid(Grid& g) {
    CUDA_CHECK(cudaFree(g.cell_id));
    CUDA_CHECK(cudaFree(g.particle_index));
    CUDA_CHECK(cudaFree(g.cell_start));
    CUDA_CHECK(cudaFree(g.cell_end));
}

// For each particle, work out which grid cell it is in.
__global__ void compute_cell_index(SimBox box, const float4* __restrict__ pos,
                                   unsigned int* __restrict__ cell_id,
                                   unsigned int* __restrict__ particle_index) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= box.n) return;
    float4 p = pos[i];
    int cx = cell_coord(p.x, box.cells_per_side);
    int cy = cell_coord(p.y, box.cells_per_side);
    int cz = cell_coord(p.z, box.cells_per_side);
    cell_id[i] = flatten_cell(cx, cy, cz, box.cells_per_side);
    particle_index[i] = i;
}

// After sorting, particles of one cell are consecutive. A cell starts wherever the id differs
// from the previous slot, and ends wherever it differs from the next slot.
__global__ void find_cell_ranges(SimBox box, const unsigned int* __restrict__ cell_id,
                                 unsigned int* __restrict__ cell_start,
                                 unsigned int* __restrict__ cell_end) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= box.n) return;
    unsigned int cell = cell_id[slot];
    if (slot == 0 || cell_id[slot - 1] != cell) cell_start[cell] = slot;
    if (slot == box.n - 1 || cell_id[slot + 1] != cell) cell_end[cell] = slot + 1;
}

// Copy each particle's data to its sorted slot, so cell-mates become neighbors in memory.
__global__ void reorder(SimBox box, const unsigned int* __restrict__ particle_index,
                        const float4* __restrict__ pos, const float4* __restrict__ vel,
                        float4* __restrict__ sorted_pos, float4* __restrict__ sorted_vel) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= box.n) return;
    unsigned int source = particle_index[slot];
    sorted_pos[slot] = pos[source];
    sorted_vel[slot] = vel[source];
}

void build_grid(const SimBox& box, const Particles& p, Grid& g) {
    int blocks = blocks_for(box.n);
    compute_cell_index<<<blocks, BLOCK_SIZE>>>(box, p.pos, g.cell_id, g.particle_index);
    CHECK_LAUNCH();

    // Sort particle numbers by cell id. Only these two small arrays move, not the particles.
    thrust::device_ptr<unsigned int> keys(g.cell_id);
    thrust::device_ptr<unsigned int> values(g.particle_index);
    thrust::sort_by_key(keys, keys + box.n, values);

    // Setting every byte to 0xFF makes every entry EMPTY_CELL (0xFFFFFFFF).
    CUDA_CHECK(cudaMemset(g.cell_start, 0xFF, box.total_cells * sizeof(unsigned int)));
    find_cell_ranges<<<blocks, BLOCK_SIZE>>>(box, g.cell_id, g.cell_start, g.cell_end);
    CHECK_LAUNCH();
}

void reorder_particles(const SimBox& box, Particles& p, const Grid& g) {
    // Only pos and vel are moved: density, pressure and force are recomputed every step,
    // before anything reads them, so copying their old values would be wasted work.
    reorder<<<blocks_for(box.n), BLOCK_SIZE>>>(box, g.particle_index, p.pos, p.vel,
                                              p.pos_tmp, p.vel_tmp);
    CHECK_LAUNCH();
    std::swap(p.pos, p.pos_tmp);
    std::swap(p.vel, p.vel_tmp);
}
