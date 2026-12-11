// sph_kernels.cu - density, pressure, force and integration kernels.
//
// The neighbor kernels are templates on two compile-time flags (see Access in sph_kernels.h).
// Both modes come from the same source, so they do the same arithmetic on the same neighbors
// and differ only in how they find particle data in memory.
#include "sph_kernels.h"
#include "cuda_check.h"
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

// Memory location of the particle in a sorted slot.
template <bool INDIRECT>
__device__ inline unsigned int slot_to_particle(unsigned int slot,
                                                const unsigned int* __restrict__ particle_index) {
    if constexpr (INDIRECT) return particle_index[slot];  // unsorted: jump to a scattered location
    else return slot;                                     // sorted: the slot is the location
}

// Memory location of the particle that this thread is responsible for.
template <bool INDIRECT, bool CELL_ORDER>
__device__ inline unsigned int thread_to_particle(unsigned int thread,
                                                  const unsigned int* __restrict__ particle_index) {
    if constexpr (CELL_ORDER) return slot_to_particle<INDIRECT>(thread, particle_index);
    else return thread;
}

// Call visit(slot) for every particle slot in the 27 cells around position p.
template <typename Visit>
__device__ inline void for_each_candidate(SimBox box, float4 p,
                                          const unsigned int* __restrict__ cell_start,
                                          const unsigned int* __restrict__ cell_end, Visit visit) {
    int cx = cell_coord(p.x, box.cells_per_side);
    int cy = cell_coord(p.y, box.cells_per_side);
    int cz = cell_coord(p.z, box.cells_per_side);
    for (int dz = -1; dz <= 1; dz++)
    for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
        int x = cx + dx, y = cy + dy, z = cz + dz;
        // Skip cells outside the box.
        if (x < 0 || y < 0 || z < 0) continue;
        if (x >= box.cells_per_side || y >= box.cells_per_side || z >= box.cells_per_side) continue;

        unsigned int cell = flatten_cell(x, y, z, box.cells_per_side);
        unsigned int first = cell_start[cell];
        if (first == EMPTY_CELL) continue;
        unsigned int last = cell_end[cell];
        for (unsigned int slot = first; slot < last; slot++) visit(slot);
    }
}

// Density: add up the poly6 kernel over all particles within h (including itself).
// Pressure: simple equation of state from the density.
template <bool INDIRECT, bool CELL_ORDER>
__global__ void compute_density_pressure(SimBox box, const float4* __restrict__ pos,
                                         const unsigned int* __restrict__ particle_index,
                                         const unsigned int* __restrict__ cell_start,
                                         const unsigned int* __restrict__ cell_end,
                                         float* __restrict__ density, float* __restrict__ pressure) {
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= (unsigned int)box.n) return;
    unsigned int me = thread_to_particle<INDIRECT, CELL_ORDER>(thread, particle_index);
    float4 my_pos = pos[me];

    float sum = 0.0f;
    for_each_candidate(box, my_pos, cell_start, cell_end, [&](unsigned int slot) {
        // This read of pos is the one whose cache behavior the study measures.
        float4 other = pos[slot_to_particle<INDIRECT>(slot, particle_index)];
        float dx = my_pos.x - other.x, dy = my_pos.y - other.y, dz = my_pos.z - other.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < H2) {
            float q = H2 - r2;
            sum += q * q * q;
        }
    });

    float rho = PARTICLE_MASS * POLY6_COEF * sum;
    density[me] = rho;
    pressure[me] = GAS_CONSTANT * (rho - REST_DENSITY);
}

// Force on each particle: pressure pushes particles apart, viscosity evens out velocities.
template <bool INDIRECT, bool CELL_ORDER>
__global__ void compute_forces(SimBox box, const float4* __restrict__ pos,
                               const float4* __restrict__ vel,
                               const float* __restrict__ density,
                               const float* __restrict__ pressure,
                               const unsigned int* __restrict__ particle_index,
                               const unsigned int* __restrict__ cell_start,
                               const unsigned int* __restrict__ cell_end,
                               float4* __restrict__ force) {
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= (unsigned int)box.n) return;
    unsigned int me = thread_to_particle<INDIRECT, CELL_ORDER>(thread, particle_index);
    float4 my_pos = pos[me];
    float4 my_vel = vel[me];
    float my_pressure = pressure[me];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for_each_candidate(box, my_pos, cell_start, cell_end, [&](unsigned int slot) {
        unsigned int j = slot_to_particle<INDIRECT>(slot, particle_index);
        if (j == me) return;  // a particle does not push itself
        float4 other = pos[j];
        float dx = my_pos.x - other.x, dy = my_pos.y - other.y, dz = my_pos.z - other.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= H2 || r2 < 1e-12f) return;  // too far, or same spot (would divide by zero)

        float r = sqrtf(r2);
        float gap = H - r;
        float volume = PARTICLE_MASS / density[j];

        // Pressure: -volume * average pressure * gradient of the spiky kernel.
        float push = -volume * 0.5f * (my_pressure + pressure[j]) * SPIKY_GRAD_COEF * gap * gap / r;
        fx += push * dx;
        fy += push * dy;
        fz += push * dz;

        // Viscosity: pull toward the neighbor's velocity.
        float4 other_vel = vel[j];
        float drag = VISCOSITY * volume * VISC_LAPLACIAN_COEF * gap;
        fx += drag * (other_vel.x - my_vel.x);
        fy += drag * (other_vel.y - my_vel.y);
        fz += drag * (other_vel.z - my_vel.z);
    });
    force[me] = make_float4(fx, fy, fz, 0.0f);
}

// If a coordinate left the box, put it back on the wall and reverse its velocity.
__device__ inline void bounce(float& x, float& v, float side) {
    if (x < 0.0f) { x = 0.0f; v *= -WALL_BOUNCE; }
    if (x > side) { x = side; v *= -WALL_BOUNCE; }
}

// Semi-implicit Euler: update velocity from force, then position from the new velocity.
__global__ void integrate(SimBox box, float4* __restrict__ pos, float4* __restrict__ vel,
                          const float4* __restrict__ force, const float* __restrict__ density) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= box.n) return;
    float4 p = pos[i], v = vel[i], f = force[i];
    float scale = TIME_STEP / density[i];  // acceleration = force / density
    v.x += f.x * scale;  v.y += f.y * scale;  v.z += f.z * scale;
    p.x += v.x * TIME_STEP;  p.y += v.y * TIME_STEP;  p.z += v.z * TIME_STEP;
    bounce(p.x, v.x, box.side);
    bounce(p.y, v.y, box.side);
    bounce(p.z, v.z, box.side);
    pos[i] = p;
    vel[i] = v;
}

// Count each particle's neighbors within h (used only to check the experiment setup).
// Writes one count per sorted slot; needs the grid but works for any particle order.
__global__ void count_neighbors(SimBox box, const float4* __restrict__ pos,
                                const unsigned int* __restrict__ particle_index,
                                const unsigned int* __restrict__ cell_start,
                                const unsigned int* __restrict__ cell_end,
                                unsigned int* __restrict__ counts) {
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= (unsigned int)box.n) return;
    unsigned int me = particle_index[thread];
    float4 my_pos = pos[me];
    unsigned int count = 0;
    for_each_candidate(box, my_pos, cell_start, cell_end, [&](unsigned int slot) {
        unsigned int j = particle_index[slot];
        if (j == me) return;
        float4 other = pos[j];
        float dx = my_pos.x - other.x, dy = my_pos.y - other.y, dz = my_pos.z - other.z;
        if (dx * dx + dy * dy + dz * dz < H2) count++;
    });
    counts[thread] = count;
}

// ---- Launch functions: pick the template version that matches `access` ----

template <bool INDIRECT, bool CELL_ORDER>
static void launch_density_version(const SimBox& box, Particles& p, const Grid& g) {
    compute_density_pressure<INDIRECT, CELL_ORDER><<<blocks_for(box.n), BLOCK_SIZE>>>(
        box, p.pos, g.particle_index, g.cell_start, g.cell_end, p.density, p.pressure);
    CHECK_LAUNCH();
}

void launch_density(const SimBox& box, Particles& p, const Grid& g, Access access) {
    if (!access.indirect) launch_density_version<false, true>(box, p, g);
    else if (access.threads_in_cell_order) launch_density_version<true, true>(box, p, g);
    else launch_density_version<true, false>(box, p, g);
}

template <bool INDIRECT, bool CELL_ORDER>
static void launch_forces_version(const SimBox& box, Particles& p, const Grid& g) {
    compute_forces<INDIRECT, CELL_ORDER><<<blocks_for(box.n), BLOCK_SIZE>>>(
        box, p.pos, p.vel, p.density, p.pressure, g.particle_index, g.cell_start, g.cell_end, p.force);
    CHECK_LAUNCH();
}

void launch_forces(const SimBox& box, Particles& p, const Grid& g, Access access) {
    if (!access.indirect) launch_forces_version<false, true>(box, p, g);
    else if (access.threads_in_cell_order) launch_forces_version<true, true>(box, p, g);
    else launch_forces_version<true, false>(box, p, g);
}

void launch_integrate(const SimBox& box, Particles& p) {
    integrate<<<blocks_for(box.n), BLOCK_SIZE>>>(box, p.pos, p.vel, p.force, p.density);
    CHECK_LAUNCH();
}

float measure_average_neighbors(const SimBox& box, const Particles& p, const Grid& g) {
    unsigned int* counts;
    CUDA_CHECK(cudaMalloc(&counts, box.n * sizeof(unsigned int)));
    count_neighbors<<<blocks_for(box.n), BLOCK_SIZE>>>(box, p.pos, g.particle_index,
                                                       g.cell_start, g.cell_end, counts);
    CHECK_LAUNCH();
    thrust::device_ptr<unsigned int> c(counts);
    unsigned long long total = thrust::reduce(c, c + box.n, 0ULL);
    CUDA_CHECK(cudaFree(counts));
    return (float)((double)total / box.n);
}
