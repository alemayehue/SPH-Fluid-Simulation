// sph_params.h - physical and grid constants shared by all files.
#pragma once
#include <cmath>

// ---- Geometry ----
constexpr float SMOOTHING_RADIUS = 1.0f;             // h: particles closer than h interact
constexpr float CELL_SIZE = SMOOTHING_RADIUS;        // so neighbors are always in the 27 nearest cells
constexpr float PARTICLES_PER_UNIT_VOLUME = 10.0f;   // same for every N, so work per particle is constant

// ---- Fluid ----
constexpr float PARTICLE_MASS = 1.0f;
constexpr float REST_DENSITY = 10.0f;                // = number density * mass
constexpr float GAS_CONSTANT = 2.0f;                 // k in pressure = k * (density - rest_density)
constexpr float VISCOSITY = 0.1f;
constexpr float TIME_STEP = 0.001f;
constexpr float WALL_BOUNCE = 0.5f;                  // fraction of speed kept after hitting a wall

// ---- SPH kernel normalization (Muller et al. 2003), precomputed ----
constexpr float PI = 3.14159265358979f;
constexpr float H = SMOOTHING_RADIUS;
constexpr float H2 = H * H;
constexpr float H6 = H2 * H2 * H2;
constexpr float H9 = H6 * H2 * H;
constexpr float POLY6_COEF = 315.0f / (64.0f * PI * H9);       // density kernel
constexpr float SPIKY_GRAD_COEF = -45.0f / (PI * H6);          // pressure force kernel (gradient)
constexpr float VISC_LAPLACIAN_COEF = 45.0f / (PI * H6);       // viscosity kernel (Laplacian)

// ---- GPU ----
constexpr int BLOCK_SIZE = 256;                      // threads per block
constexpr unsigned int EMPTY_CELL = 0xFFFFFFFFu;     // cell_start value meaning "no particles here"

// ---- Bytes per particle read by the neighbor kernels ----
constexpr int BYTES_DENSITY_PASS = 16;               // pos
constexpr int BYTES_FORCE_PASS = 16 + 16 + 4 + 4;    // pos + vel + density + pressure

// Simulation box. Passed by value to kernels.
struct SimBox {
    int n;                // number of particles
    float side;           // box side length L
    int cells_per_side;   // grid cells along each axis
    int total_cells;      // cells_per_side cubed
};

inline SimBox make_sim_box(int n) {
    SimBox box;
    box.n = n;
    box.side = std::cbrt(n / PARTICLES_PER_UNIT_VOLUME);
    box.cells_per_side = (int)std::ceil(box.side / CELL_SIZE);
    box.total_cells = box.cells_per_side * box.cells_per_side * box.cells_per_side;
    return box;
}

// Number of blocks needed to give every particle one thread.
inline int blocks_for(int n) { return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; }
