// grid.h - uniform grid used to find neighbors, plus the reorder step being studied.
#pragma once
#include "particles.h"

struct Grid {
    unsigned int* cell_id;         // cell of each particle; sorted ascending after build_grid
    unsigned int* particle_index;  // particle_index[slot] = which particle is in this sorted slot
    unsigned int* cell_start;      // first slot of each cell, or EMPTY_CELL
    unsigned int* cell_end;        // one past the last slot of each cell
};

Grid create_grid(const SimBox& box);
void free_grid(Grid& g);

// Cell index + sort + cell ranges. Does NOT move particle data. Same in both modes.
void build_grid(const SimBox& box, const Particles& p, Grid& g);

// Physically move particle data into cell order ("sorted" mode only).
void reorder_particles(const SimBox& box, Particles& p, const Grid& g);

// Which cell a coordinate falls in, along one axis (clamped to the grid).
__host__ __device__ inline int cell_coord(float x, int cells_per_side) {
    int c = (int)(x / CELL_SIZE);
    if (c < 0) c = 0;
    if (c >= cells_per_side) c = cells_per_side - 1;
    return c;
}

// Flatten 3D cell coordinates into one number (row-major, x changes fastest).
__host__ __device__ inline unsigned int flatten_cell(int cx, int cy, int cz, int cells_per_side) {
    return (unsigned int)((cz * cells_per_side + cy) * cells_per_side + cx);
}
