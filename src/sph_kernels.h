// sph_kernels.h - launch functions for the SPH physics kernels.
#pragma once
#include "grid.h"

// How the neighbor kernels reach particle data.
struct Access {
    // true  = particle data is NOT in cell order; go through particle_index ("unsorted")
    // false = particle data is in cell order; read slots directly ("sorted")
    bool indirect;
    // Only matters when indirect:
    // true  = thread t handles the particle in sorted slot t, the same as sorted mode (default).
    //         The two modes then differ only in where data sits in memory.
    // false = thread t handles particle t, so threads in a warp also work on unrelated cells.
    bool threads_in_cell_order;
};

void launch_density(const SimBox& box, Particles& p, const Grid& g, Access access);
void launch_forces(const SimBox& box, Particles& p, const Grid& g, Access access);
void launch_integrate(const SimBox& box, Particles& p);

// Average number of neighbors within h, not counting the particle itself (not timed).
float measure_average_neighbors(const SimBox& box, const Particles& p, const Grid& g);
