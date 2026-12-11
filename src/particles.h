// particles.h - particle storage on the GPU (structure of arrays).
#pragma once
#include <cuda_runtime.h>
#include "sph_params.h"

struct Particles {
    float4* pos;       // xyz = position, w unused (float4 gives fast 16-byte aligned loads)
    float4* vel;       // xyz = velocity
    float* density;
    float* pressure;
    float4* force;     // xyz = force per unit volume
    float4* pos_tmp;   // scratch space: the reorder step gathers into these, then swaps pointers
    float4* vel_tmp;
};

// Allocate all arrays and fill in random positions and zero velocities.
// Consecutive array entries are at unrelated places in the box: the "unsorted" baseline.
Particles create_particles(const SimBox& box, unsigned int seed);
void free_particles(Particles& p);
