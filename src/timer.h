// timer.h - time the phases of one simulation step with CUDA events.
// An event is a timestamp taken by the GPU itself when it reaches that point in its work queue.
#pragma once
#include "cuda_check.h"

enum Phase { GRID_BUILD, REORDER, DENSITY, FORCE, INTEGRATE, NUM_PHASES };
inline const char* PHASE_NAMES[NUM_PHASES] = {"grid_build", "reorder", "density", "force", "integrate"};

struct StepTimes {
    float phase_ms[NUM_PHASES];
    float total_ms;
};

class StepTimer {
    cudaEvent_t marks[NUM_PHASES + 1];  // marks[k] = start of phase k; the last one = end of step
public:
    StepTimer() { for (auto& e : marks) CUDA_CHECK(cudaEventCreate(&e)); }
    ~StepTimer() { for (auto& e : marks) cudaEventDestroy(e); }

    void begin_step() { CUDA_CHECK(cudaEventRecord(marks[0])); }
    void end_phase(Phase phase) { CUDA_CHECK(cudaEventRecord(marks[phase + 1])); }

    // Wait for the GPU to finish, then read the timestamps.
    StepTimes finish_step() {
        CUDA_CHECK(cudaEventSynchronize(marks[NUM_PHASES]));
        StepTimes t;
        for (int k = 0; k < NUM_PHASES; k++)
            CUDA_CHECK(cudaEventElapsedTime(&t.phase_ms[k], marks[k], marks[k + 1]));
        CUDA_CHECK(cudaEventElapsedTime(&t.total_ms, marks[0], marks[NUM_PHASES]));
        return t;
    }
};
