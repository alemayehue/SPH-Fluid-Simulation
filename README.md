# GPU Cache Locality Study

How does the order of particle data in memory affect GPU cache hit rates and kernel speed in an
SPH fluid simulation? Final project for CSEN 180 Information Storage Technology (SCU).

## Problem

GPU programs like particle simulations are often memory-bound. In SPH, each particle reads many
neighbors. If neighbors are scattered in memory, reads miss the L1/L2 caches and go to DRAM,
wasting bandwidth.

## Research question

How does the order of particle data in memory affect GPU cache hit rates and kernel performance in
an SPH simulation, and how does this change as the data outgrows the L2 cache?

## Hypotheses

- **H1:** Physically reordering particle data by grid cell ("sorted") raises L1/L2 hit rates, reduces
  DRAM bytes read, and makes the density and force kernels faster than random order ("unsorted").
- **H2:** The benefit grows once the particle data no longer fits in L2.
- **H3 (cost):** Reordering has a cost. It pays off only if the kernel savings exceed it, or if it is
  done every K steps instead of every step.

## The modes being compared

Both modes build the same neighbor grid every step and run the same kernel source code.

| Mode | Particle data in memory | How a neighbor is read |
|---|---|---|
| `--mode unsorted` | random order | `pos[particle_index[slot]]`, scattered |
| `--mode sorted` | reordered by grid cell | `pos[slot]`, contiguous |

In both, thread *t* handles the particle in sorted slot *t*, so the only difference is where data
sits in memory (plus unsorted's lookup through `particle_index`). The extra option
`--thread-order particle` makes unsorted thread *t* handle particle *t* instead. Threads that run
together then work in unrelated parts of the box. That is a second, separate loss of locality, so it
is reported on its own (Figure 7) and not mixed into the main comparison.

## Build and run

Needs an NVIDIA GPU, CUDA 12.8 or newer, Visual Studio 2022 C++ tools, and Python 3 with
`numpy pandas matplotlib`.

```
.\build.bat
.\sph_bench.exe --verify               correctness checks (must say VERIFY: PASS)
python scripts/run_experiments.py      timing sweep  -> results/timings.csv
python scripts/run_ncu.py              cache counters -> results/ncu_summary.csv
python scripts/run_ncu.py --warm       same, caches not cleared first (a cross-check)
python scripts/make_plots.py           figures/*.png and results/summary_*.csv
python scripts/build_docs.py           report and slide PDFs (needs: pip install markdown)
```

`run_ncu.py` needs access to GPU performance counters: NVIDIA Control Panel > Desktop > Enable
Developer Settings, then Developer > Manage GPU Performance Counters > Allow access to all users.

## Hardware and results

Measured hardware and software versions: `results/system_info.txt`. Raw data, logs and summary
tables: `results/`. Plots: `figures/`.
