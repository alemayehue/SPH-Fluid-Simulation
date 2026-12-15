# Memory Order and GPU Cache Behavior in a Particle Simulation

**Elias Alemayehu** · CSEN 180 Information Storage Technology, Santa Clara University · December 11, 2026

## Abstract

Particle simulations on GPUs often spend more time waiting for memory than computing. This project measures how the order of particle data in memory affects cache behavior and speed in a smoothed particle hydrodynamics (SPH) fluid simulation. I compared randomly ordered ("unsorted") data with data physically reordered by location ("sorted"), from 16,384 to 4,194,304 particles on an NVIDIA RTX 5060 with a 24 MiB L2 cache. Sorting made the two main kernels 1.5 to 2.0 times faster at every size. With 4 million particles it raised the force kernel's L1 hit rate from 33% to 81% and cut DRAM reads by a factor of 9. Reordering took 0.7 ms per step and saved 16 ms. Most of the benefit came from the L1 cache, so it appeared even when all the data fit in L2, which I did not expect.

## 1. Problem statement

A GPU can do arithmetic far faster than it can fetch data from its main memory (DRAM). It relies on caches to hide the difference, and caches only help when a program reuses data or reads data stored close together. Programs that read scattered addresses lose that help and are called *memory-bound*.

Particle simulations are a common example. To update one particle, the program must read every particle near it in space. But particles that are near each other in *space* are not necessarily near each other in *memory*. If they are scattered, almost every read can land in a different part of memory.

The research question is: **how does the order of particle data in memory affect GPU cache hit rates and kernel speed in an SPH simulation, and how does this change as the data outgrows the L2 cache?** The answer matters to anyone writing GPU code with irregular reads, such as fluid, molecular, or graph programs, because reordering data needs no new hardware and does not change the results.

## 2. Background

**GPU memory hierarchy.** From fastest to slowest, a GPU thread can read from its registers, the L1 cache of its processor, the L2 cache shared by the whole GPU, and DRAM. The RTX 5060 used here has 30 processors (called SMs) and 24 MiB (25,165,824 bytes) of L2.

**SPH.** SPH models a fluid as many particles. In each time step, the *density kernel* adds up the contribution of every particle within a radius *h*. Then the *force kernel* uses those densities to compute pressure and viscosity forces [1]. (A *kernel* here means a program run by many GPU threads, one per particle.)

**Neighbor search.** Testing every pair of particles would be far too slow. Instead, the box is divided into grid cells of side *h*, so all neighbors of a particle are in its own cell or the 26 around it. Each step, the program sorts a list of particle numbers by cell. It can then look up which particles are in any cell. This is the approach in NVIDIA's CUDA particle sample [2].

## 3. Proposal and hypotheses

I propose physically moving the particle data into cell order each step, so that particles close in space are also close in memory.

- **H1 (locality):** Sorting raises L1 and L2 hit rates, reduces bytes read from DRAM, and makes the density and force kernels faster.
- **H2 (working set):** The benefit grows once the data no longer fits in L2, because unsorted reads must then go to DRAM.
- **H3 (cost):** Moving the data has a cost. It pays off only if the kernels save more time than that, or if data is moved every *K* steps instead of every step.

## 4. Method

### 4.1 Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 (compute capability 12.0, 30 SMs) |
| L2 cache | 25,165,824 bytes (24 MiB) |
| GPU memory | 8 GB, 128-bit bus |
| CPU | AMD Ryzen 5 5600X |
| Software | Windows 11 Home, driver 610.88, CUDA 12.9, Nsight Compute 2025.2.1 |

### 4.2 The two modes

| Mode | Particle data in memory | How a neighbor is read |
|---|---|---|
| **Unsorted** | Random order | `pos[particle_index[slot]]`: look up where it is, then jump there |
| **Sorted** | Cell order, moved every step | `pos[slot]`: read the next entry |

Three choices keep the comparison fair:

- **Same code.** Both modes are compiled from one source, do the same arithmetic, and visit the same neighbors in the same order.
- **Same grid.** Both modes rebuild the grid every step. The only extra cost in sorted mode is moving the particle data.
- **Same thread assignment.** Thread *t* handles the particle in sorted slot *t* in both modes, so threads that run together work on the same part of the box. Section 5.5 shows what happens without this.

### 4.3 Parameters and procedure

There are 10 particles per unit volume at every *N*, so the work per particle stays nearly constant and mainly the memory footprint changes. The measured average neighbor count ranged only from 38.0 to 41.3. It is slightly lower at small *N* because more particles are near a wall. The force kernel reads 40 bytes of data per particle, so the data equals the L2 size at about 629,000 particles. This point is marked on the plots.

- **Timing sweep:** nine values of *N*, both modes, three separate runs each. Each run had 50 warmup steps, so clock speeds could rise, and then 20 timed steps. Phases were timed with CUDA events. I report medians.
- **Reorder frequency:** 100 timed steps, moving the data every 1, 5, 10, or 25 steps.
- **Cache counters:** Nsight Compute measured one launch of each kernel at 65,536, 524,288, and 4,194,304 particles. By default it empties the caches before each measurement.

### 4.4 Correctness checks

All checks passed. The GPU densities matched a simple all-pairs CPU calculation to within 4.2 × 10<sup>-7</sup> relative difference, and the two modes gave identical densities and forces. No invalid values appeared in 100 steps.

## 5. Results

### 5.1 Sorting is faster at every size

![Figure 1](../figures/fig1_time_per_particle.png)

**Figure 1.** Time per particle for the density and force kernels together. Sorted time stays near 4 ns per particle from 131,072 particles up. Unsorted time is always higher, and it rises from 6.1 ns at 1 million particles to 7.7 ns at 4 million. At the smallest sizes both are slower per particle, probably because there is too little work to keep the GPU busy.

![Figure 2](../figures/fig2_speedup.png)

**Figure 2.** Speedup from sorting. It is 1.7 to 1.8 up to 65,536 particles, falls to 1.49 at 1 million, then rises to 1.99 at 4 million.

### 5.2 Why: the L1 cache and DRAM traffic

![Figure 3a](../figures/fig3b_l1_hit_rate.png)

**Figure 3a.** L1 hit rate. This is the clearest difference. In the force kernel, sorting raises it from 33–37% to 81–85% at all three sizes. As a result, sorted mode asks L2 for 5.3 to 6.5 times less data in the force kernel (5.2 to 5.4 times in the density kernel).

![Figure 3b](../figures/fig3_l2_hit_rate.png)

**Figure 3b.** L2 hit rate. At the two smaller sizes the *sorted* rate is lower, which looks like evidence against H1 but mostly reflects how it was measured. Because the profiler empties the caches first, each piece of data must miss once. Sorted mode makes far fewer L2 requests, so those unavoidable misses are a larger share of them. When I repeated the measurement without emptying the caches, both modes hit L2 at least 99% of the time at 65,536 particles. At 4 million particles, where the data is far larger than L2, sorted mode has the higher rate (86% against 78% in the force kernel).

![Figure 4](../figures/fig4_dram_per_particle.png)

**Figure 4.** Bytes read from DRAM per particle. At 4 million particles, the two kernels together read 625 bytes per particle unsorted but 68 sorted, about 9 times less. The sorted amount barely changes with *N*. It stays close to the 16 and 40 bytes per particle that the kernels must read at least once.

**H1 is supported, with one exception.** Speed, L1 hit rate, and DRAM traffic all improved at every size measured. The L2 hit rate improved only at the largest size.

**H2 is partly supported.** Unsorted DRAM traffic and the speedup do rise once the data is much larger than L2. But the rise is not at the L2 size: the speedup is still at its lowest at 1 million particles (40 MB of data). The benefit was also already large when everything fit in L2, because it comes from L1.

### 5.3 Is sorting worth its cost?

![Figure 5](../figures/fig5_step_breakdown.png)

**Figure 5.** One time step at 4 million particles. Moving the data takes 0.71 ms and saves 16.1 ms in the two kernels, so the whole step falls from 35.2 ms to 19.8 ms. Even at 16,384 particles, the move costs 0.01 ms and saves 0.10 ms.

### 5.4 Moving the data less often

![Figure 6](../figures/fig6_sort_every.png)

**Figure 6.** Total time for 100 steps when data is moved every *K* steps. At 4 million particles, moving it every step was fastest (1.96 s), but every 25 steps was only 5% slower (2.05 s). Never moving it took 3.53 s. At 1 million particles the same trend appears, but the runs at *K* = 1 and *K* = 5 overlap.

The small 5% cost has a second use. On steps where data is not moved, the sorted mode uses the same extra index lookup as unsorted mode. Since that costs so little, the large gap between the modes must come mainly from scattered data, not from the lookup itself.

**H3 is supported.** Moving the data pays for itself every step, so spreading the cost over *K* steps is unnecessary here.

### 5.5 Extra experiment: random thread order

![Figure 7](../figures/fig7_thread_order.png)

**Figure 7.** In the main experiment, threads that run together handle nearby particles even in unsorted mode. Here, thread *t* handles particle *t* instead, so those threads also work in unrelated parts of the box. This is how a simple program might be written. At 4 million particles the kernels take 808 ms, 50 times longer than sorted mode, and the L2 hit rate falls to 24–35%.

This curve jumps right where the data outgrows L2, as H2 predicted, while the main unsorted curve does not. A likely reason is the *working set*, the data needed at any one time. Random threads need data from the whole box at once. Threads in cell order sweep through the box and need only a slice, which fits in L2 for longer. I did not test this explanation directly.

## 6. Discussion: connections to the course

**Locality.** The Fast File System places related data in the same cylinder group so the disk does not have to seek [3]. Sorting particles is the same idea: put things that are used together next to each other.

**Working set and cache size.** LRU caching collapses when a program loops over slightly more data than the cache holds. Figure 7 shows the same kind of cliff. The main experiment adds that what must fit is the working set, not the whole data set.

**The memory hierarchy.** DRAM is the hinge between fast on-chip storage and everything slower. Sorting does not make DRAM faster. It keeps reads from getting that far.

**The interface hides it.** The two modes differ by one array lookup in the source code and give identical results. Nothing in the program shows that one will read 9 times more from DRAM. Finding out took hardware counters.

**Reorganizing has a cost.** The log-structured file system's cleaner spends bandwidth reorganizing data so that later writes are fast [4]. Reordering particles is a similar investment, and here it returned about 23 times its cost at 4 million particles.

## 7. Limitations

- **One GPU.** Cache sizes and policies differ on other hardware.
- **Clock speeds were not locked**, so timings vary between runs. The bands in the figures show this.
- **Profiler effects.** Nsight Compute runs each kernel several times to collect all counters. In the warm-cache repeat a few hit rates came out slightly above 100%, and one at 524,288 particles was unexpectedly low (74%), which shows those counts are not exact. I used that repeat only as a check.
- **Simple fluid.** Particles start spread evenly and move only 0.3% of a cell width on average in 100 steps (measured at 65,536 particles), so the reorder-frequency test cannot show sorted data becoming disordered. In a fast-moving fluid, moving data less often would probably cost more.
- **Shared sort cost.** Both modes sort the list of particle numbers to build the grid. A method that does not need that sort would make sorted mode look relatively more expensive.
- **Unexplained.** I do not know why the speedup falls between 65,536 and 1 million particles.

## 8. Conclusion and future work

Storing particles in spatial order made the main kernels 1.5 to 2.0 times faster without changing the results, and the cost was small enough to pay every step. The most useful lesson was where the benefit came from. I expected it to appear when data outgrew L2, but most of it came from L1 at every size. The extra experiment showed that the order in which *threads* visit data can matter even more than the order of the data.

Future work could try Morton (Z-order) sorting, array-of-structures layouts, a fluid with more motion, and other GPUs.

## AI usage disclosure

To disclose AI usage, I did use AI tools in this project. An AI coding agent wrote the CUDA simulation code and plotting scripts, working from a project plan and design that I chose. The research question, hypotheses, the sorted vs. unsorted comparison, parameters, and measurements were mine, verified by Claude as it helped me plan the project, review my results, and draft and edit this report, the presentation slides, and the speaker notes. I ran every experiment on my own hardware, every number in this report comes from those runs, and I reviewed the results and their interpretation myself.

## References

1. M. Müller, D. Charypar, and M. Gross. "Particle-Based Fluid Simulation for Interactive Applications." *ACM SIGGRAPH/Eurographics Symposium on Computer Animation*, 2003, pp. 154–159.
2. S. Green. "Particle Simulation using CUDA." NVIDIA whitepaper, 2010. developer.download.nvidia.com/assets/cuda/files/particles.pdf
3. M. K. McKusick, W. N. Joy, S. J. Leffler, and R. S. Fabry. "A Fast File System for UNIX." *ACM Transactions on Computer Systems* 2(3), 1984, pp. 181–197.
4. M. Rosenblum and J. K. Ousterhout. "The Design and Implementation of a Log-Structured File System." *ACM Transactions on Computer Systems* 10(1), 1992, pp. 26–52.
