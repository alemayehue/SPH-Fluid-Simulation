# Speaker notes (about 8 to 9 minutes)

**1. Title (20 s).** Hi, I'm Elias. My project asks whether the order of data in memory changes how fast a GPU program runs, even when the math is exactly the same.

**2. Problem (60 s).** GPUs compute faster than they can fetch from DRAM, so they depend on caches. In a fluid simulation each particle reads about 40 neighbors every step. Particles that are close in space can be far apart in memory, so those reads can miss the caches. My question is whether fixing that helps, and by how much.

**3. Hypotheses (60 s).** Read H1 to H3. Then: I tested nine sizes. The particle data passes the 24 MiB L2 size at about 630 thousand particles, so some sizes fit in L2 and some don't. Before timing anything I checked that both modes give identical physics.

**4. The two modes (60 s).** Both modes find the same neighbors and do the same arithmetic. Unsorted looks up where each neighbor is and jumps there. Sorted moves the particles into location order first, so neighbors sit side by side, and one memory load brings in several.

**5. Main result (90 s).** Left: time per particle, lower is better. Sorted stays near 4 nanoseconds. Unsorted is always slower and climbs at the end. Right: the speedup, between 1.5 and 2. I expected it to rise at the dashed line, where data outgrows L2. It doesn't rise until 2 to 4 million.

**6. Why (90 s).** The hardware counters explain it. In the force kernel, the L1 hit rate goes from about 33 to 81 percent. That holds even at the smallest size, so sorting helps even when everything fits in L2. On the right, unsorted DRAM traffic explodes at 4 million particles: 625 bytes per particle for both kernels, against 68 sorted.

**7. Cost (60 s).** Moving the data isn't free. The thin pink band is that cost: 0.7 milliseconds, and it saves 16. I also tried moving it only every 5, 10, or 25 steps. That didn't help, though particles barely move in this test, so it can't show the order getting worse.

**8. Thread order (60 s).** This one surprised me. In the main test, threads that run together work on nearby particles. If I randomize that too, it's 50 times slower than sorted at 4 million particles. And this curve does jump at the L2 size. My best explanation is the working set: random threads need the whole box at once.

**9. Course connections and limits (60 s).** Sorting is the same idea as cylinder groups in FFS. The cliff is like LRU when the data is just larger than the cache. The cost is like the LFS cleaner. And the interface hides all of it: one line of code differs. The main limits are one GPU and a simple fluid.

**10. Conclusion (30 s).** Same results, 1.5 to 2 times faster, just from where the data sits. And most of the gain came from L1, which isn't where I expected it.

---

## Likely questions

- **Why is the L2 hit rate lower when sorted at small sizes?** The profiler clears the caches first, so every piece of data must miss once. Sorted mode makes far fewer L2 requests, so those misses are a bigger share. With the caches left warm, both hit at least 99% at 64K particles.
- **Isn't unsorted slower just because of the extra lookup?** Mostly not. Sorted mode with K = 25 uses the same lookup on most steps and is only 5% slower at 4 million particles.
- **Why not time the sort as part of the cost?** Both modes need it to find neighbors. Only moving the data is extra.
