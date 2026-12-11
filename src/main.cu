// main.cu - command line, simulation loop, timing, CSV output and correctness checks.
#include "cuda_check.h"
#include "grid.h"
#include "particles.h"
#include "sph_kernels.h"
#include "timer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

struct Options {
    int n = 65536;
    bool sorted = false;
    int steps = 20;
    int warmup = 3;
    unsigned int seed = 42;
    int sort_every = 1;
    bool threads_in_cell_order = true;
    std::string csv;                 // empty = do not write a CSV
    std::string experiment = "none"; // label written to the CSV
    int run_id = 0;                  // label written to the CSV
    bool verify = false;
};

static void print_usage() {
    printf("Usage: sph_bench [options]\n"
           "  --n N                     number of particles (default 65536)\n"
           "  --mode unsorted|sorted    particle data order in memory (default unsorted)\n"
           "  --steps S                 timed steps (default 20)\n"
           "  --warmup W                untimed steps first (default 3)\n"
           "  --seed X                  random seed for positions (default 42)\n"
           "  --sort-every K            sorted mode: reorder data every K steps (default 1)\n"
           "  --thread-order cell|particle  unsorted mode: which particle each thread handles (default cell)\n"
           "  --layout soa              data layout (only soa is implemented)\n"
           "  --csv PATH                append one row per timed step to this file\n"
           "  --experiment NAME, --run-id R   labels written to the CSV\n"
           "  --verify                  run correctness checks and exit\n"
           "  --help                    this text\n");
}

static void fail(const std::string& message) {
    fprintf(stderr, "Error: %s (try --help)\n", message.c_str());
    exit(1);
}

static Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string flag = argv[i];
        if (flag == "--help") { print_usage(); exit(0); }
        if (flag == "--verify") { o.verify = true; continue; }
        if (i + 1 >= argc) fail("unknown flag or missing value: " + flag);
        std::string value = argv[++i];
        if (flag == "--n") o.n = atoi(value.c_str());
        else if (flag == "--steps") o.steps = atoi(value.c_str());
        else if (flag == "--warmup") o.warmup = atoi(value.c_str());
        else if (flag == "--seed") o.seed = (unsigned int)atoi(value.c_str());
        else if (flag == "--sort-every") o.sort_every = atoi(value.c_str());
        else if (flag == "--csv") o.csv = value;
        else if (flag == "--experiment") o.experiment = value;
        else if (flag == "--run-id") o.run_id = atoi(value.c_str());
        else if (flag == "--mode" && (value == "sorted" || value == "unsorted")) o.sorted = value == "sorted";
        else if (flag == "--thread-order" && (value == "cell" || value == "particle")) o.threads_in_cell_order = value == "cell";
        else if (flag == "--layout" && value == "soa") {}
        else fail("bad option: " + flag + " " + value);
    }
    if (o.n < 1 || o.steps < 1 || o.warmup < 0 || o.sort_every < 1) fail("numbers must be positive");
    return o;
}

// Everything one simulation needs.
struct Simulation {
    SimBox box;
    Particles particles;
    Grid grid;
    int steps_done = 0;

    Simulation(int n, unsigned int seed) {
        box = make_sim_box(n);
        particles = create_particles(box, seed);
        grid = create_grid(box);
    }
    ~Simulation() { free_particles(particles); free_grid(grid); }

    // One full time step. Returns how long each phase took.
    StepTimes step(const Options& o, StepTimer& timer) {
        // The grid is rebuilt every step in both modes, so neighbors are always exact.
        // sort_every only controls how often particle DATA is moved. On the steps in between,
        // sorted mode also looks particles up through particle_index.
        bool reorder_now = o.sorted && (steps_done % o.sort_every == 0);
        Access access;
        access.indirect = !reorder_now;
        access.threads_in_cell_order = o.threads_in_cell_order;

        timer.begin_step();
        build_grid(box, particles, grid);
        timer.end_phase(GRID_BUILD);
        if (reorder_now) reorder_particles(box, particles, grid);
        timer.end_phase(REORDER);
        launch_density(box, particles, grid, access);
        timer.end_phase(DENSITY);
        launch_forces(box, particles, grid, access);
        timer.end_phase(FORCE);
        launch_integrate(box, particles);
        timer.end_phase(INTEGRATE);
        steps_done++;
        return timer.finish_step();
    }
};

template <typename T>
static std::vector<T> copy_to_host(const T* device_array, int n) {
    std::vector<T> host(n);
    CUDA_CHECK(cudaMemcpy(host.data(), device_array, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5f * (v[m - 1] + v[m]);
}

// ---------------------------------------------------------------- correctness checks

// Compare density with a simple all-pairs CPU sum, which uses no grid at all.
// This catches grid bugs that would affect both modes equally.
static bool check_against_brute_force() {
    const int n = 4096;
    Options o;
    StepTimer timer;
    Simulation sim(n, o.seed);
    std::vector<float4> pos = copy_to_host(sim.particles.pos, n);
    sim.step(o, timer);
    std::vector<float> gpu = copy_to_host(sim.particles.density, n);
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            double dx = (double)pos[i].x - pos[j].x, dy = (double)pos[i].y - pos[j].y, dz = (double)pos[i].z - pos[j].z;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < H2) sum += (H2 - r2) * (H2 - r2) * (H2 - r2);
        }
        double expected = PARTICLE_MASS * POLY6_COEF * sum;
        worst = std::max(worst, std::fabs(gpu[i] - expected) / expected);
    }
    bool ok = worst < 1e-4;
    printf("[%s] density vs. all-pairs CPU sum (N=%d): max relative difference %.3g\n", ok ? "PASS" : "FAIL", n, worst);
    return ok;
}

// One step in each mode from the same start must give the same density and force per particle.
static bool check_modes_agree(bool threads_in_cell_order) {
    const int n = 65536;
    Options unsorted, sorted;
    unsorted.threads_in_cell_order = threads_in_cell_order;
    sorted.sorted = true;
    StepTimer timer;
    Simulation a(n, unsorted.seed), b(n, sorted.seed);
    a.step(unsorted, timer);
    b.step(sorted, timer);

    std::vector<float> rho_a = copy_to_host(a.particles.density, n);
    std::vector<float> rho_b = copy_to_host(b.particles.density, n);
    std::vector<float4> f_a = copy_to_host(a.particles.force, n);
    std::vector<float4> f_b = copy_to_host(b.particles.force, n);
    // After the single reorder, sorted slot s holds original particle index[s].
    std::vector<unsigned int> index = copy_to_host(b.grid.particle_index, n);
    double worst_rho = 0.0, max_force = 0.0, worst_force = 0.0;
    for (int s = 0; s < n; s++) {
        unsigned int i = index[s];
        worst_rho = std::max(worst_rho, (double)std::fabs(rho_b[s] - rho_a[i]) / rho_a[i]);
        max_force = std::max(max_force, (double)std::fabs(f_a[i].x));
        worst_force = std::max(worst_force, (double)std::fabs(f_b[s].x - f_a[i].x));
    }
    double force_diff = worst_force / max_force;
    bool ok = worst_rho < 1e-4 && force_diff < 1e-4;
    printf("[%s] sorted vs. unsorted (N=%d, %s-order threads): max density difference %.3g, max force difference %.3g\n",
           ok ? "PASS" : "FAIL", n, threads_in_cell_order ? "cell" : "particle", worst_rho, force_diff);
    return ok;
}

// The simulation must not blow up.
static bool check_stable(bool sorted) {
    const int n = 65536, steps = 100;
    Options o;
    o.sorted = sorted;
    StepTimer timer;
    Simulation sim(n, o.seed);
    std::vector<float4> start = copy_to_host(sim.particles.pos, n);
    for (int s = 0; s < steps; s++) sim.step(o, timer);
    if (!sorted) {  // unsorted mode keeps particles in place in memory, so start[i] and end[i] match up
        std::vector<float4> end = copy_to_host(sim.particles.pos, n);
        double total = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = end[i].x - start[i].x, dy = end[i].y - start[i].y, dz = end[i].z - start[i].z;
            total += std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        printf("[INFO] mean distance moved in %d steps: %.4f of a cell width\n", steps, total / n / CELL_SIZE);
    }
    int bad = 0;
    for (float rho : copy_to_host(sim.particles.density, n)) if (!std::isfinite(rho)) bad++;
    for (float4 p : copy_to_host(sim.particles.pos, n)) if (!std::isfinite(p.x + p.y + p.z)) bad++;
    printf("[%s] no NaN/Inf after %d steps (N=%d, %s): %d bad values\n", bad ? "FAIL" : "PASS", steps, n,
           sorted ? "sorted" : "unsorted", bad);
    return bad == 0;
}

static int run_verify() {
    bool ok = check_against_brute_force();
    ok = check_modes_agree(true) && ok;
    ok = check_modes_agree(false) && ok;
    ok = check_stable(false) && ok;
    ok = check_stable(true) && ok;
    printf("VERIFY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- benchmark

static std::string timestamp_now() {
    time_t now = time(nullptr);
    char text[32];
    strftime(text, sizeof text, "%Y-%m-%dT%H:%M:%S", localtime(&now));
    return text;
}

static void write_csv(const Options& o, const std::vector<StepTimes>& times, float avg_neighbors) {
    cudaDeviceProp gpu;
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    FILE* f = fopen(o.csv.c_str(), "a");
    if (!f) fail("cannot open " + o.csv);
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)  // new file: write the column names first
        fprintf(f, "timestamp,gpu_name,l2_bytes,n,mode,layout,sort_every,step,grid_build_ms,reorder_ms,density_ms,"
                   "force_ms,integrate_ms,total_ms,avg_neighbors,bytes_per_particle,seed,thread_order,experiment,run_id\n");
    std::string now = timestamp_now();
    for (size_t s = 0; s < times.size(); s++) {
        const float* t = times[s].phase_ms;
        fprintf(f, "%s,%s,%d,%d,%s,soa,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%d,%u,%s,%s,%d\n",
                now.c_str(), gpu.name, gpu.l2CacheSize, o.n, o.sorted ? "sorted" : "unsorted", o.sort_every, (int)s,
                t[GRID_BUILD], t[REORDER], t[DENSITY], t[FORCE], t[INTEGRATE], times[s].total_ms, avg_neighbors,
                BYTES_FORCE_PASS, o.seed, o.threads_in_cell_order ? "cell" : "particle", o.experiment.c_str(), o.run_id);
    }
    fclose(f);
}

static void run_benchmark(const Options& o) {
    StepTimer timer;
    Simulation sim(o.n, o.seed);
    // Grid is needed before neighbors can be counted; positions do not change here.
    build_grid(sim.box, sim.particles, sim.grid);
    float avg_neighbors = measure_average_neighbors(sim.box, sim.particles, sim.grid);

    for (int s = 0; s < o.warmup; s++) sim.step(o, timer);
    std::vector<StepTimes> times;
    for (int s = 0; s < o.steps; s++) times.push_back(sim.step(o, timer));

    if (!o.csv.empty()) write_csv(o, times, avg_neighbors);

    printf("N=%d mode=%s sort_every=%d  avg neighbors=%.2f\n", o.n, o.sorted ? "sorted" : "unsorted", o.sort_every, avg_neighbors);
    printf("data read per particle: %d B (density pass), %d B (force pass); force-pass data = %.2f MB\n",
           BYTES_DENSITY_PASS, BYTES_FORCE_PASS, (double)o.n * BYTES_FORCE_PASS / (1024 * 1024));
    printf("median ms:");
    for (int k = 0; k < NUM_PHASES; k++) {
        std::vector<float> v;
        for (auto& t : times) v.push_back(t.phase_ms[k]);
        printf("  %s=%.4f", PHASE_NAMES[k], median(v));
    }
    std::vector<float> totals;
    for (auto& t : times) totals.push_back(t.total_ms);
    printf("  total=%.4f\n", median(totals));
}

int main(int argc, char** argv) {
    Options o = parse_options(argc, argv);
    if (o.verify) return run_verify();
    run_benchmark(o);
    return 0;
}
