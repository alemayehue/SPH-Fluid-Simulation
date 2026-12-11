"""Run the timing experiments and write timings.csv and run_log.txt.

Usage (from the project folder):
    python scripts/run_experiments.py                 real run, writes to results/
    python scripts/run_experiments.py --out DIR       write somewhere else (for a trial run)
"""
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "sph_bench.exe"

SWEEP_N = [2**k for k in range(14, 23)]        # 16,384 ... 4,194,304
LARGEST_N = SWEEP_N[-1]
RUNS = 3                                        # separate processes per configuration
STEPS = 20
# Extra warmup steps so the GPU reaches its full clock speed before timing starts. At small N a
# step takes well under 1 ms, so the default of 3 steps is over before the clocks ramp up.
WARMUP = 50

# Experiment B: how often to physically reorder the data.
SORT_EVERY = [1, 5, 10, 25]
B_N = [1_048_576, LARGEST_N]
B_STEPS = 100


def list_configs():
    """Every benchmark run, as (experiment, run_id, n, mode, thread_order, sort_every, steps)."""
    configs = []
    for run in range(RUNS):
        for n in SWEEP_N:
            # A: the main comparison. Only the memory order of particle data differs.
            configs.append(("A", run, n, "unsorted", "cell", 1, STEPS))
            configs.append(("A", run, n, "sorted", "cell", 1, STEPS))
            # D (extra): unsorted data AND threads in random order too.
            configs.append(("D", run, n, "unsorted", "particle", 1, STEPS))
        for n in B_N:
            for k in SORT_EVERY:
                configs.append(("B", run, n, "sorted", "cell", k, B_STEPS))
            configs.append(("B", run, n, "unsorted", "cell", 1, B_STEPS))  # never reordered
    return configs


def gpu_state():
    """Current GPU load and clocks, so the log shows whether the machine was quiet."""
    query = "utilization.gpu,clocks.sm,clocks.mem,pstate,temperature.gpu"
    result = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                            capture_output=True, text=True)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "timings.csv"
    if csv_path.exists():
        sys.exit(f"{csv_path} already exists. Move it away first so old and new runs do not mix.")

    configs = list_configs()
    expected_rows = sum(c[-1] for c in configs)
    errors = 0
    with open(out / "run_log.txt", "a", encoding="utf-8") as log_file:
        def log(text):
            print(text, flush=True)
            log_file.write(text + "\n")
            log_file.flush()

        log(f"=== timing run started {datetime.now().isoformat(timespec='seconds')}")
        log("GPU clocks were NOT locked. State before start (load, SM clock, mem clock, P-state, temp): " + gpu_state())
        for i, (experiment, run, n, mode, thread_order, sort_every, steps) in enumerate(configs, 1):
            args = ["--n", n, "--mode", mode, "--thread-order", thread_order, "--sort-every", sort_every,
                    "--steps", steps, "--warmup", WARMUP, "--experiment", experiment, "--run-id", run,
                    "--csv", csv_path]
            args = [str(a) for a in args]
            log(f"[{i}/{len(configs)}] {datetime.now():%H:%M:%S} sph_bench {' '.join(args[:-2])}")
            result = subprocess.run([str(BENCH)] + args, capture_output=True, text=True)
            if result.returncode != 0:
                errors += 1
                log(f"ERROR exit code {result.returncode}: {result.stderr.strip()}")

        with open(csv_path, newline="", encoding="utf-8") as f:
            actual_rows = sum(1 for _ in csv.DictReader(f))
        ok = errors == 0 and actual_rows == expected_rows
        log(f"{'PASS' if ok else 'FAIL'}: {actual_rows} rows, expected {expected_rows}; {errors} errors")
        log(f"State after: {gpu_state()}")
        log(f"=== timing run finished {datetime.now().isoformat(timespec='seconds')}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
