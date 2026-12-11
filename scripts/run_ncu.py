"""Profile the two neighbor kernels with Nsight Compute and write results/ncu_summary.csv.

Needs permission to read GPU performance counters. If ncu reports ERR_NVGPUCTRPERM:
NVIDIA Control Panel > Desktop > Enable Developer Settings, then Developer >
Manage GPU Performance Counters > Allow access to all users.

Usage (from the project folder):
    python scripts/run_ncu.py                 counters for every config
    python scripts/run_ncu.py --warm          do not clear the caches first; writes ncu_summary_warm.csv
    python scripts/run_ncu.py --full-reports  also save .ncu-rep files for the Nsight Compute GUI
"""
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BENCH = ROOT / "sph_bench.exe"

SIZES = [65_536, 524_288, 4_194_304]  # fits in L2 / about the L2 size (20 of 24 MiB) / far larger
LARGEST_N = SIZES[-1]
# (name in the output, --mode, --thread-order)
MODES = [("unsorted", "unsorted", "cell"),
         ("sorted", "sorted", "cell"),
         ("unsorted_random_threads", "unsorted", "particle")]

# Name in our summary -> ncu metric name.
METRICS = {
    "time_ns": "gpu__time_duration.sum",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "dram_read_bytes": "dram__bytes_op_read.sum",
    "dram_write_bytes": "dram__bytes_op_write.sum",
    "l2_read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "mem_throughput_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
}
KERNELS = "compute_density_pressure|compute_forces"
WARMUP_STEPS = 3
KERNELS_PER_STEP = 2


def find_ncu():
    """Use ncu.exe directly: the ncu.bat wrapper breaks on the '|' in the kernel filter."""
    found = sorted(Path("C:/Program Files/NVIDIA Corporation").glob("Nsight Compute*/target/*/ncu.exe"))
    if not found:
        sys.exit("ncu.exe not found. Is Nsight Compute installed?")
    return str(found[-1])


def log(text):
    print(text, flush=True)
    with open(RESULTS / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")


def parse(stdout):
    """Pick the CSV table out of ncu's output. Returns one dict per profiled kernel."""
    lines = stdout.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if header is None:
        return []
    rows = list(csv.DictReader(line for line in lines[header:] if line.startswith('"')))
    return [r for r in rows if r["ID"]]  # the row with no ID only lists the units


def profile(ncu, n, name, mode, thread_order, warm):
    skip = WARMUP_STEPS * KERNELS_PER_STEP
    command = [ncu, "--kernel-name", f"regex:{KERNELS}",
               "--launch-skip", str(skip), "--launch-count", str(KERNELS_PER_STEP),
               "--metrics", ",".join(METRICS.values()),
               # By default ncu empties the caches before each measurement.
               "--cache-control", "none" if warm else "all",
               "--csv", "--page", "raw", "--print-units", "base",
               str(BENCH), "--n", str(n), "--mode", mode, "--thread-order", thread_order,
               "--steps", "5", "--warmup", str(WARMUP_STEPS)]
    log(f"{datetime.now():%H:%M:%S} ncu N={n} {name}{' (warm cache)' if warm else ''}")
    result = subprocess.run(command, capture_output=True, text=True)
    (RESULTS / f"ncu_{name}_{n}{'_warm' if warm else ''}.csv").write_text(result.stdout, encoding="utf-8")
    if "ERR_NVGPUCTRPERM" in result.stdout + result.stderr:
        log("ERROR: no permission to read GPU performance counters (see the top of run_ncu.py)")
        sys.exit(1)

    kernels = parse(result.stdout)
    if len(kernels) != KERNELS_PER_STEP:
        log(f"ERROR: expected {KERNELS_PER_STEP} profiled kernels, got {len(kernels)}:\n{result.stdout}\n{result.stderr}")
        sys.exit(1)
    rows = []
    for k in kernels:
        row = {"n": n, "mode": name, "kernel": "density" if "density" in k["Kernel Name"] else "forces"}
        for column, metric in METRICS.items():
            # A missing value is left blank, never guessed.
            row[column] = k.get(metric, "").replace(",", "")
            if row[column] in ("", "n/a"):
                log(f"WARNING: metric {metric} returned no value")
        rows.append(row)
    return rows


def save_full_reports(ncu):
    for name, mode, thread_order in MODES[:2]:
        target = RESULTS / f"forces_{name}_large"
        log(f"full report: {target.name}.ncu-rep")
        subprocess.run([ncu, "--set", "full", "-f", "--kernel-name", "regex:compute_forces",
                        "--launch-skip", str(WARMUP_STEPS), "--launch-count", "1", "-o", str(target),
                        str(BENCH), "--n", str(LARGEST_N), "--mode", mode, "--steps", "2"], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--full-reports", action="store_true")
    args = parser.parse_args()
    ncu = find_ncu()
    log(f"=== ncu run started {datetime.now().isoformat(timespec='seconds')}")
    log("Metric substitution: dram__bytes_read/write.sum do not exist on GB206; "
        "using dram__bytes_op_read.sum and dram__bytes_op_write.sum.")
    rows = []
    for n in SIZES:
        for name, mode, thread_order in MODES:
            rows += profile(ncu, n, name, mode, thread_order, args.warm)
    summary = "ncu_summary_warm.csv" if args.warm else "ncu_summary.csv"
    with open(RESULTS / summary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "mode", "kernel", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    log(f"wrote {summary} ({len(rows)} rows)")
    if args.full_reports:
        save_full_reports(ncu)
    log(f"=== ncu run finished {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
