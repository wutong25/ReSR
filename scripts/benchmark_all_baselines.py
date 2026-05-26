from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINES_DIR = REPO_ROOT / "baselines"
GENSPP_DIR = BASELINES_DIR / "genspp"
RESR_DIR = REPO_ROOT
DEFAULT_OUTPUT_DIR = REPO_ROOT / "efficiency_results"
BASELINE_METHODS = ("fr", "mgr", "mcd", "grat", "genspp", "resr")
METHOD_LABELS = {
    "fr": "FR",
    "mgr": "MGR",
    "mcd": "MCD",
    "grat": "G-RAT",
    "genspp": "GenSPP",
    "resr": "ReSR",
}


@dataclass
class BenchmarkResult:
    method: str
    dataset: str
    elapsed_seconds: float
    peak_gpu_memory_mb: Optional[int]
    return_code: int
    command: list[str]
    cwd: str
    stdout_log: str
    stderr_log: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark training efficiency for all rationale baselines.")
    parser.add_argument("--dataset", choices=["toy", "hatexplain"], required=True, help="Dataset to benchmark.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[*BASELINE_METHODS, "all"],
        default=["all"],
        help="Methods to benchmark. Defaults to all benchmarked methods.",
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable used to launch training scripts.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where logs, CSV, and LaTeX summaries will be written.",
    )
    parser.add_argument("--cuda-device", type=int, default=None, help="Optional CUDA device passed via CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--monitor-gpu", action="store_true", help="Monitor peak GPU memory with nvidia-smi.")
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=2.0,
        help="Seconds between GPU memory polls when monitoring is enabled.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[2023],
        help="Seed subset passed to Lightning-based baselines and ReSR.",
    )
    parser.add_argument(
        "--genspp-runs",
        type=int,
        default=1,
        help="Value passed to GenSPP --n (number of full runs).",
    )
    parser.add_argument(
        "--genspp-workers",
        type=int,
        default=1,
        help="Value passed to GenSPP --w.",
    )
    parser.add_argument(
        "--genspp-test-name",
        default=None,
        help="Optional output prefix for GenSPP results.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force launched commands to run on CPU when supported.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def normalize_methods(requested_methods: list[str]) -> list[str]:
    if "all" in requested_methods:
        return list(BASELINE_METHODS)

    ordered_methods = []
    for method in BASELINE_METHODS:
        if method in requested_methods:
            ordered_methods.append(method)
    return ordered_methods


def query_gpu_memory(device: int) -> Optional[int]:
    if shutil.which("nvidia-smi") is None:
        return None

    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None

    output = completed.stdout.strip().splitlines()
    if not output:
        return None

    try:
        return int(output[0].strip())
    except ValueError:
        return None


def build_training_command(args: argparse.Namespace, method: str) -> tuple[list[str], Path]:
    if method == "genspp":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_name = args.genspp_test_name or f"efficiency_{args.dataset}_{timestamp}"
        command = [
            args.python,
            "train.py",
            args.dataset,
            test_name,
            "--n",
            str(args.genspp_runs),
            "--w",
            str(args.genspp_workers),
        ]
        if args.cpu:
            command.append("--cpu")
        return command, GENSPP_DIR

    if method == "resr":
        module_name = f"resr.runnables.{args.dataset}_resr_train"
        cwd = RESR_DIR
    else:
        module_name = f"runnables.{args.dataset}_{method}_train"
        cwd = BASELINES_DIR
    command = [args.python, "-m", module_name, "--force-retrain"]
    if args.seeds:
        command.extend(["--seeds", *[str(seed) for seed in args.seeds]])
    return command, cwd


def run_benchmark(
    *,
    method: str,
    dataset: str,
    command: list[str],
    cwd: Path,
    output_dir: Path,
    cuda_device: Optional[int],
    monitor_gpu: bool,
    monitor_interval: float,
    cpu: bool,
    dry_run: bool,
) -> BenchmarkResult:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stdout_log = output_dir / f"{method}_{dataset}_{timestamp}.stdout.log"
    stderr_log = output_dir / f"{method}_{dataset}_{timestamp}.stderr.log"

    if dry_run:
        print(f"[DRY-RUN] cwd={cwd}")
        print(f"[DRY-RUN] command={' '.join(command)}")
        return BenchmarkResult(
            method=method,
            dataset=dataset,
            elapsed_seconds=0.0,
            peak_gpu_memory_mb=None,
            return_code=0,
            command=command,
            cwd=str(cwd),
            stdout_log=str(stdout_log),
            stderr_log=str(stderr_log),
        )

    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("WANDB_DISABLED", "true")
    env.setdefault("WANDB_SILENT", "true")

    peak_gpu_memory_mb: Optional[int] = None
    start_time = time.perf_counter()

    with stdout_log.open("w", encoding="utf-8") as stdout_handle, stderr_log.open("w", encoding="utf-8") as stderr_handle:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )

        if monitor_gpu and cuda_device is not None:
            peak_gpu_memory_mb = 0
            while process.poll() is None:
                current_memory = query_gpu_memory(cuda_device)
                if current_memory is not None:
                    peak_gpu_memory_mb = max(peak_gpu_memory_mb, current_memory)
                time.sleep(max(monitor_interval, 0.1))
            current_memory = query_gpu_memory(cuda_device)
            if current_memory is not None:
                peak_gpu_memory_mb = max(peak_gpu_memory_mb or 0, current_memory)
        else:
            process.wait()

    elapsed_seconds = time.perf_counter() - start_time
    return BenchmarkResult(
        method=method,
        dataset=dataset,
        elapsed_seconds=elapsed_seconds,
        peak_gpu_memory_mb=peak_gpu_memory_mb,
        return_code=int(process.returncode),
        command=command,
        cwd=str(cwd),
        stdout_log=str(stdout_log),
        stderr_log=str(stderr_log),
    )


def build_table_rows(results: list[BenchmarkResult]) -> list[dict]:
    genspp_result = next((result for result in results if result.method == "genspp" and result.elapsed_seconds > 0.0), None)
    rows = []
    for result in results:
        speedup = "-"
        if genspp_result is not None and result.elapsed_seconds > 0.0:
            speedup = f"{genspp_result.elapsed_seconds / result.elapsed_seconds:.2f}x"

        rows.append(
            {
                "method": result.method,
                "label": METHOD_LABELS[result.method],
                "dataset": result.dataset,
                "elapsed_seconds": result.elapsed_seconds,
                "elapsed_minutes": result.elapsed_seconds / 60.0,
                "peak_gpu_memory_mb": result.peak_gpu_memory_mb if result.peak_gpu_memory_mb is not None else "-",
                "speedup_vs_genspp": speedup,
                "return_code": result.return_code,
            }
        )

    method_order = {method: index for index, method in enumerate(BASELINE_METHODS)}
    rows.sort(key=lambda row: method_order[row["method"]])
    return rows


def write_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "label",
        "dataset",
        "elapsed_seconds",
        "elapsed_minutes",
        "peak_gpu_memory_mb",
        "speedup_vs_genspp",
        "return_code",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def write_markdown(rows: list[dict], output_path: Path) -> None:
    lines = [
        "| Model | Dataset | Time (min) | GPU Mem (MB) | Speedup vs GenSPP | Return Code |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['dataset']} | {row['elapsed_minutes']:.2f} | "
            f"{row['peak_gpu_memory_mb']} | {row['speedup_vs_genspp']} | {row['return_code']} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(rows: list[dict], output_path: Path, dataset: str) -> None:
    lines = [
        "% requires: \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Training efficiency on {dataset}. Wall-clock time is measured by launching each training entry point as a subprocess.}}",
        f"\\label{{tab:{dataset}_efficiency}}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Model & Time (min) $\\downarrow$ & Peak GPU (MB) $\\downarrow$ & Speedup vs GenSPP $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {row['elapsed_minutes']:.2f} & {row['peak_gpu_memory_mb']} & {row['speedup_vs_genspp']} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(results: list[BenchmarkResult], rows: list[dict], output_dir: Path, dataset: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"benchmark_{dataset}_{timestamp}.json"
    csv_path = output_dir / f"benchmark_{dataset}_{timestamp}.csv"
    md_path = output_dir / f"benchmark_{dataset}_{timestamp}.md"
    tex_path = output_dir / f"benchmark_{dataset}_{timestamp}.tex"

    payload = {
        "results": [asdict(result) for result in results],
        "table_rows": rows,
        "generated_at": timestamp,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    write_latex(rows, tex_path, dataset)
    return json_path


def main() -> None:
    args = parse_args()
    methods = normalize_methods(args.methods)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkResult] = []
    for method in methods:
        command, cwd = build_training_command(args, method)
        print(f"Running {METHOD_LABELS[method]} on {args.dataset}...")
        result = run_benchmark(
            method=method,
            dataset=args.dataset,
            command=command,
            cwd=cwd,
            output_dir=output_dir,
            cuda_device=args.cuda_device,
            monitor_gpu=args.monitor_gpu,
            monitor_interval=args.monitor_interval,
            cpu=args.cpu,
            dry_run=args.dry_run,
        )
        results.append(result)
        print(
            f"Finished {METHOD_LABELS[method]}: "
            f"elapsed={result.elapsed_seconds:.2f}s, peak_gpu_memory_mb={result.peak_gpu_memory_mb}, "
            f"return_code={result.return_code}"
        )
        if result.return_code != 0:
            print(f"  stderr log: {result.stderr_log}")

    rows = build_table_rows(results)
    summary_path = write_summary(results, rows, output_dir, args.dataset)
    print(f"Saved benchmark summary to {summary_path}")


if __name__ == "__main__":
    main()
