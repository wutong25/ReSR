import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


RESR_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RESR_ROOT.parent
BASELINES_ROOT = PROJECT_ROOT.joinpath("baselines")
if str(BASELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINES_ROOT))


DEFAULT_METRICS = {
    "validation": ["f1", "hl_pos_f1", "hl_rate", "hl_size", "loss", "select_score"],
    "test": ["f1", "hl_pos_f1", "hl_rate", "hl_size", "loss"],
}

DEFAULT_VARIANTS = {
    "resr_main",
    "resr_no_probe",
    "resr_no_reference",
    "resr_no_scheduler",
    "resr_no_supporting_signals",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize ReSR variant results from saved metrics.npy files.")
    parser.add_argument(
        "--dataset",
        choices=["toy", "hatexplain", "all"],
        default="all",
        help="Filter by dataset. Defaults to all ReSR result directories.",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test", "both"],
        default="test",
        help="Which split to display. Defaults to test.",
    )
    parser.add_argument(
        "--contains",
        type=str,
        default=None,
        help="Optional substring filter on the variant folder path.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path to save the summary table as CSV.",
    )
    return parser.parse_args()


def load_run_config(result_dir: Path):
    config_path = result_dir.joinpath("run_config.json")
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def format_metric(metrics, split_name: str, metric_name: str):
    split_metrics = metrics.get(split_name, {})
    avg_key = f"avg_{split_name}_{metric_name}"
    if avg_key in split_metrics:
        mean, std = split_metrics[avg_key]
        return f"{float(mean):.4f} +/- {float(std):.4f}", float(mean)
    return "-", float("-inf")


def describe_variant(relative_variant: str, run_config):
    if run_config is None:
        return relative_variant

    ablation = run_config.get("ablation", "full")
    description = [ablation]

    teacher_cfg = run_config.get("teacher_alignment", {})
    if float(teacher_cfg.get("coefficient", 0.0)) > 0.0:
        schedule = teacher_cfg.get("schedule", "constant")
        warmup_epochs = int(teacher_cfg.get("warmup_epochs", 0))
        description.append(
            "tea("
            f"mode={teacher_cfg.get('mode', 'margin')},"
            f"kl={teacher_cfg.get('coefficient', 0.0):.4f},"
            f"sched={schedule},"
            f"warm={warmup_epochs})"
        )

    return " | ".join(description)


def collect_rows(results_root: Path, dataset_filter: str, split_filter: str, contains: str | None):
    rows = []
    split_names = ["validation", "test"] if split_filter == "both" else [split_filter]

    for metrics_path in results_root.rglob("metrics.npy"):
        relative = metrics_path.relative_to(results_root)
        dataset_name = relative.parts[0]
        if dataset_filter != "all" and dataset_name != dataset_filter:
            continue

        relative_variant = "/".join(relative.parts[1:-1])
        if "resr" not in relative_variant.lower():
            continue
        variant_name = Path(relative_variant).name
        if contains is None and variant_name not in DEFAULT_VARIANTS:
            continue
        if contains is not None and contains not in relative_variant:
            continue

        metrics = np.load(metrics_path.as_posix(), allow_pickle=True).item()
        run_config = load_run_config(metrics_path.parent)
        variant_label = describe_variant(relative_variant, run_config)

        for split_name in split_names:
            metric_names = DEFAULT_METRICS[split_name]
            row = {
                "dataset": dataset_name,
                "variant": variant_label,
                "folder": relative_variant,
                "split": split_name,
                "path": metrics_path.parent.as_posix(),
            }
            sort_value = float("-inf")
            for metric_name in metric_names:
                metric_value, raw_value = format_metric(metrics, split_name, metric_name)
                row[metric_name] = metric_value
                if metric_name == "hl_pos_f1":
                    sort_value = raw_value
            row["_sort_hl_pos_f1"] = sort_value
            rows.append(row)

    return rows


if __name__ == "__main__":
    args = parse_args()
    results_root = RESR_ROOT.joinpath("results")

    rows = collect_rows(
        results_root=results_root,
        dataset_filter=args.dataset,
        split_filter=args.split,
        contains=args.contains,
    )

    if not rows:
        print("No matching ReSR metrics were found.")
        raise SystemExit(0)

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["dataset", "split", "_sort_hl_pos_f1"], ascending=[True, True, False]).drop(
        columns=["_sort_hl_pos_f1"]
    )

    if args.output_csv is not None:
        output_path = Path(args.output_csv).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved summary to {output_path}")

    print(df.to_string(index=False))






