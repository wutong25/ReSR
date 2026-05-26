from __future__ import annotations

import json
from pathlib import Path

import sys

RESR_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RESR_ROOT.parent
BASELINES_ROOT = PROJECT_ROOT.joinpath("baselines")
if str(BASELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINES_ROOT))

from resr.config import ReSRConfig


RESR_ABLATION_CHOICES = (
    "full",
    "no_supporting_signals",
    "no_probe",
    "no_reference",
    "no_scheduler",
)


def add_resr_ablation_argument(parser):
    parser.add_argument(
        "--ablation",
        choices=RESR_ABLATION_CHOICES,
        default="full",
        help=(
            "ReSR variant to run. `full` is the paper main method "
            "(VRSR + reference/probe diagnostics + token guidance). "
            "`no_supporting_signals` removes training-only token guidance."
        ),
    )
    return parser


def get_resr_save_path(dataset_root: Path, ablation: str) -> Path:
    if ablation not in RESR_ABLATION_CHOICES:
        raise ValueError(f"Unsupported ReSR ablation: {ablation}")
    if ablation == "full":
        return dataset_root.joinpath("resr_main")
    return dataset_root.joinpath(f"resr_{ablation}")


def _format_float_tag(value: float) -> str:
    normalized = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if normalized == "":
        normalized = "0"
    return normalized.replace("-", "m").replace(".", "p")


def get_resr_variant_save_path(
    dataset_root: Path,
    ablation: str,
    *,
    teacher_alignment_coefficient: float = 0.0,
    teacher_alignment_mode: str = "margin",
    teacher_alignment_schedule: str = "constant",
    teacher_alignment_warmup_epochs: int = 0,
    teacher_alignment_confidence_threshold: float = 0.0,
    teacher_alignment_require_correct: bool = False,
    selection_variant_tag: str | None = None,
) -> Path:
    save_path = get_resr_save_path(dataset_root, ablation)
    suffixes = []

    if float(teacher_alignment_coefficient) > 0.0:
        teacher_suffix = f"tea_{teacher_alignment_mode}_u{_format_float_tag(teacher_alignment_coefficient)}"
        if str(teacher_alignment_schedule).lower() != "constant":
            teacher_suffix += f"_sched{teacher_alignment_schedule}_w{int(teacher_alignment_warmup_epochs)}"
        if float(teacher_alignment_confidence_threshold) > 0.0:
            teacher_suffix += f"_conf{_format_float_tag(teacher_alignment_confidence_threshold)}"
        if bool(teacher_alignment_require_correct):
            teacher_suffix += "_correct"
        suffixes.append(teacher_suffix)

    if selection_variant_tag:
        suffixes.append(str(selection_variant_tag))

    if not suffixes:
        return save_path

    return save_path.parent.joinpath(f"{save_path.name}_{'_'.join(suffixes)}")


def save_resr_run_metadata(
    save_path: Path,
    *,
    dataset: str,
    ablation: str,
    selected_seeds,
    teacher_alignment_coefficient: float = 0.0,
    teacher_alignment_mode: str = "margin",
    teacher_alignment_schedule: str = "constant",
    teacher_alignment_warmup_epochs: int = 0,
    teacher_alignment_confidence_threshold: float = 0.0,
    teacher_alignment_require_correct: bool = False,
    use_generator_scheduler_guidance: bool = True,
    use_predictor_scheduler_guidance: bool = True,
    probe_gap_threshold: float = 0.0,
    predictor_gap_threshold: float = 0.0,
    gap_ema_decay: float = 0.0,
    probe_calibration_coefficient: float = 0.0,
    probe_calibration_temperature: float = 1.0,
    probe_calibration_warmup_epochs: int = 0,
    probe_calibration_ramp_epochs: int = 1,
    probe_calibration_min_gain: float = 0.0,
    probe_init_from_online: bool = True,
    model_selection_rate_weight: float | None = None,
    model_selection_frag_weight: float | None = None,
    model_selection_min_f1: float | None = None,
    model_selection_min_rate: float | None = None,
    model_selection_clf_penalty: float | None = None,
    early_stopping_patience: int | None = None,
) -> None:
    payload = {
        "dataset": dataset,
        "ablation": ablation,
        "selected_seeds": list(selected_seeds),
        "teacher_alignment": {
            "coefficient": float(teacher_alignment_coefficient),
            "mode": teacher_alignment_mode,
            "schedule": teacher_alignment_schedule,
            "warmup_epochs": int(teacher_alignment_warmup_epochs),
            "confidence_threshold": float(teacher_alignment_confidence_threshold),
            "require_correct": bool(teacher_alignment_require_correct),
        },
        "scheduler_guidance": {
            "generator": bool(use_generator_scheduler_guidance),
            "predictor": bool(use_predictor_scheduler_guidance),
            "probe_gap_threshold": float(probe_gap_threshold),
            "predictor_gap_threshold": float(predictor_gap_threshold),
            "gap_ema_decay": float(gap_ema_decay),
            "probe_calibration_coefficient": float(probe_calibration_coefficient),
            "probe_calibration_temperature": float(probe_calibration_temperature),
            "probe_calibration_warmup_epochs": int(probe_calibration_warmup_epochs),
            "probe_calibration_ramp_epochs": int(probe_calibration_ramp_epochs),
            "probe_calibration_min_gain": float(probe_calibration_min_gain),
            "probe_init_from_online": bool(probe_init_from_online),
        },
        "model_selection": {
            "rate_weight": None if model_selection_rate_weight is None else float(model_selection_rate_weight),
            "frag_weight": None if model_selection_frag_weight is None else float(model_selection_frag_weight),
            "min_f1": None if model_selection_min_f1 is None else float(model_selection_min_f1),
            "min_rate": None if model_selection_min_rate is None else float(model_selection_min_rate),
            "clf_penalty": None if model_selection_clf_penalty is None else float(model_selection_clf_penalty),
        },
        "early_stopping": {
            "patience": None if early_stopping_patience is None else int(early_stopping_patience),
        },
    }
    save_path.joinpath("run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def apply_resr_ablation(
    config: ReSRConfig,
    ablation: str,
):
    if ablation not in RESR_ABLATION_CHOICES:
        raise ValueError(f"Unsupported ReSR ablation: {ablation}")

    model_overrides = {}

    if ablation == "full":
        return model_overrides

    if ablation == "no_supporting_signals":
        _disable_token_guidance(config)
    elif ablation == "no_probe":
        model_overrides["use_probe_diagnostics"] = False
    elif ablation == "no_reference":
        model_overrides["use_reference_diagnostics"] = False
    elif ablation == "no_scheduler":
        model_overrides["use_probe_diagnostics"] = False
        _make_scheduler_fixed_alternating(config)

    return model_overrides


def _disable_token_guidance(config: ReSRConfig) -> None:
    config.teacher_alignment_coefficient = 0.0
    config.teacher_alignment_confidence_threshold = 0.0
    config.teacher_alignment_require_correct = False


def _make_scheduler_fixed_alternating(config: ReSRConfig) -> None:
    config.alpha = 0.0
    config.beta = 0.0
    config.gamma = 0.0
    config.delta = 0.0
    config.eta = 0.0
    config.mu = 0.0
    config.nu = 0.0
    config.warmup_epochs = 0
    config.inherit_gap_threshold = 0.0
    config.inherit_patience = 0
    config.inherit_slices = 0
    config.collapse_min_rate = 0.0
    config.collapse_max_rate = 1.0
    config.recovery_slices = 0





