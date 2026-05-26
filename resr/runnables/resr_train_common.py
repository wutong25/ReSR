import argparse
import logging
import sys
from pathlib import Path

import lightning as L
import numpy as np
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
from torchmetrics.classification.f_beta import F1Score

RESR_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = RESR_ROOT.parent
BASELINES_ROOT = PROJECT_ROOT.joinpath("baselines")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BASELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINES_ROOT))

from components.callbacks import PycharmProgressBar
from components.data_loader import HatexplainLoader, ToyLoader
from components.metrics import BinaryHighlightF1Score, SelectionRate, SelectionSize
from resr.components.resr import ReSRHlModel
from components.processing import (
    GloVeEmbedderCollator,
    HighlightDataset,
    HighlightExtractor,
    OneHotEmbedderCollator,
)
from configurations.base import ConfigKey
from resr.config import ReSRConfig
from resr.modeling.vrsr import VRSRHyperparams
from modeling.spp import MCD
from resr.runnables.resr_ablation import (
    add_resr_ablation_argument,
    apply_resr_ablation,
    get_resr_save_path,
    get_resr_variant_save_path,
    save_resr_run_metadata,
)


def parse_resr_args(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--teacher-alignment-coefficient", type=float, default=None)
    parser.add_argument("--teacher-alignment-mode", choices=["margin", "grad_input"], default=None)
    parser.add_argument(
        "--teacher-alignment-schedule",
        choices=["constant", "linear_warmup", "linear_decay"],
        default=None,
    )
    parser.add_argument("--teacher-alignment-warmup-epochs", type=int, default=None)
    parser.add_argument("--teacher-alignment-confidence-threshold", type=float, default=None)
    parser.add_argument("--teacher-alignment-require-correct", action="store_true", default=None)
    parser.add_argument("--probe-calibration-coefficient", type=float, default=None)
    parser.add_argument("--probe-calibration-temperature", type=float, default=None)
    parser.add_argument("--probe-calibration-warmup-epochs", type=int, default=None)
    parser.add_argument("--probe-calibration-ramp-epochs", type=int, default=None)
    parser.add_argument("--probe-calibration-min-gain", type=float, default=None)
    parser.add_argument("--probe-init-from-online", action="store_true", default=None)
    parser.add_argument("--probe-reset-from-scratch", action="store_false", dest="probe_init_from_online")
    parser.add_argument("--model-selection-rate-weight", type=float, default=None)
    parser.add_argument("--model-selection-frag-weight", type=float, default=None)
    parser.add_argument("--model-selection-min-f1", type=float, default=None)
    parser.add_argument("--model-selection-min-rate", type=float, default=None)
    parser.add_argument("--model-selection-clf-penalty", type=float, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    add_resr_ablation_argument(parser)
    return parser.parse_args()


def run_resr(dataset: str, args) -> None:
    logging.basicConfig(level=logging.INFO)

    dataset = dataset.lower()
    if dataset not in {"hatexplain", "toy"}:
        raise ValueError(f"Unsupported ReSR dataset: {dataset}")

    config = ReSRConfig.from_config(key=ConfigKey(dataset=dataset, tags={"spp", "resr"}))
    ablation_model_overrides = apply_resr_ablation(config, args.ablation)
    logging.info("Running %s ReSR ablation: %s", dataset, args.ablation)

    resolved = _resolve_run_config(config, args)
    dataset_root = RESR_ROOT.joinpath("results", dataset)
    save_path = _make_save_path(dataset_root, args.ablation, resolved)
    save_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_path.joinpath("checkpoints")
    ckpt_path.mkdir(parents=True, exist_ok=True)

    _log_run_config(resolved)

    seed_everything(seed=15000)
    train_data, val_data, test_data, collator, extractor = _build_data(dataset, config)
    vrsr_hparams = _build_vrsr_hparams(config, resolved)
    selected_seeds = args.seeds if args.seeds is not None else config.seeds

    save_resr_run_metadata(
        save_path=save_path,
        dataset=dataset,
        ablation=args.ablation,
        selected_seeds=selected_seeds,
        **_metadata_kwargs(resolved),
    )

    metrics = {}
    trainer_args = {
        "accelerator": "auto",
        "devices": 1,
        "accumulate_grad_batches": 1,
        "max_epochs": 500,
    }

    for seed in selected_seeds:
        seed_everything(seed=seed)
        seed_ckpt_path = ckpt_path.joinpath(f"seed={seed}")
        seed_ckpt_path.mkdir(parents=True, exist_ok=True)

        model = _build_resr_model(
            config=config,
            collator=collator,
            vrsr_hparams=vrsr_hparams,
            train_data=train_data,
            val_data=val_data,
            resolved=resolved,
            ablation_model_overrides=ablation_model_overrides,
        )

        existing_ckpts = _list_checkpoints(seed_ckpt_path)
        should_train = args.force_retrain or not existing_ckpts
        checkpoint_callback = ModelCheckpoint(
            monitor="val_select_score",
            mode="max",
            dirpath=seed_ckpt_path,
        )
        trainer = L.Trainer(
            **trainer_args,
            callbacks=[
                EarlyStopping(
                    monitor="val_select_score",
                    mode="max",
                    patience=resolved["early_stopping_patience"],
                ),
                checkpoint_callback,
                PycharmProgressBar(),
            ],
            deterministic=True,
            logger=None,
        )

        if should_train:
            if args.force_retrain and existing_ckpts:
                logging.info("Force retrain enabled for seed %s; existing checkpoints will be ignored.", seed)
            trainer.fit(model, train_dataloaders=train_data, val_dataloaders=val_data)
            if checkpoint_callback.best_model_path:
                ckpt_filepath = Path(checkpoint_callback.best_model_path)
            else:
                existing_ckpts = _list_checkpoints(seed_ckpt_path)
                if not existing_ckpts:
                    raise FileNotFoundError(f"No checkpoint was produced for seed {seed} in {seed_ckpt_path}.")
                ckpt_filepath = existing_ckpts[0]
        else:
            logging.info("Found existing checkpoint! Skipping model training...")
            ckpt_filepath = existing_ckpts[0]

        logging.info("Using checkpoint for seed %s: %s", seed, ckpt_filepath)
        model = _load_resr_model(
            ckpt_filepath=ckpt_filepath,
            config=config,
            collator=collator,
            vrsr_hparams=vrsr_hparams,
            resolved=resolved,
            ablation_model_overrides=ablation_model_overrides,
        )

        seed_everything(seed=seed)
        val_metrics = trainer.validate(model=model, dataloaders=val_data)[0]
        logging.info("Validation metrics: %s", val_metrics)

        model.enable_storing_predictions()
        test_metrics = trainer.test(model=model, dataloaders=test_data)[0]
        test_predictions = model.test_predictions
        logging.info("Test metrics: %s", test_metrics)

        for metric_name, metric_value in val_metrics.items():
            metrics.setdefault("validation", {}).setdefault(metric_name, []).append(metric_value)
        for metric_name, metric_value in test_metrics.items():
            metrics.setdefault("test", {}).setdefault(metric_name, []).append(metric_value)

        extractor(predictions=test_predictions, vocabulary=collator.vocabulary, save_path=save_path, seed=seed)
        model.flush_predictions()
        model.disable_storing_predictions()

    _summarize_and_save_metrics(metrics, selected_seeds, save_path)


def _resolve_run_config(config: ReSRConfig, args) -> dict:
    resolved = {
        "teacher_alignment_coefficient": _arg_or_config(args, config, "teacher_alignment_coefficient", float),
        "teacher_alignment_mode": _arg_or_config(args, config, "teacher_alignment_mode", str),
        "teacher_alignment_schedule": _arg_or_config(args, config, "teacher_alignment_schedule", str),
        "teacher_alignment_warmup_epochs": _arg_or_config(args, config, "teacher_alignment_warmup_epochs", int),
        "teacher_alignment_confidence_threshold": _arg_or_config(
            args, config, "teacher_alignment_confidence_threshold", float
        ),
        "teacher_alignment_require_correct": _arg_or_config(
            args, config, "teacher_alignment_require_correct", bool
        ),
        "model_selection_rate_weight": _arg_or_config(args, config, "model_selection_rate_weight", float),
        "model_selection_frag_weight": _arg_or_config(args, config, "model_selection_frag_weight", float),
        "model_selection_min_f1": _arg_or_config(args, config, "model_selection_min_f1", float),
        "model_selection_min_rate": _arg_or_config(args, config, "model_selection_min_rate", float),
        "model_selection_clf_penalty": _arg_or_config(args, config, "model_selection_clf_penalty", float),
        "early_stopping_patience": _arg_or_config(args, config, "early_stopping_patience", int),
        "probe_train_batches": int(getattr(config, "probe_train_batches", 10)),
        "probe_train_epochs": int(getattr(config, "probe_train_epochs", 1)),
        "probe_lr": float(getattr(config, "probe_lr", 1e-3)),
        "probe_init_from_online": _arg_or_config(args, config, "probe_init_from_online", bool),
        "probe_calibration_coefficient": _arg_or_config(args, config, "probe_calibration_coefficient", float),
        "probe_calibration_temperature": _arg_or_config(args, config, "probe_calibration_temperature", float),
        "probe_calibration_warmup_epochs": _arg_or_config(args, config, "probe_calibration_warmup_epochs", int),
        "probe_calibration_ramp_epochs": _arg_or_config(args, config, "probe_calibration_ramp_epochs", int),
        "probe_calibration_min_gain": _arg_or_config(args, config, "probe_calibration_min_gain", float),
        "probe_gap_threshold": float(getattr(config, "probe_gap_threshold", 0.0)),
        "predictor_gap_threshold": float(getattr(config, "predictor_gap_threshold", 0.0)),
        "gap_ema_decay": float(getattr(config, "gap_ema_decay", 0.0)),
        "use_generator_scheduler_guidance": bool(config.use_generator_scheduler_guidance),
        "use_predictor_scheduler_guidance": bool(config.use_predictor_scheduler_guidance),
    }
    variant_override_names = [
        "teacher_alignment_coefficient",
        "teacher_alignment_mode",
        "teacher_alignment_schedule",
        "teacher_alignment_warmup_epochs",
        "teacher_alignment_confidence_threshold",
        "teacher_alignment_require_correct",
        "probe_calibration_coefficient",
        "probe_calibration_temperature",
        "probe_calibration_warmup_epochs",
        "probe_calibration_ramp_epochs",
        "probe_calibration_min_gain",
        "model_selection_rate_weight",
        "model_selection_frag_weight",
        "model_selection_min_f1",
        "model_selection_min_rate",
        "model_selection_clf_penalty",
        "early_stopping_patience",
    ]
    resolved["has_variant_overrides"] = any(getattr(args, name) is not None for name in variant_override_names)

    if any(
        getattr(args, name) is not None
        for name in [
            "model_selection_rate_weight",
            "model_selection_frag_weight",
            "model_selection_min_f1",
            "model_selection_min_rate",
            "model_selection_clf_penalty",
        ]
    ):
        resolved["selection_variant_tag"] = (
            f"select_r{_format_select_tag(resolved['model_selection_rate_weight'])}"
            f"_f{_format_select_tag(resolved['model_selection_frag_weight'])}"
            f"_m{_format_select_tag(resolved['model_selection_min_f1'])}"
            f"_mr{_format_select_tag(resolved['model_selection_min_rate'])}"
            f"_p{_format_select_tag(resolved['model_selection_clf_penalty'])}"
        )
    else:
        resolved["selection_variant_tag"] = None
    return resolved


def _arg_or_config(args, config, name: str, caster):
    value = getattr(args, name)
    if value is None:
        value = getattr(config, name)
    return caster(value)


def _format_select_tag(value: float) -> str:
    normalized = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if normalized == "":
        normalized = "0"
    return normalized.replace("-", "m").replace(".", "p")


def _make_save_path(dataset_root: Path, ablation: str, resolved: dict) -> Path:
    if not resolved["has_variant_overrides"]:
        return get_resr_save_path(dataset_root, ablation)

    return get_resr_variant_save_path(
        dataset_root=dataset_root,
        ablation=ablation,
        teacher_alignment_coefficient=resolved["teacher_alignment_coefficient"],
        teacher_alignment_mode=resolved["teacher_alignment_mode"],
        teacher_alignment_schedule=resolved["teacher_alignment_schedule"],
        teacher_alignment_warmup_epochs=resolved["teacher_alignment_warmup_epochs"],
        teacher_alignment_confidence_threshold=resolved["teacher_alignment_confidence_threshold"],
        teacher_alignment_require_correct=resolved["teacher_alignment_require_correct"],
        selection_variant_tag=resolved["selection_variant_tag"],
    )


def _build_data(dataset: str, config: ReSRConfig):
    data_dir = BASELINES_ROOT.joinpath("data")
    if dataset == "hatexplain":
        loader = HatexplainLoader(data_dir=data_dir)
        collator = GloVeEmbedderCollator(
            name=config.embedding_name,
            dim=config.embedding_dim,
            use_pretrained_only=config.use_pretrained_only,
            cache_dir=BASELINES_ROOT.joinpath("embeddings"),
        )
        extractor = HighlightExtractor()
    else:
        loader = ToyLoader(data_dir=data_dir)
        collator = OneHotEmbedderCollator()
        extractor = HighlightExtractor(text_splitter=lambda text: list(text), text_merger=lambda tokens: "".join(tokens))

    train_df, val_df, test_df = loader.get_splits()
    collator.fit(df=train_df)
    train_data = _make_loader(train_df, config, collator, shuffle=True)
    val_data = _make_loader(val_df, config, collator, shuffle=False)
    test_data = _make_loader(test_df, config, collator, shuffle=False)
    return train_data, val_data, test_data, collator, extractor


def _make_loader(df, config: ReSRConfig, collator, *, shuffle: bool):
    dataset = HighlightDataset(
        texts=df.text.values,
        masks=df["mask"].values,
        labels=df.label.values,
        highlights=df.highlight.values,
        sample_ids=df.sample_id.values,
    )
    return DataLoader(dataset, shuffle=shuffle, batch_size=config.batch_size, collate_fn=collator)


def _build_vrsr_hparams(config: ReSRConfig, resolved: dict) -> VRSRHyperparams:
    return VRSRHyperparams(
        r_star=config.r_star,
        epsilon=config.epsilon,
        alpha=config.alpha,
        beta=config.beta,
        gamma=config.gamma,
        delta=config.delta,
        eta=config.eta,
        mu=config.mu,
        nu=config.nu,
        q=config.q,
        warmup_epochs=config.warmup_epochs,
        inherit_gap_threshold=config.inherit_gap_threshold,
        inherit_patience=config.inherit_patience,
        inherit_slices=config.inherit_slices,
        probe_gap_threshold=resolved["probe_gap_threshold"],
        predictor_gap_threshold=resolved["predictor_gap_threshold"],
        gap_ema_decay=resolved["gap_ema_decay"],
        collapse_min_rate=config.collapse_min_rate,
        collapse_max_rate=config.collapse_max_rate,
        recovery_slices=config.recovery_slices,
        use_generator_scheduler_guidance=config.use_generator_scheduler_guidance,
        use_predictor_scheduler_guidance=config.use_predictor_scheduler_guidance,
    )


def _build_resr_model(
    *,
    config: ReSRConfig,
    collator,
    vrsr_hparams: VRSRHyperparams,
    train_data,
    val_data,
    resolved: dict,
    ablation_model_overrides: dict,
):
    return ReSRHlModel(
        model=_build_base_model(config, collator),
        num_classes=config.num_classes,
        optimizer_class=config.optimizer_class,
        optimizer_kwargs=config.optimizer_kwargs,
        vrsr_hparams=vrsr_hparams,
        train_dataloader=train_data,
        val_dataloader=val_data,
        probe_train_batches=resolved["probe_train_batches"],
        probe_train_epochs=resolved["probe_train_epochs"],
        probe_lr=resolved["probe_lr"],
        probe_init_from_online=resolved["probe_init_from_online"],
        probe_calibration_coefficient=resolved["probe_calibration_coefficient"],
        probe_calibration_temperature=resolved["probe_calibration_temperature"],
        probe_calibration_warmup_epochs=resolved["probe_calibration_warmup_epochs"],
        probe_calibration_ramp_epochs=resolved["probe_calibration_ramp_epochs"],
        probe_calibration_min_gain=resolved["probe_calibration_min_gain"],
        ref_train_batches=config.ref_train_batches,
        ref_train_epochs=config.ref_train_epochs,
        ref_lr=config.ref_lr,
        add_sparsity_loss=config.add_sparsity_loss,
        sparsity_level=config.sparsity_level,
        sparsity_coefficient=config.sparsity_coefficient,
        add_continuity_loss=config.add_continuity_loss,
        continuity_coefficient=config.continuity_coefficient,
        drift_coefficient=config.drift_coefficient,
        manual_gradient_clip_val=config.manual_gradient_clip_val,
        classification_coefficient=config.classification_coefficient,
        model_selection_rate_weight=resolved["model_selection_rate_weight"],
        model_selection_frag_weight=resolved["model_selection_frag_weight"],
        model_selection_min_f1=resolved["model_selection_min_f1"],
        model_selection_min_rate=resolved["model_selection_min_rate"],
        model_selection_clf_penalty=resolved["model_selection_clf_penalty"],
        teacher_alignment_coefficient=resolved["teacher_alignment_coefficient"],
        teacher_alignment_mode=resolved["teacher_alignment_mode"],
        teacher_alignment_schedule=resolved["teacher_alignment_schedule"],
        teacher_alignment_warmup_epochs=resolved["teacher_alignment_warmup_epochs"],
        teacher_alignment_confidence_threshold=resolved["teacher_alignment_confidence_threshold"],
        teacher_alignment_require_correct=resolved["teacher_alignment_require_correct"],
        **_metrics(config.num_classes),
        **ablation_model_overrides,
    )


def _load_resr_model(
    *,
    ckpt_filepath: Path,
    config: ReSRConfig,
    collator,
    vrsr_hparams: VRSRHyperparams,
    resolved: dict,
    ablation_model_overrides: dict,
):
    return ReSRHlModel.load_from_checkpoint(
        checkpoint_path=ckpt_filepath,
        strict=False,
        model=_build_base_model(config, collator),
        num_classes=config.num_classes,
        optimizer_class=config.optimizer_class,
        optimizer_kwargs=config.optimizer_kwargs,
        vrsr_hparams=vrsr_hparams,
        probe_train_batches=resolved["probe_train_batches"],
        probe_train_epochs=resolved["probe_train_epochs"],
        probe_lr=resolved["probe_lr"],
        probe_init_from_online=resolved["probe_init_from_online"],
        probe_calibration_coefficient=resolved["probe_calibration_coefficient"],
        probe_calibration_temperature=resolved["probe_calibration_temperature"],
        probe_calibration_warmup_epochs=resolved["probe_calibration_warmup_epochs"],
        probe_calibration_ramp_epochs=resolved["probe_calibration_ramp_epochs"],
        probe_calibration_min_gain=resolved["probe_calibration_min_gain"],
        manual_gradient_clip_val=config.manual_gradient_clip_val,
        model_selection_rate_weight=resolved["model_selection_rate_weight"],
        model_selection_frag_weight=resolved["model_selection_frag_weight"],
        model_selection_min_f1=resolved["model_selection_min_f1"],
        model_selection_min_rate=resolved["model_selection_min_rate"],
        model_selection_clf_penalty=resolved["model_selection_clf_penalty"],
        teacher_alignment_coefficient=resolved["teacher_alignment_coefficient"],
        teacher_alignment_mode=resolved["teacher_alignment_mode"],
        teacher_alignment_schedule=resolved["teacher_alignment_schedule"],
        teacher_alignment_warmup_epochs=resolved["teacher_alignment_warmup_epochs"],
        teacher_alignment_confidence_threshold=resolved["teacher_alignment_confidence_threshold"],
        teacher_alignment_require_correct=resolved["teacher_alignment_require_correct"],
        **_metrics(config.num_classes),
        **ablation_model_overrides,
    )


def _build_base_model(config: ReSRConfig, collator) -> MCD:
    return MCD(
        vocab_size=collator.vocab_size,
        embedding_dim=config.embedding_dim,
        hidden_size=config.hidden_size,
        classification_head=config.classification_head,
        selection_head=config.selection_head,
        dropout_rate=config.dropout_rate,
        embedding_matrix=collator.embedding_matrix,
        temperature=config.temperature,
        freeze_embeddings=config.freeze_embeddings,
    )


def _metrics(num_classes: int) -> dict:
    return {
        "val_classification_metrics": MetricCollection(
            {"f1": F1Score(task="multiclass", average="macro", num_classes=num_classes)}
        ),
        "test_classification_metrics": MetricCollection(
            {"f1": F1Score(task="multiclass", average="macro", num_classes=num_classes)}
        ),
        "val_highlight_metrics": MetricCollection(
            {
                "hl_pos_f1": BinaryHighlightF1Score(pos_label=1),
                "hl_rate": SelectionRate(),
                "hl_size": SelectionSize(),
            }
        ),
        "test_highlight_metrics": MetricCollection(
            {
                "hl_pos_f1": BinaryHighlightF1Score(pos_label=1),
                "hl_rate": SelectionRate(),
                "hl_size": SelectionSize(),
            }
        ),
    }


def _metadata_kwargs(resolved: dict) -> dict:
    return {
        "teacher_alignment_coefficient": resolved["teacher_alignment_coefficient"],
        "teacher_alignment_mode": resolved["teacher_alignment_mode"],
        "teacher_alignment_schedule": resolved["teacher_alignment_schedule"],
        "teacher_alignment_warmup_epochs": resolved["teacher_alignment_warmup_epochs"],
        "teacher_alignment_confidence_threshold": resolved["teacher_alignment_confidence_threshold"],
        "teacher_alignment_require_correct": resolved["teacher_alignment_require_correct"],
        "use_generator_scheduler_guidance": resolved["use_generator_scheduler_guidance"],
        "use_predictor_scheduler_guidance": resolved["use_predictor_scheduler_guidance"],
        "probe_gap_threshold": resolved["probe_gap_threshold"],
        "predictor_gap_threshold": resolved["predictor_gap_threshold"],
        "gap_ema_decay": resolved["gap_ema_decay"],
        "probe_calibration_coefficient": resolved["probe_calibration_coefficient"],
        "probe_calibration_temperature": resolved["probe_calibration_temperature"],
        "probe_calibration_warmup_epochs": resolved["probe_calibration_warmup_epochs"],
        "probe_calibration_ramp_epochs": resolved["probe_calibration_ramp_epochs"],
        "probe_calibration_min_gain": resolved["probe_calibration_min_gain"],
        "probe_init_from_online": resolved["probe_init_from_online"],
        "model_selection_rate_weight": resolved["model_selection_rate_weight"],
        "model_selection_frag_weight": resolved["model_selection_frag_weight"],
        "model_selection_min_f1": resolved["model_selection_min_f1"],
        "model_selection_min_rate": resolved["model_selection_min_rate"],
        "model_selection_clf_penalty": resolved["model_selection_clf_penalty"],
        "early_stopping_patience": resolved["early_stopping_patience"],
    }


def _log_run_config(resolved: dict) -> None:
    if resolved["teacher_alignment_coefficient"] > 0.0:
        logging.info(
            "Token-level teacher alignment enabled with coefficient=%.4f (mode=%s)",
            resolved["teacher_alignment_coefficient"],
            resolved["teacher_alignment_mode"],
        )
        if resolved["teacher_alignment_schedule"] != "constant":
            logging.info(
                "Teacher alignment schedule=%s with warmup_epochs=%d",
                resolved["teacher_alignment_schedule"],
                resolved["teacher_alignment_warmup_epochs"],
            )
        if resolved["teacher_alignment_confidence_threshold"] > 0.0 or resolved["teacher_alignment_require_correct"]:
            logging.info(
                "Teacher alignment gate: confidence_threshold=%.4f, require_correct=%s",
                resolved["teacher_alignment_confidence_threshold"],
                resolved["teacher_alignment_require_correct"],
            )
    logging.info(
        "Probe fit config: batches=%d, epochs=%d, lr=%.4g",
        resolved["probe_train_batches"],
        resolved["probe_train_epochs"],
        resolved["probe_lr"],
    )
    logging.info(
        "Selection config: rate_weight=%.4f, frag_weight=%.4f, min_f1=%.4f, min_rate=%.4f, clf_penalty=%.4f",
        resolved["model_selection_rate_weight"],
        resolved["model_selection_frag_weight"],
        resolved["model_selection_min_f1"],
        resolved["model_selection_min_rate"],
        resolved["model_selection_clf_penalty"],
    )
    logging.info(
        "Scheduler guidance: generator=%s, predictor=%s",
        resolved["use_generator_scheduler_guidance"],
        resolved["use_predictor_scheduler_guidance"],
    )
    logging.info(
        "Scheduler gap filter: probe_threshold=%.4f, predictor_threshold=%.4f, ema_decay=%.4f",
        resolved["probe_gap_threshold"],
        resolved["predictor_gap_threshold"],
        resolved["gap_ema_decay"],
    )
    logging.info(
        "Probe calibration: coefficient=%.4f, temperature=%.4f, warmup=%d, ramp=%d, min_gain=%.4f, init_from_online=%s",
        resolved["probe_calibration_coefficient"],
        resolved["probe_calibration_temperature"],
        resolved["probe_calibration_warmup_epochs"],
        resolved["probe_calibration_ramp_epochs"],
        resolved["probe_calibration_min_gain"],
        resolved["probe_init_from_online"],
    )
    logging.info("Early stopping patience=%d", resolved["early_stopping_patience"])


def _summarize_and_save_metrics(metrics: dict, selected_seeds, save_path: Path) -> None:
    for split_name in ["validation", "test"]:
        metric_names = list(metrics[split_name].keys())
        for metric_name in metric_names:
            metric_values = np.array(metrics[split_name][metric_name]).reshape(len(selected_seeds), -1)
            per_seed_avg = metric_values.mean(axis=-1)
            per_seed_std = metric_values.std(axis=-1)
            avg = per_seed_avg.mean(axis=-1)
            std = per_seed_avg.std(axis=-1)
            metrics[split_name][f"per_seed_avg_{metric_name}"] = (per_seed_avg, per_seed_std)
            metrics[split_name][f"avg_{metric_name}"] = (avg, std)
    logging.info(metrics)
    np.save(save_path.joinpath("metrics.npy").as_posix(), metrics)


def _list_checkpoints(seed_ckpt_path: Path):
    return sorted(seed_ckpt_path.glob("*.ckpt"), key=lambda path: path.stat().st_mtime, reverse=True)





