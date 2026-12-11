import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from features import ROOT
from ranking import NDCGAt10, search_starts, standardize_scores

TUNING_DAY = 3
HOLDOUT_DAY = 4
BOOSTING_ROUNDS = (40, 80, 140, 220)
PREDICTION_BATCH_SIZE = 100_000
KEYS = ["search_id", "item_id"]
SUBMISSION_COLUMNS = [*KEYS, "score"]

TREE_PARAMETERS = {
    "metric": "None",
    "verbosity": -1,
    "seed": 2026,
    "force_col_wise": True,
    "deterministic": True,
    "histogram_pool_size": 96,
    "learning_rate": 0.06,
    "num_leaves": 31,
    "max_depth": 7,
    "max_bin": 127,
    "min_data_in_leaf": 180,
    "min_data_in_bin": 15,
    "feature_fraction": 0.9,
    "lambda_l2": 5,
    "cat_smooth": 35,
    "cat_l2": 15,
}
OBJECTIVES = {
    "ranker": {
        "objective": "lambdarank",
        "label_gain": [0, 1, 2, 3],
        "lambdarank_truncation_level": 13,
    },
    "classifier": {"objective": "binary"},
}


@dataclass(frozen=True)
class SearchData:
    features: np.ndarray
    feature_names: list[str]
    group_sizes: np.ndarray
    days: np.ndarray
    targets: np.ndarray | None = None

    @property
    def pctr(self) -> np.ndarray:
        return self.features[:, self.feature_names.index("pctr")]

    def select(self, mask: np.ndarray) -> "SearchData":
        rows = np.repeat(mask, self.group_sizes)
        return SearchData(
            self.features[rows],
            self.feature_names,
            self.group_sizes[mask],
            self.days[mask],
            self.targets[rows] if self.targets is not None else None,
        )


@dataclass(frozen=True)
class Ensemble:
    models: dict[str, tuple[int, float]]
    pctr_weight: float


def load_data(cache: Path, split: str) -> SearchData:
    metadata = json.loads(
        (cache / f"{split}_metadata.json").read_text(encoding="utf-8")
    )
    names = metadata["features"]
    features = np.memmap(
        cache / f"{split}_features.bin",
        mode="r",
        dtype="<f4",
        shape=(metadata["rows"], len(names)),
    )
    sizes, days = np.load(cache / f"{split}_groups.npy").T
    if len(sizes) != metadata["searches"] or sizes.sum() != len(features):
        raise ValueError

    targets = None
    if split == "train":
        targets = np.fromfile(cache / "train_target.bin", dtype=np.uint8)
        if len(targets) != len(features):
            raise ValueError
    return SearchData(features, names, sizes, days, targets)


def train_model(
    variant: str, data: SearchData, rounds: int, threads: int
) -> lgb.Booster:
    labels = data.targets
    if labels is None:
        raise ValueError

    weights = None
    if variant == "classifier":
        ideal = NDCGAt10(labels, data.group_sizes).ideal_dcg
        weights = np.maximum(labels, 1) / np.repeat(ideal, data.group_sizes)
        weights /= weights.mean()
        labels = (labels > 0).astype(np.uint8)

    dataset = lgb.Dataset(
        np.ascontiguousarray(data.features),
        label=labels,
        group=data.group_sizes,
        weight=weights,
        feature_name=data.feature_names,
        categorical_feature=["category", "location_id"],
    )
    parameters = {**TREE_PARAMETERS, **OBJECTIVES[variant], "num_threads": threads}
    start = perf_counter()
    model = lgb.train(
        parameters, dataset, num_boost_round=rounds, keep_training_booster=True
    )
    model.free_dataset()
    print(f"{variant}: {rounds} rounds in {perf_counter() - start:.1f} s", flush=True)
    return model


def raw_scores(
    model: lgb.Booster, features: np.ndarray, rounds: int, threads: int
) -> np.ndarray:
    scores = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(features), PREDICTION_BATCH_SIZE):
        stop = start + PREDICTION_BATCH_SIZE
        scores[start:stop] = model.predict(
            features[start:stop],
            num_iteration=rounds,
            raw_score=True,
            num_threads=threads,
        )
    if not np.isfinite(scores).all():
        raise ValueError
    return scores


def candidate_ensembles(variants: list[str]) -> Iterator[Ensemble]:
    single_model_grid = product(variants, BOOSTING_ROUNDS, (0.0, 0.10, 0.25, 0.50))
    for variant, rounds, pctr_weight in single_model_grid:
        yield Ensemble({variant: (rounds, 1 - pctr_weight)}, pctr_weight)

    if set(variants) != OBJECTIVES.keys():
        return

    combined_grid = product(
        BOOSTING_ROUNDS, BOOSTING_ROUNDS, (0.25, 0.50, 0.75), (0.0, 0.10, 0.25)
    )
    for ranker_rounds, classifier_rounds, ranker_share, pctr_weight in combined_grid:
        model_weight = 1 - pctr_weight
        yield Ensemble(
            {
                "ranker": (ranker_rounds, model_weight * ranker_share),
                "classifier": (classifier_rounds, model_weight * (1 - ranker_share)),
            },
            pctr_weight,
        )


def tune(
    training: SearchData,
    validation: SearchData,
    threads: int,
    variants: list[str],
) -> tuple[Ensemble, dict]:
    metric = NDCGAt10(validation.targets, validation.group_sizes)
    predictions = {}
    individual_metrics = {}
    variants = list(dict.fromkeys(variants))
    for variant in variants:
        model = train_model(variant, training, max(BOOSTING_ROUNDS), threads)
        model_metrics = {}
        for rounds in BOOSTING_ROUNDS:
            scores = raw_scores(model, validation.features, rounds, threads)
            model_metrics[rounds] = metric(scores)
            predictions[variant, rounds] = standardize_scores(
                scores, validation.group_sizes
            )
        del model
        individual_metrics[variant] = model_metrics
        print(f"day {TUNING_DAY} {variant}: {model_metrics}", flush=True)

    pctr = validation.pctr
    baseline = metric(pctr)
    standardized_pctr = standardize_scores(pctr, validation.group_sizes)
    best_ensemble = Ensemble({}, 1.0)
    best_score = baseline
    for candidate in candidate_ensembles(variants):
        model_scores = sum(
            weight * predictions[variant, rounds]
            for variant, (rounds, weight) in candidate.models.items()
        )
        score = metric(model_scores + candidate.pctr_weight * standardized_pctr)
        if score > best_score:
            best_ensemble, best_score = candidate, score

    report = {
        "pctr": baseline,
        "selected": best_score,
        "action_searches": int(metric.has_action.sum()),
        "individual_models": individual_metrics,
    }
    print(
        f"day {TUNING_DAY}: pctr={baseline:.8f}, selected={best_score:.8f}", flush=True
    )
    return best_ensemble, report


def predict_ensemble(
    training: SearchData,
    candidates: SearchData,
    ensemble: Ensemble,
    threads: int,
    model_dir: Path | None = None,
) -> np.ndarray:
    if training.feature_names != candidates.feature_names:
        raise ValueError

    scores = ensemble.pctr_weight * standardize_scores(
        candidates.pctr, candidates.group_sizes
    )
    for variant, (rounds, weight) in ensemble.models.items():
        model = train_model(variant, training, rounds, threads)
        raw = raw_scores(model, candidates.features, rounds, threads)
        scores += weight * standardize_scores(raw, candidates.group_sizes)
        if model_dir is not None:
            (model_dir / f"{variant}.txt").write_text(
                model.model_to_string(importance_type="gain"),
                encoding="utf-8",
                newline="\n",
            )
        del model
    return scores


def evaluate_holdout(
    training: SearchData,
    holdout: SearchData,
    ensemble: Ensemble,
    threads: int,
    cache: Path,
) -> dict:
    scores = predict_ensemble(training, holdout, ensemble, threads)
    metric = NDCGAt10(holdout.targets, holdout.group_sizes)
    baseline = metric.per_search(holdout.pctr)
    selected = metric.per_search(scores)
    np.save(cache / "day4_scores.npy", scores)
    report = {
        "pctr": float(baseline.mean()),
        "selected": float(selected.mean()),
        "delta": float((selected - baseline).mean()),
        "searches": len(holdout.group_sizes),
        "action_searches": int(metric.has_action.sum()),
    }
    return report


def write_submission(root: Path, output: Path, scores: np.ndarray) -> None:
    if not np.isfinite(scores).all():
        raise ValueError

    csv_options = {
        "dtype": dict.fromkeys(KEYS, "string"),
        "keep_default_na": False,
        "chunksize": PREDICTION_BATCH_SIZE,
    }
    path = output / "submission.csv"
    offset = 0
    with TemporaryDirectory(dir=output) as directory:
        temporary_path = Path(directory) / path.name
        with (
            temporary_path.open("w", encoding="utf-8", newline="") as stream,
            pd.read_csv(root / "sample_submission.csv", **csv_options) as template,
            pd.read_csv(
                root / "test.csv.gz", usecols=KEYS, **csv_options
            ) as candidates,
        ):
            for sample, test in zip(template, candidates, strict=True):
                if list(sample.columns) != SUBMISSION_COLUMNS or not sample[
                    KEYS
                ].equals(test[KEYS]):
                    raise ValueError
                end = offset + len(sample)
                sample["score"] = scores[offset:end]
                sample.to_csv(stream, index=False, header=offset == 0)
                offset = end

        if offset != len(scores):
            raise ValueError
        temporary_path.replace(path)
    print(f"{path.name}: {offset:,} scores", flush=True)


def save_json(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--variants", nargs="+", choices=list(OBJECTIVES), default=list(OBJECTIVES)
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train = load_data(args.cache, "train")
    days = train.days
    if set(days) != set(range(HOLDOUT_DAY + 1)):
        raise ValueError
    has_action = (
        np.maximum.reduceat(train.targets, search_starts(train.group_sizes)) > 0
    )

    ensemble, tuning = tune(
        train.select(has_action & (days < TUNING_DAY)),
        train.select(has_action & (days == TUNING_DAY)),
        args.threads,
        args.variants,
    )
    holdout = evaluate_holdout(
        train.select(has_action & (days < HOLDOUT_DAY)),
        train.select(days == HOLDOUT_DAY),
        ensemble,
        args.threads,
        args.cache,
    )
    save_json(args.output / "model_config.json", asdict(ensemble))
    save_json(args.output / "metrics.json", {"day_3": tuning, "day_4": holdout})

    test = load_data(args.cache, "test")
    model_dir = args.output / "model"
    model_dir.mkdir(exist_ok=True)
    scores = predict_ensemble(
        train.select(has_action), test, ensemble, args.threads, model_dir
    )
    write_submission(args.root, args.output, scores)


if __name__ == "__main__":
    main()
