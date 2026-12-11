import argparse
import json
import re
import unicodedata
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import csv

ROOT = Path(__file__).resolve().parent
RAW_FEATURES = (
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
)
TEXT_FEATURES = (
    "query_words",
    "title_words",
    "query_length",
    "title_length",
    "exact_matches",
    "query_exact_coverage",
    "title_exact_coverage",
    "prefix_matches",
    "query_prefix_coverage",
    "title_prefix_coverage",
    "substring_coverage",
    "bigram_coverage",
    "char_trigram_coverage",
    "char_trigram_cosine",
    "exact_query_in_title",
    "exact_title_in_query",
    "number_coverage",
    "title_extra_numbers",
    "latin_coverage",
    "title_has_hidden",
)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
LATIN = re.compile(r"[a-z]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(frozen=True, slots=True)
class ParsedText:
    normalized: str
    word_count: int
    words: frozenset[str]
    prefixes: frozenset[str]
    numbers: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    trigrams: frozenset[str]


@lru_cache(maxsize=25000)
def parse_text(text: str) -> ParsedText:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    tokens = TOKEN.findall(folded)
    normalized = " ".join(tokens)
    words = frozenset(tokens)
    return ParsedText(
        normalized=normalized,
        word_count=len(tokens),
        words=words,
        prefixes=frozenset(
            word[:4]
            if len(word) >= 5 and word.isalpha() and not word.isascii()
            else word
            for word in words
        ),
        numbers=frozenset(NUMBER.findall(text)),
        bigrams=frozenset(pairwise(tokens)),
        trigrams=frozenset(normalized[i : i + 3] for i in range(len(normalized) - 2)),
    )


def fraction(matches: int, total: int, default: float = 0.0) -> float:
    return matches / total if total else default


def text_features(
    frame: pd.DataFrame, starts: np.ndarray, sizes: np.ndarray
) -> pd.DataFrame:
    result = np.empty((len(frame), len(TEXT_FEATURES)), dtype=np.float32)
    titles = frame.title.fillna("").to_numpy()
    queries = frame["query"].fillna("").to_numpy()
    for start, size in zip(starts, sizes):
        query = parse_text(queries[start])
        latin_words = {word for word in query.words if LATIN.search(word)}
        query_phrase = f" {query.normalized} "

        for row in range(start, start + size):
            raw_title = titles[row]
            title = parse_text(raw_title)
            title_phrase = f" {title.normalized} "
            shared_words = len(query.words & title.words)
            shared_prefixes = len(query.prefixes & title.prefixes)
            shared_trigrams = len(query.trigrams & title.trigrams)
            trigram_scale = max(len(query.trigrams) * len(title.trigrams), 1) ** 0.5

            result[row] = (
                query.word_count,
                title.word_count,
                len(query.normalized),
                len(title.normalized),
                shared_words,
                fraction(shared_words, len(query.words)),
                fraction(shared_words, len(title.words)),
                shared_prefixes,
                fraction(shared_prefixes, len(query.prefixes)),
                fraction(shared_prefixes, len(title.prefixes)),
                fraction(
                    sum(word in title.normalized for word in query.words),
                    len(query.words),
                ),
                fraction(len(query.bigrams & title.bigrams), len(query.bigrams)),
                fraction(shared_trigrams, len(query.trigrams)),
                shared_trigrams / trigram_scale,
                bool(query.normalized) and query_phrase in title_phrase,
                bool(title.normalized) and title_phrase in query_phrase,
                fraction(
                    len(query.numbers & title.numbers),
                    len(query.numbers),
                    default=np.nan,
                ),
                len(title.numbers - query.numbers),
                fraction(
                    len(latin_words & title.words), len(latin_words), default=np.nan
                ),
                "[скрыто]" in raw_title,
            )
    return pd.DataFrame(result, columns=TEXT_FEATURES)


def read_search_batches(path: Path, *, labeled: bool) -> Iterator[pd.DataFrame]:
    column_types = dict.fromkeys(RAW_FEATURES, pa.float32())
    column_types.update(
        search_id=pa.string(),
        item_id=pa.string(),
        day=pa.int8(),
        query=pa.string(),
        title=pa.string(),
    )
    if labeled:
        column_types["target"] = pa.int8()

    with csv.open_csv(
        path,
        read_options=csv.ReadOptions(block_size=8 * 1024**2),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(
            include_columns=list(column_types),
            column_types=column_types,
            strings_can_be_null=True,
        ),
    ) as reader:
        remainder = None
        for batch in reader:
            frame = batch.to_pandas()
            if remainder is not None:
                frame = pd.concat([remainder, frame], ignore_index=True)
            if frame.search_id.isna().any():
                raise ValueError
            search_ids = frame.search_id.to_numpy()
            boundaries = np.flatnonzero(search_ids[1:] != search_ids[:-1])
            if boundaries.size:
                split = boundaries[-1] + 1
                yield frame.iloc[:split]
                frame = frame.iloc[split:]
            remainder = frame
        if remainder is not None and not remainder.empty:
            yield remainder


def add_search_statistics(features: pd.DataFrame, search: np.ndarray) -> pd.DataFrame:
    groups = features.groupby(search, sort=False)
    pctr = groups.pctr
    pctr_mean = pctr.transform("mean")
    pctr_max = pctr.transform("max")
    stats = {
        "pctr_mean": pctr_mean,
        "pctr_max": pctr_max,
        "pctr_std": pctr.transform("std"),
        "pctr_delta": features.pctr - pctr_mean,
        "pctr_relative_max": features.pctr / pctr_max.where(pctr_max != 0),
        "pctr_rank": pctr.rank(ascending=False, pct=True),
    }

    for column in ("log_price", "log_age"):
        group = groups[column]
        median = group.transform("median")
        stats[f"{column}_median"] = median
        stats[f"{column}_delta_median"] = features[column] - median
        if column == "log_price":
            stats["log_price_std"] = group.transform("std")
        stats[f"{column}_rank"] = group.rank(ascending=False, pct=True)

    for column in ("query_prefix_coverage", "char_trigram_cosine"):
        group = groups[column]
        mean = group.transform("mean")
        stats[f"{column}_mean"] = mean
        stats[f"{column}_max"] = group.transform("max")
        stats[f"{column}_delta"] = features[column] - mean
        stats[f"{column}_rank"] = group.rank(ascending=False, pct=True)

    stats["title_words_mean"] = groups.title_words.transform("mean")
    stats["title_words_delta"] = features.title_words - stats["title_words_mean"]
    return features.assign(**stats)


def make_features(
    frame: pd.DataFrame, starts: np.ndarray, sizes: np.ndarray
) -> pd.DataFrame:
    search = np.repeat(np.arange(len(starts), dtype=np.int32), sizes)
    raw = frame[list(RAW_FEATURES)].reset_index(drop=True).astype(np.float32)
    features = pd.concat([raw, text_features(frame, starts, sizes)], axis=1)
    price = features.price
    age = features.item_age_days
    by_location = features.groupby([search, "location_id"], dropna=False, sort=False)
    by_title = features.groupby(
        [search, frame.title.to_numpy()], dropna=False, sort=False
    )
    features = features.assign(
        search_size=sizes[search],
        log_price=np.log1p(price.where(price >= 0)),
        log_age=np.log1p(age.where(age >= 0)),
        location_count=by_location.pctr.transform("size"),
        locations_in_search=features.groupby(search, sort=False).location_id.transform(
            "nunique"
        ),
        local_pctr_mean=by_location.pctr.transform("mean"),
        local_pctr_rank=by_location.pctr.rank(ascending=False, pct=True),
        duplicate_title_count=by_title.pctr.transform("size"),
    )
    return add_search_statistics(features, search)


def search_layout(
    frame: pd.DataFrame, previous_search: str
) -> tuple[np.ndarray, np.ndarray]:
    # Lexical item order lets stable score sorting resolve ties as Stepik does.
    if frame[["search_id", "item_id", "day"]].isna().any().any():
        raise ValueError
    if frame[["search_id", "item_id"]].eq("").any().any():
        raise ValueError
    searches = frame.search_id.to_numpy()
    items = frame.item_id.to_numpy()
    days = frame.day.to_numpy()
    if searches[0] <= previous_search or np.any(searches[1:] < searches[:-1]):
        raise ValueError
    same_search = searches[1:] == searches[:-1]
    if np.any(same_search & ((items[1:] <= items[:-1]) | (days[1:] != days[:-1]))):
        raise ValueError

    boundaries = np.r_[0, np.flatnonzero(~same_search) + 1, len(frame)]
    return boundaries[:-1], np.diff(boundaries)


def write_feature_cache(path: Path, directory: Path, split: str) -> None:
    labeled = split == "train"
    names: list[str] | None = None
    previous_search = ""
    group_batches = []
    target_file = directory / f"{split}_target.bin"
    targets = target_file.open("wb") if labeled else nullcontext()
    with (
        targets as label_stream,
        (directory / f"{split}_features.bin").open("wb") as matrix,
    ):
        for frame in read_search_batches(path, labeled=labeled):
            starts, sizes = search_layout(frame, previous_search)
            features = make_features(frame, starts, sizes)
            if names is None:
                names = features.columns.tolist()
            features.to_numpy(dtype="<f4").tofile(matrix)
            if label_stream is not None:
                if not frame.target.isin([0, 1, 3]).all():
                    raise ValueError
                frame.target.to_numpy(dtype=np.uint8).tofile(label_stream)

            search_days = frame.day.to_numpy()[starts]
            group_batches.append(np.column_stack([sizes, search_days]).astype(np.int32))
            previous_search = frame.search_id.iat[-1]

    if names is None:
        raise ValueError
    groups = np.concatenate(group_batches)
    rows = int(groups[:, 0].sum())
    np.save(directory / f"{split}_groups.npy", groups)
    (directory / f"{split}_metadata.json").write_text(
        json.dumps(
            {"rows": rows, "features": names, "searches": len(groups)}, indent=2
        ),
        encoding="utf-8",
    )
    print(
        f"{split}: {rows:,} rows, {len(groups):,} searches, {len(names)} features",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    splits = ("train", "test") if args.split == "both" else (args.split,)
    for split in splits:
        with TemporaryDirectory(dir=args.cache) as staging:
            directory = Path(staging)
            write_feature_cache(args.root / f"{split}.csv.gz", directory, split)
            for artifact in sorted(
                directory.iterdir(), key=lambda path: path.suffix == ".json"
            ):
                artifact.replace(args.cache / artifact.name)


if __name__ == "__main__":
    main()
