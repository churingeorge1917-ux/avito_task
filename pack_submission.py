import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import pandas as pd

CANDIDATE_KEY = ["search_id", "item_id"]
HEADER = "BOOTCAMP-TOP10-1"
CUTOFF = 10


def position_dtype(largest_search: int) -> str:
    if largest_search <= 256:
        return "u1"
    if largest_search <= 65536:
        return "<u2"
    return "<u4"


def encode_submission(test_id: str, indices: bytes) -> str:
    encoded = base64.b64encode(zlib.compress(indices, level=9)).decode("ascii")
    return f"{HEADER}\n{test_id}\n{encoded}\n"


def test_print(candidates: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    keys = candidates[CANDIDATE_KEY]
    for search_id, item_id in keys.itertuples(index=False, name=None):
        pair = f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}"
        digest.update(pair.encode())
    return digest.hexdigest()


def pack_submission(candidates: pd.DataFrame) -> str:
    candidates = candidates.sort_values(CANDIDATE_KEY)
    searches = candidates.groupby("search_id", sort=False)
    dtype = position_dtype(searches.size().max())
    candidates["item_position"] = searches.cumcount()
    test_id = test_fingerprint(candidates)

    ranked = candidates.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    top = ranked.groupby("search_id", sort=False).head(CUTOFF)
    indices = top["item_position"].to_numpy(dtype=dtype)
    return encode_submission(test_id, indices.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="топ-10"
    )
    parser.add_argument("submission", type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    key_types = dict.fromkeys(CANDIDATE_KEY, "string")
    try:
        keys = pd.read_csv(
            args.candidates, usecols=CANDIDATE_KEY, dtype=key_types, keep_default_na=False
        )
        predictions = pd.read_csv(
            args.submission,
            usecols=[*CANDIDATE_KEY, "score"],
            dtype={**key_types, "score": float},
            keep_default_na=False,
            float_precision="round_trip",
        )
        if not predictions[CANDIDATE_KEY].equals(keys[CANDIDATE_KEY]):
            raise ValueError("Search_id и item_id должны совпадать с test")
        compact = pack_submission(predictions)
        with args.output.open("x", encoding="ascii") as output:
            output.write(compact)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Ошибка упаковки: {error}\n")


if __name__ == "__main__":
    main()
