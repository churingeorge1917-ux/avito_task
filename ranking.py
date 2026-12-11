import numpy as np

CUTOFF = 10
DISCOUNTS = 1.0 / np.log2(np.arange(2, CUTOFF + 2))


def search_starts(sizes: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(sizes[:-1])]


class NDCGAt10:
    def __init__(self, targets: np.ndarray, sizes: np.ndarray):
        positions = np.arange(sizes.max())
        self.valid = positions < sizes[:, None]
        self.indices = np.where(
            self.valid, search_starts(sizes)[:, None] + positions, 0
        )
        self.gains = np.where(self.valid, targets[self.indices], 0)

        self.discounts = DISCOUNTS[: positions.size]
        best_gains = np.sort(self.gains, axis=1)[:, -self.discounts.size :]
        self.ideal_dcg = best_gains[:, ::-1] @ self.discounts
        self.has_action = self.ideal_dcg > 0

    def per_search(self, scores: np.ndarray) -> np.ndarray:
        padded_scores = np.where(self.valid, scores[self.indices], -np.inf)
        # Stable sorting preserves the original item_id order when scores tie.
        order = np.argsort(-padded_scores, axis=1, kind="stable")
        top = order[:, : self.discounts.size]
        gains = np.take_along_axis(self.gains, top, axis=1)
        dcg = gains @ self.discounts
        return dcg[self.has_action] / self.ideal_dcg[self.has_action]

    def __call__(self, scores: np.ndarray) -> float:
        return float(self.per_search(scores).mean())


def standardize_scores(scores: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    starts = search_starts(sizes)
    scores = scores.astype(np.float64, copy=False)
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    variance = np.add.reduceat(centered**2, starts) / sizes
    scale = np.maximum(np.sqrt(variance), 1e-8)
    return centered / np.repeat(scale, sizes)
