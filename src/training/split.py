"""Train / validation split of the labelled drawings, by part group.

All the drawings of one part (same `part_ids`) go to the same side, so the
validation set never shows a part seen in training. Groups are taken in a
random (seeded) order until the validation set reaches the wanted fraction.
"""

import numpy as np

from training.dataset import group_key


def split_by_group(
    labels: dict[str, list[str]], fraction: float, seed: int
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Splits labels into train and validation, keeping part groups whole.

    Args:
        labels: drawing_id -> part ids, from `read_labels`.
        fraction: minimum share of the drawings that go to validation.
        seed: seed of the random group order.

    Returns:
        The train labels and the validation labels.
    """
    groups: dict[tuple[str, ...], list[str]] = {}
    for drawing_id, parts in labels.items():
        groups.setdefault(group_key(parts), []).append(drawing_id)

    keys: list[tuple[str, ...]] = sorted(groups)
    order: np.ndarray = np.random.default_rng(seed).permutation(len(keys))
    target: float = fraction * len(labels)
    validation_ids: set[str] = set()
    for index in order:
        if len(validation_ids) >= target:
            break
        validation_ids.update(groups[keys[index]])

    train: dict[str, list[str]] = {
        key: parts
        for key, parts in labels.items()
        if key not in validation_ids
    }
    validation: dict[str, list[str]] = {
        key: parts for key, parts in labels.items() if key in validation_ids
    }
    return train, validation
