"""Modality indices and candidate limits saved by the VLM checkpoint."""

from typing import Final

VISION_MODALITIES: Final[tuple[str, ...]] = (
    "mr_2ch",
    "mr_4ch",
    "mr_3ch",
    "mr_lge_2ch",
    "mr_lge_4ch",
    "mr_sa",
    "mr_lge_sa",
    "mr_tp",
    "mr_t1",
    "mr_t2",
    "mr_t2fs",
    "ct",
    "echo",
    "ecg",
    "xray",
)
MODALITY_TO_ID: Final[dict[str, int]] = {
    name: index for index, name in enumerate(VISION_MODALITIES)
}

OLD_K: Final[dict[int, int]] = {
    0: 32,
    1: 32,
    2: 24,
    3: 3,
    4: 3,
    5: 32,
    6: 9,
    7: 32,
    8: 8,
    9: 8,
    10: 10,
}
