"""Centralized split and baseline configuration for the Buri Ram soil moisture & drought pipeline."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent

TRAIN_START_YEAR = 2015
TRAIN_END_YEAR = 2023
TRAIN_YEARS = list(range(TRAIN_START_YEAR, TRAIN_END_YEAR + 1))
TEST_YEARS = [2024, 2025, 2026]
ALL_STUDY_YEARS = list(range(TRAIN_START_YEAR, max(TEST_YEARS) + 1))

SPI_BASELINE_START = 1981
SPI_BASELINE_END = 2020
SPI_SENSITIVITY_START = 1991
SPI_SENSITIVITY_END = 2020


def relative_path(path):
    """Return a repository-relative POSIX path string when inside ROOT."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)
