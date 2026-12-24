"""Read the fixed, English-language sales sample shipped with the package."""

from importlib.resources import files

import pandas as pd


def load_sample() -> pd.DataFrame:
    """Return a fresh copy so filters in one session cannot change another."""
    with files("mini_llm_analytics").joinpath("sales.csv").open("rb") as source:
        return pd.read_csv(source, sep=",", encoding="utf-8")
