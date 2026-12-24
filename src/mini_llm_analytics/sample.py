"""Read the fixed, English-language sales sample shipped with the package."""

from importlib.resources import files

import pandas as pd

from mini_llm_analytics.sales import load_sales


def load_sample() -> pd.DataFrame:
    """Return a fresh copy so filters in one session cannot change another."""
    data = files("mini_llm_analytics").joinpath("sales.csv").read_bytes()
    return load_sales(data, "sales.csv")
