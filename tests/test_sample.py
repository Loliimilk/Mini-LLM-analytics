"""Independent reference totals for the bundled fixture."""

import pandas as pd
import pytest

from mini_llm_analytics.sample import load_sample


def test_sample_has_only_the_three_public_fields():
    sample = load_sample()
    assert list(sample.columns) == ["category", "status", "amount_usd"]
    assert not sample.isna().any().any()
    assert set(sample["category"]) == {
        "Clothing",
        "Electronics",
        "Furniture",
        "Home appliances",
        "Sports",
    }
    assert set(sample["status"]) == {"Paid", "Pending", "Cancelled"}
    assert pd.api.types.is_integer_dtype(sample["amount_usd"])
    assert (sample["amount_usd"] > 0).all()


@pytest.mark.parametrize(
    ("status", "count", "amount"),
    [
        ("Paid", 86, 69_519),
        ("Pending", 11, 11_051),
        ("Cancelled", 3, 3_529),
    ],
)
def test_status_totals(status, count, amount):
    sample = load_sample()
    deals = sample.loc[sample["status"] == status]
    assert len(deals) == count
    assert deals["amount_usd"].sum() == amount


def test_each_load_returns_independent_data():
    first = load_sample()
    first.loc[0, "amount_usd"] = -1
    assert load_sample().loc[0, "amount_usd"] > 0
