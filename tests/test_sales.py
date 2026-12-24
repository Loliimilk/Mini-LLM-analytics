"""Sales contract and normalization for the local preview."""

import pytest

from mini_llm_analytics.loader import DataError
from mini_llm_analytics.sales import load_sales

HEADER = "category,status,amount_rub\n"


def test_russian_sales_fields_are_projected_to_canonical_english_values():
    data = (
        "статус;клиент;сумма_сделки_руб;категория;менеджер\n"
        "Оплачено;private;50;Мебель;private\n"
        "В обработке;private;12;Бытовая техника;private\n"
        "Отменено;private;7;Спорт;private"
    )
    sales = load_sales(data.encode("utf-8-sig"), "sales.csv")
    assert list(sales.columns) == ["category", "status", "amount_rub"]
    assert sales.values.tolist() == [
        ["Furniture", "Paid", 50],
        ["Home appliances", "Pending", 12],
        ["Sports", "Cancelled", 7],
    ]


def test_whitespace_and_case_normalization_preserves_zero_and_repeated_deals():
    data = " Category ,STATUS, amount_RUB \n" + " sports ,PAID, 0 \n" * 2
    sales = load_sales(data.encode(), "sales.csv")
    assert sales.values.tolist() == [["Sports", "Paid", 0]] * 2


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("category,status\nSports,Paid", "Use exactly one amount column"),
        ("category,amount_usd\nSports,20", "Missing required columns: status"),
        ("status,amount_usd\nPaid,20", "Missing required columns: category"),
        ("category,status,amount_usd,amount_rub\nSports,Paid,2,3", "Use exactly one amount"),
        ("category,status,amount_usd,сумма_сделки_руб\nSports,Paid,2,3", "Use exactly one amount"),
        ("category,status,статус,amount_rub\nSports,Paid,Pending,1", "Duplicate sales"),
        (HEADER + "private,Paid,10", "Row 2: invalid category"),
        (HEADER + ",Paid,10", "invalid category"),
        (HEADER + "Sports, ,10", "invalid status"),
        (HEADER + "Sports,Paid,10\nSports,private,20", "Row 3: invalid status"),
    ],
)
def test_bad_sales_data_rejects_the_whole_file_without_echoing_values(text, message):
    with pytest.raises(DataError, match=message) as error:
        load_sales(text.encode(), "sales.csv")
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "amount",
    ["", " ", "NaN", "inf", "1.5", "-1", "0.00", "1e2", "1 000", '"1,000"', "9" * 16, "=1+2"],
)
def test_no_guessing_or_rounding_monetary_values(amount):
    text = HEADER + f"Sports,Paid,{amount}"
    with pytest.raises(DataError, match="Row 2: amount_rub"):
        load_sales(text.encode(), "sales.csv")


def test_reject_totals_that_would_overflow_pandas():
    data = HEADER + "Sports,Paid,999999999999999\n" * 9_224
    with pytest.raises(DataError, match="integer range"):
        load_sales(data.encode(), "sales.csv")


def test_usd_column_preserves_whole_dollars_and_rejects_fractional_input():
    data = b"category,status,Amount_USD\nSports,Paid,100"
    assert load_sales(data, "sales.csv")["amount_usd"].tolist() == [100]
    with pytest.raises(DataError, match="Row 2: amount_usd"):
        load_sales(data + b".15", "sales.csv")
