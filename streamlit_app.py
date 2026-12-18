"""Compare two CSV files with Airbnb price predictions."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PRICE_COLUMN = "predicted_price"
EXAMPLES = Path(__file__).resolve().parent / "examples"
BASELINE = "Базовая"
CURRENT = "Новая"


def read_predictions(file) -> pd.Series:
    frame = pd.read_csv(file, encoding="utf-8-sig")
    if PRICE_COLUMN not in frame:
        raise ValueError(f"В CSV нужна колонка {PRICE_COLUMN}.")
    prices = pd.to_numeric(frame[PRICE_COLUMN], errors="coerce")
    if prices.empty:
        raise ValueError("В CSV нет строк с прогнозами.")
    invalid = int((~np.isfinite(prices)).sum())
    if invalid:
        raise ValueError(f"Пустых или некорректных значений: {invalid}.")
    return prices


def render_comparison(samples: dict[str, pd.Series]) -> None:
    summary = pd.DataFrame.from_dict(
        {
            label: {
                "Объявления": len(prices),
                "Среднее": prices.mean(),
                "Медиана": prices.median(),
                "95-й процентиль": prices.quantile(0.95),
            }
            for label, prices in samples.items()
        },
        orient="index",
    )
    st.dataframe(summary.round(2), width="stretch")

    edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=12)
    histogram = pd.concat(
        [
            pd.DataFrame({
                "sample": label,
                "left": edges[:-1],
                "right": edges[1:],
                "share": np.histogram(prices, bins=edges)[0] / len(prices),
            })
            for label, prices in samples.items()
        ],
        ignore_index=True,
    )
    colors = alt.Color(
        "sample:N",
        title="Выборка",
        scale=alt.Scale(domain=[BASELINE, CURRENT], range=["#176889", "#BD5C1B"]),
    )
    st.subheader("Распределение прогнозируемых цен")
    st.caption("У обеих выборок одинаковые интервалы. Высота показывает долю внутри выборки.")
    st.altair_chart(
        alt.Chart(histogram).mark_bar(opacity=0.52).encode(
            x=alt.X("left:Q", title="Прогноз цены за ночь", bin="binned"),
            x2="right:Q",
            y=alt.Y("share:Q", title="Доля объявлений", stack=None, axis=alt.Axis(format="%")),
            color=colors,
            tooltip=[
                alt.Tooltip("sample:N", title="Выборка"),
                alt.Tooltip("left:Q", title="От", format=".2f"),
                alt.Tooltip("right:Q", title="До", format=".2f"),
                alt.Tooltip("share:Q", title="Доля", format=".1%"),
            ],
        ),
        width="stretch",
    )

    quantiles = np.linspace(0, 1, 101)
    profile = pd.concat(
        [
            pd.DataFrame({
                "sample": label,
                "quantile": quantiles,
                "price": prices.quantile(quantiles).to_numpy(),
            })
            for label, prices in samples.items()
        ],
        ignore_index=True,
    )
    st.subheader("Цены по процентилям")
    st.caption("На отметке 50% видна медиана каждой выборки.")
    st.altair_chart(
        alt.Chart(profile).mark_line(strokeWidth=3).encode(
            x=alt.X("quantile:Q", title="Процентиль", axis=alt.Axis(format="%")),
            y=alt.Y("price:Q", title="Прогноз цены за ночь", scale=alt.Scale(zero=False)),
            color=colors,
            tooltip=[
                alt.Tooltip("sample:N", title="Выборка"),
                alt.Tooltip("quantile:Q", title="Процентиль", format=".0%"),
                alt.Tooltip("price:Q", title="Цена", format=".2f"),
            ],
        ),
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="Прогнозы цен в Лондоне", layout="wide")
    st.title("Прогнозы цен в Лондоне")
    st.caption("Два CSV с колонкой predicted_price. Цены должны быть в одинаковых единицах.")

    left, right = st.columns(2)
    baseline = left.file_uploader("Базовая выборка", type="csv", key="baseline")
    current = right.file_uploader("Новая выборка", type="csv", key="current")
    if baseline is None and current is None:
        st.caption("Сейчас показан пример на синтетических прогнозах.")
        baseline = EXAMPLES / "baseline_predictions.csv"
        current = EXAMPLES / "new_predictions.csv"
    elif baseline is None or current is None:
        st.info("Загрузите второй файл для сравнения.")
        return

    samples = {}
    for label, file in [(BASELINE, baseline), (CURRENT, current)]:
        try:
            samples[label] = read_predictions(file)
        except (ValueError, OSError) as error:
            st.error(f"Выборка «{label}». {error}")
            return
    render_comparison(samples)


if __name__ == "__main__":
    main()
