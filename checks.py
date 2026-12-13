"""Run with python checks.py after installing requirements."""

import numpy as np
import pandas as pd

import sales
from forecast import OUTPUT, backtest_2025, make_forecast


def check_numbers():
    raw, _, calendar = sales.read_inputs()
    history = sales.clean_history(raw)
    assert len(history) == 6438 and not history.temp_high_c.isna().any()
    assert history.open.eq(0).sum() == 1111
    assert history.total_sales.isna().sum() == 8
    for column in sales.MEASURES.values():
        means, _ = sales.pattern(history, column, "Weekday")
        assert means.Days.sum() == (history.open.eq(1) & history[column].notna()).sum()

    typical, _ = make_forecast(raw, calendar)
    saved = pd.read_csv(sales.ROOT / "forecast_2026.csv", parse_dates=["date"])
    assert saved.columns.tolist() == OUTPUT and len(saved) == 1825
    assert not saved.isna().any().any() and np.isfinite(saved.forecast_total_sales).all()
    assert saved[["date", "store_id"]].equals(calendar[["date", "store_id"]])
    assert not saved.duplicated(["date", "store_id"]).any()
    assert saved.forecast_total_sales.eq(0).equals(calendar.open.eq(0))
    assert (saved.forecast_total_sales >= 0).all()
    np.testing.assert_allclose(saved.forecast_total_sales, typical.forecast_total_sales, rtol=0, atol=0.001)
    for heat, rain in [(3, 0), (0, 15)]:
        scenario, _ = make_forecast(raw, calendar, heat, rain)
        changed = scenario.forecast_total_sales.ne(typical.forecast_total_sales)
        assert changed.any() and scenario.loc[changed, "date"].dt.month.between(6, 8).all()
        assert scenario.forecast_total_sales.eq(0).equals(calendar.open.eq(0))

    actual = history[history.date.dt.year.eq(2025)]
    for period, count in [("Weekly", 53), ("Monthly", 12)]:
        comparison = sales.comparison(actual, typical, period)
        assert len(comparison) == count
        assert np.isclose(comparison["2025 actual"].sum(), actual.total_sales.sum())
        assert np.isclose(comparison["2026 forecast"].sum(), saved.forecast_total_sales.sum())
    weeks = backtest_2025(raw)
    print(f"Forecast checks passed. CAD {saved.forecast_total_sales.sum():,.2f}, "
          f"2025 weekly error {weeks.Error.mean():.2%} over {len(weeks)} store-weeks.")


def check_pages():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(sales.ROOT / "app.py"), default_timeout=45)

    def run():
        app.run()
        assert not app.exception, [error.message for error in app.exception]

    run()
    assert len(app.metric) == 4
    print("Overview passed.")
    for page in ["Trends", "Patterns", "Weather", "Efficiency", "2026 forecast", "About the data"]:
        app.radio(key="page").set_value(page)
        run()
        if page == "Patterns":
            app.selectbox(key="measure").select("Ice cream sales")
            app.multiselect(key="stores").set_value(["Downtown", "Port Dalhousie"])
            run()
        if page == "2026 forecast":
            before = app.metric[1].value
            app.slider(key="summer_heat").set_value(3)
            app.slider(key="summer_rain").set_value(10)
            app.radio(key="forecast_period").set_value("Weekly")
            run()
            assert app.metric[1].value != before
        print(f"{page} passed.")


if __name__ == "__main__":
    check_numbers()
    check_pages()
