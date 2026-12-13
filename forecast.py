"""Estimate store-level sales, build weather scenarios, and export the default forecast."""

import numpy as np
import pandas as pd

from sales import ROOT, STORES, clean_history, period_start, read_inputs


OUTPUT = ["date", "store_id", "forecast_total_sales"]
PRICE_DATE = pd.Timestamp("2026-04-01")


def typical_weather(history, calendar):
    """Average nearby calendar days across years, counting each regional day once."""
    weather = history.drop_duplicates("date").copy()
    weather["Rain"] = weather.weather.eq("rain").astype(float)
    weather["Snow"] = weather.weather.eq("snow").astype(float)
    # Month and day keep March to December aligned across leap and ordinary years.
    by_day = weather.groupby(weather.date.dt.strftime("%m-%d"))[
        ["temp_high_c", "Rain", "Snow"]
    ].mean()
    # A 15-day window reduces noise from having just four readings on a specific date.
    normal = by_day.drop(index="02-29", errors="ignore")
    extended = pd.concat([normal.tail(7), normal, normal.head(7)], ignore_index=True)
    smooth = extended.rolling(15, center=True).mean().iloc[7:-7].copy()
    smooth.index = normal.index
    plan = calendar.copy()
    for column in smooth:
        plan[column] = plan.date.dt.strftime("%m-%d").map(smooth[column])
    return plan


def predictors(frame, store, last_year):
    """Make one row of explanatory variables for each trading day."""
    date = frame.date
    t = frame.temp_high_c
    x = pd.DataFrame(index=frame.index)
    x["Constant"] = 1.0
    x["High"] = t
    x["Warm"] = (t - 12).clip(lower=0)
    x["Hot"] = (t - 25).clip(lower=0)
    x["Cold"] = (t < -6).astype(float)
    x["Rain"] = frame.Rain
    x["Snow"] = frame.Snow
    x["Promotion"] = frame.promo
    x["Holiday"] = frame.holiday.notna().astype(float)
    # The downtown store moved to a lower traffic level in autumn 2024.
    if store == "S01":
        x["Downtown shift"] = (date >= "2024-10-01").astype(float)
    if store == "S05":
        x["Opening months"] = (date < "2024-08-01").astype(float)
    categories = pd.DataFrame({"Weekday": date.dt.day_of_week, "Month": date.dt.month})
    if store == "S04":
        categories["Campus"] = frame.brock_session
    dummies = pd.get_dummies(categories, columns=list(categories), drop_first=True, dtype=float)
    events = pd.get_dummies(frame.event, prefix="Event", dtype=float)
    # The most recent year is the reference. A future date uses that same price level.
    for year in range(2022, last_year):
        x[f"Year {year}"] = date.dt.year.eq(year).astype(float)
    return pd.concat([x, dummies, events], axis=1)


def fit_store(past, future, store, last_year):
    """Fit log sales and log customer counts using the same explanatory variables."""
    # The extra rows give future and past the same dummy columns. Only past outcomes are fitted.
    rows = pd.concat([past, future], ignore_index=True)
    x = predictors(rows, store, last_year)
    train = x.iloc[:len(past)].to_numpy(dtype=float)
    target = np.log(past[["total_sales", "customers"]].to_numpy(dtype=float))
    coefficients = np.linalg.lstsq(train, target, rcond=None)[0]
    sales_beta, traffic_beta = coefficients.T
    fitted_log = train @ sales_beta
    # Average the multiplicative residuals to convert log predictions to mean dollars.
    correction = np.exp(target[:, 0] - fitted_log).mean()
    fitted = np.exp(fitted_log) * correction
    actual = past.total_sales.to_numpy()
    r2 = 1 - ((actual - fitted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()

    # Annualize two years of adjusted customer growth. Falls lacks that history.
    if store == "S05":
        growth = 0.0
    else:
        index = x.columns.get_loc(f"Year {last_year - 2}")
        growth = np.exp(-traffic_beta[index] / 2) - 1

    # Blend dollar forecasts for dry, rainy and snowy conditions by their probabilities.
    new = x.iloc[len(past):].copy()
    rain, snow = new["Rain"].copy(), new["Snow"].copy()
    new[["Rain", "Snow"]] = 0.0
    dry_sales = np.exp(new.to_numpy(dtype=float) @ sales_beta) * correction
    rain_factor = np.exp(sales_beta[x.columns.get_loc("Rain")])
    snow_factor = np.exp(sales_beta[x.columns.get_loc("Snow")])
    weather_factor = 1 - rain - snow + rain * rain_factor + snow * snow_factor
    # No dollar growth trend is extrapolated. Apply the announced menu change once.
    price = np.where(future.date.ge(PRICE_DATE), 1.03, 1.0)
    forecast = dry_sales * weather_factor.to_numpy() * (1 + growth) * price
    fit = {"Store": STORES[store], "Trading days": len(past), "R²": r2, "Traffic growth": growth}
    return forecast, fit


def make_forecast(raw, calendar, summer_c=0, rain_points=0):
    """Forecast in calendar order. Zero is reserved for scheduled closures."""
    last_year = int(calendar.date.dt.year.min()) - 1
    history = clean_history(raw.loc[raw.date.dt.year <= last_year])
    plan = typical_weather(history, calendar)
    summer = plan.date.dt.month.between(6, 8)
    plan.loc[summer, "temp_high_c"] += summer_c
    plan.loc[summer, "Rain"] = (plan.loc[summer, "Rain"] + rain_points / 100).clip(0, 1)
    # January and February 2022 show unusually low trade across the chain.
    valid = history.open.eq(1) & history.date.ge("2022-03-01")
    training = history.loc[valid].dropna(subset=["total_sales", "customers"]).copy()
    training["Rain"] = training.weather.eq("rain").astype(float)
    training["Snow"] = training.weather.eq("snow").astype(float)

    plan["forecast_total_sales"] = 0.0
    fits = []
    for store in plan.store_id.unique():
        past = training.loc[training.store_id.eq(store)]
        active = plan.store_id.eq(store) & plan.open.eq(1)
        estimates, fit = fit_store(past, plan.loc[active], store, last_year)
        plan.loc[active, "forecast_total_sales"] = np.round(estimates, 2)
        fits.append(fit)
    return plan, pd.DataFrame(fits)


def backtest_2025(raw):
    """Simulate the start of 2025 without using any 2025 sales or weather as inputs."""
    # Niagara Falls had no prior Jan–Apr data at that point. Evaluate the four older stores.
    test = raw.loc[raw.date.dt.year.eq(2025) & raw.store_id.ne("S05")].copy()
    calendar = test[["date", "store_id", "Store", "open", "holiday", "event", "brock_session", "promo"]]
    estimated, _ = make_forecast(raw[raw.date < "2025-01-01"], calendar)
    test["Estimate"] = estimated.forecast_total_sales
    test["Week"] = period_start(test.date, "Weekly")
    test["Missing"] = test.total_sales.isna()
    weeks = test.groupby(["Store", "Week"], as_index=False)[["total_sales", "Estimate", "Missing"]].sum()
    weeks = weeks.loc[weeks.total_sales.gt(0) & weeks.Missing.eq(0)].copy()
    weeks["Error"] = (weeks.Estimate - weeks.total_sales).abs() / weeks.total_sales
    return weeks


def export_forecast():
    raw, _, calendar = read_inputs()
    forecast, fit = make_forecast(raw, calendar)
    result = forecast[OUTPUT]
    assert len(result) == 1825 and not result.duplicated(["date", "store_id"]).any()
    assert result[["date", "store_id"]].equals(calendar[["date", "store_id"]])
    assert not result.isna().any().any() and np.isfinite(result.forecast_total_sales).all()
    assert result.forecast_total_sales.eq(0).equals(calendar.open.eq(0))
    result.to_csv(ROOT / "forecast_2026.csv", index=False, float_format="%.2f", date_format="%Y-%m-%d")
    print(fit.to_string(index=False))
    print(f"2026 total: CAD {result.forecast_total_sales.sum():,.2f}")


if __name__ == "__main__":
    export_forecast()
