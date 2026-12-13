"""Read the course CSVs and calculate the operating measures for each page."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STORES = {
    "S01": "Downtown",
    "S02": "Port Dalhousie",
    "S03": "Niagara-on-the-Lake",
    "S04": "Brock Campus",
    "S05": "Niagara Falls",
}
MEASURES = {
    "Total sales": "total_sales",
    "Customers": "customers",
    "Coffee sales": "coffee_sales",
    "Ice cream sales": "ice_cream_sales",
    "Food sales": "food_sales",
}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
METRICS = ["Total sales", "Customers", "Sales per customer", "Customers per staff hour"]


def read_inputs():
    history = pd.read_csv(DATA / "gull_grind_daily_sales.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA / "gull_grind_stores.csv", parse_dates=["opened"])
    plan = pd.read_csv(DATA / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    for frame in (history, plan, stores):
        frame["Store"] = frame.store_id.map(STORES)
    return history, stores, plan


def clean_history(raw):
    """Keep missing till readings missing. Weather is one regional observation per day."""
    data = raw.copy()
    highs = data.groupby("date").temp_high_c.mean().sort_index()
    data["temp_high_c"] = data.date.map(highs.interpolate(method="time", limit_direction="both"))
    return data


def ratio(numerator, denominator):
    if pd.isna(denominator) or denominator <= 0:
        return np.nan
    return numerator / denominator


def metrics(frame):
    # Keep closure zeros in totals. Match both sides of each ratio on open days.
    sales = frame.total_sales.sum(min_count=1)
    customers = frame.customers.sum(min_count=1)
    valid = frame.loc[frame.open.eq(1)].dropna(subset=["customers", "total_sales"])
    basket = ratio(valid.total_sales.sum(), valid.customers.sum())
    throughput = ratio(valid.customers.sum(), valid.staff_hours.sum())
    return [sales, customers, basket, throughput]


def select_dates(history, ids, start, end):
    return history.loc[history.store_id.isin(ids) & history.date.between(start, end)].copy()


def year_ago(history, ids, start, end):
    """Compare the network as it existed then, including a store only after opening."""
    first, last = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    if first < history.date.min():
        return history.iloc[:0].copy()
    return select_dates(history, ids, first, last)


def store_results(frame, previous, measure):
    now = frame.groupby("Store")[measure].sum(min_count=1)
    days = frame.loc[frame.open.eq(1)].groupby("Store")[measure]
    result = now.to_frame("Selected period")
    result["Year earlier"] = previous.groupby("Store")[measure].sum(min_count=1)
    result["Change"] = now / result["Year earlier"].replace(0, np.nan) - 1
    result["Per open day"] = days.mean()
    result["Days counted"] = days.count().reindex(result.index, fill_value=0)
    return result.sort_values("Selected period", ascending=False).reset_index()


def period_start(dates, grain):
    if grain == "Weekly":
        return dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    if grain == "Monthly":
        return dates.dt.to_period("M").dt.start_time
    return dates


def totals(frame, measure, grain):
    work = frame.assign(Period=period_start(frame.date, grain))
    grouped = work.groupby(["Period", "Store"], as_index=False)[measure].sum(min_count=1)
    return grouped.rename(columns={measure: "Value"})


def efficiency(frame, grain):
    valid = frame.loc[frame.open.eq(1)].dropna(subset=["customers", "total_sales"]).copy()
    valid["Period"] = period_start(valid.date, grain)
    grouped = valid.groupby(["Period", "Store"], as_index=False)[
        ["total_sales", "customers", "staff_hours"]
    ].sum()
    grouped[METRICS[2]] = grouped.total_sales / grouped.customers.replace(0, np.nan)
    grouped[METRICS[3]] = grouped.customers / grouped.staff_hours.replace(0, np.nan)
    return grouped


def pattern(frame, measure, split):
    """One observation per open store-day, with the calendar in natural order."""
    days = frame.loc[frame.open.eq(1)].dropna(subset=[measure]).copy()
    options = {
        "Weekday": (days.date.dt.day_name().str[:3], WEEKDAYS),
        "Month": (days.date.dt.month_name().str[:3], MONTHS),
        "Holiday": (days.holiday.fillna("No holiday"), None),
        "Festival": (days.event.fillna("No festival"), None),
        "Brock term": (days.brock_session.str.replace("_", " ").str.capitalize(),
                       ["Classes", "Reading week", "Exams", "Summer session", "Break"]),
    }
    days["Group"], order = options[split]
    grouped = days.groupby(["Group", "Store"])[measure].agg(["mean", "size"]).reset_index()
    return grouped.rename(columns={"mean": "Value", "size": "Days"}), order


def wet_dry(frame, measure):
    valid = frame.loc[frame.open.eq(1) & frame.weather.ne("snow")].dropna(subset=[measure]).copy()
    valid["Group"] = np.where(valid.weather.eq("rain"), "Rainy", "Dry")
    grouped = valid.groupby(["Group", "Store"])[measure].agg(["mean", "size"]).reset_index()
    return grouped.rename(columns={"mean": "Value", "size": "Days"})


def promotion_pairs(frame, measure):
    """Only compare promotions to ordinary days at the same store on the same weekday."""
    days = frame.loc[frame.open.eq(1)].dropna(subset=[measure]).copy()
    days["Weekday"] = days.date.dt.day_name().str[:3]
    groups = days.groupby(["Store", "Weekday", "promo"])[measure]
    averages = groups.mean().unstack("promo").reindex(columns=[0, 1])
    counts = groups.size().unstack("promo").reindex(columns=[0, 1])
    pairs = averages.dropna().rename(columns={0: "Ordinary", 1: "Promotion"}).copy()
    pairs["Ordinary days"] = counts[0]
    pairs["Promo days"] = counts[1]
    pairs["Change"] = pairs.Promotion / pairs.Ordinary.replace(0, np.nan) - 1
    return pairs.reset_index()


def matched_results(pairs):
    """Give each store's ordinary days the same weekday mix as its promotions."""
    work = pairs.copy()
    for column in ["Ordinary", "Promotion"]:
        work[column] = work[column] * work["Promo days"]
    result = work.groupby("Store")[["Ordinary", "Promotion", "Promo days"]].sum()
    for column in ["Ordinary", "Promotion"]:
        result[column] = result[column] / result["Promo days"]
    result["Change"] = result.Promotion / result.Ordinary.replace(0, np.nan) - 1
    return result.reset_index()


def comparison(actual, forecast, grain):
    """Pair like months or Monday–Sunday blocks within each year."""
    def series(frame, column):
        if grain == "Monthly":
            group = frame.date.dt.month
        else:
            week = period_start(frame.date, "Weekly")
            jan1 = pd.Timestamp(frame.date.min().year, 1, 1)
            monday = jan1 - pd.Timedelta(days=jan1.weekday())
            group = (week - monday).dt.days // 7 + 1
        return frame.groupby(group)[column].sum(min_count=1)

    table = pd.DataFrame({
        "2025 actual": series(actual, "total_sales"),
        "2026 forecast": series(forecast, "forecast_total_sales"),
    }).sort_index()
    if grain == "Monthly":
        table.index = [MONTHS[k - 1] for k in table.index]
    else:
        for year in [2025, 2026]:
            first = pd.Timestamp(year, 1, 1)
            monday = first - pd.Timedelta(days=first.weekday())
            starts = [max(first, monday + pd.Timedelta(weeks=int(k) - 1)) for k in table.index]
            table[f"{year} start"] = [day.strftime("%b %d") for day in starts]
        table.index = [f"W{k:02d}" for k in table.index]
    return table.rename_axis("Period").reset_index()
