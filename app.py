"""Gull & Grind's Streamlit dashboard. Run from the project root with streamlit run app.py."""

import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.regression.linear_model import OLS

import charts
import sales
from forecast import OUTPUT, backtest_2025, make_forecast
from sales import MEASURES, METRICS, STORES

st.set_page_config(page_title="Gull & Grind | Sales", page_icon="☕", layout="wide")
st.html("""
<style>
    .stMainBlockContainer {max-width: 1440px; padding-top: 3.7rem;}
    .brand {color: #fbf3dc; background: #113f40; padding: 17px 19px; border-radius: 12px;}
    .brand b {font: bold 1.6rem Georgia,serif; display: block; letter-spacing: -1px;}
    .brand small, .eyebrow {font: bold 0.69rem Arial,sans-serif; letter-spacing: 1.7px;}
    .brand small {color: #f6c486;}
    .eyebrow {color: #00796e; margin-bottom: 7px;}
    .headline {font: bold clamp(1.8rem, 3.2vw, 2.45rem) Georgia,serif; margin: 0;}
    .finding {background: #e9f5f0; border-left: 4px solid #00796e; color: #153f3f;
              padding: 12px 17px; border-radius: 0 8px 8px 0; line-height: 1.5;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: clamp(1.3rem, 2vw, 1.9rem);}
    [data-testid="stMetricLabel"] {font-weight: 600;}
    @media (prefers-color-scheme: dark) {.eyebrow {color: #56bfa5;}}
</style>
""")


@st.cache_data
def load_data():
    raw, stores, calendar = sales.read_inputs()
    return raw, sales.clean_history(raw), stores, calendar


@st.cache_data
def projection(degrees=0, rain=0):
    raw, _, calendar = sales.read_inputs()
    return make_forecast(raw, calendar, degrees, rain)


@st.cache_data
def test_weeks():
    return backtest_2025(sales.read_inputs()[0])


def title(name, context):
    st.html(f'<div class="eyebrow">{context.upper()}</div><h1 class="headline">{name}</h1>')


def finding(message):
    st.html(f'<div class="finding">{message}</div>')


def fmt(value, label="Total sales", *, precision=0):
    if pd.isna(value):
        return "—"
    if label == "Customers":
        return f"{value:,.0f}"
    if label == METRICS[3]:
        return f"{value:,.2f}"
    if label == METRICS[2]:
        precision = 2
    return f"${value:,.{precision}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{value:+.1%}"


def change(now, before):
    return sales.ratio(now, before) - 1


def table(frame, money=(), percent=(), decimals=()):
    """Format only the displayed copy. Downloads retain numeric values."""
    view = frame.copy()
    for col in money:
        view[col] = view[col].map(lambda v: fmt(v, precision=2))
    for col in percent:
        view[col] = view[col].map(pct)
    for col in decimals:
        view[col] = view[col].map(lambda v: "—" if pd.isna(v) else f"{v:,.2f}")
    st.dataframe(view, hide_index=True, width="stretch")


def measure_table(frame, columns, label, percent=()):
    if label == "Customers":
        table(frame, decimals=columns, percent=percent)
    else:
        table(frame, money=columns, percent=percent)


def download(data, filename, label):
    csv = data.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.2f")
    st.download_button(label, csv.encode("utf-8"), file_name=filename, mime="text/csv")


def interval(key, default=1):
    return st.radio("Show totals by", ["Daily", "Weekly", "Monthly"],
                    index=default, horizontal=True, key=key)


def overview(frame, previous, stores, start, label):
    field = MEASURES[label]
    now, then = sales.metrics(frame), sales.metrics(previous)
    for column, name, value, old in zip(st.columns(4), METRICS, now, then):
        delta = change(value, old)
        caption = None if pd.isna(delta) else f"{pct(delta)} vs. last year"
        column.metric(name, fmt(value, name), delta=caption, border=True,
                      help=f"Year earlier · {fmt(old, name)}")
    if previous.empty:
        st.caption("The same dates a year earlier fall outside the available history for these stores.")
    else:
        st.caption("Changes compare the same dates a year earlier. Hover over each help icon for the earlier value.")
    # Show same-store growth separately when a new location affects the comparison.
    first = start - pd.DateOffset(years=1)
    established = stores.loc[stores.opened.le(first), "store_id"]
    current_ids = frame.store_id.unique()
    newer = set(current_ids) - set(established)
    if not previous.empty and newer:
        current = frame.loc[frame.store_id.isin(established), field].sum(min_count=1)
        old = previous.loc[previous.store_id.isin(established), field].sum(min_count=1)
        extra = ""
        if old > 0 and pd.notna(current):
            extra = f" Among stores open by the start of the earlier period, {label.lower()} changed by <b>{pct(change(current, old))}</b>."
        finding("Niagara Falls opened on May 17, 2024. The earlier total includes only its recorded dates." + extra)
    results = sales.store_results(frame, previous, field)
    caption = ("Each green bar shows the recorded store total. Grey bars show the year-earlier totals where available."
               if not previous.empty else "Each green bar shows one store's recorded total for the selected dates.")
    charts.compare_bars(results, "Store", ["Year earlier", "Selected period"], label,
                        f"{label} by store", caption)
    st.markdown(f"#### Store results · {charts.units(label)}")
    measure_table(results, ["Selected period", "Year earlier", "Per open day"], label, ["Change"])
    st.caption("Days counted are open days with a recorded value. A dash means a comparison or average is unavailable.")
    charts.locations(stores, results, label)


def trends(frame, label):
    grain = interval("trend_period", 2)
    result = sales.totals(frame, MEASURES[label], grain)
    if result.Value.notna().any() and result.Value.max() > 0:
        peak = result.loc[result.Value.idxmax()]
        finding(f"<b>{peak.Store}</b> had the largest {grain.lower()} total, "
                f"<b>{fmt(peak.Value, label)}</b> for the period starting {peak.Period:%b %d, %Y}.")
    charts.time_lines(result, "Value", label, grain, f"{grain} {label.lower()} by store",
                      "Each line shows one store's recorded totals. The first and last periods may cover fewer days.")
    wide = result.pivot(index="Period", columns="Store", values="Value").reset_index()
    wide["Period"] = wide.Period.dt.strftime("%Y-%m-%d")
    with st.expander(f"View totals · {charts.units(label)}"):
        measure_table(wide, wide.columns[1:], label)
        download(wide, "store_trends.csv", "Download this table")


def patterns(frame, label):
    split = st.radio("Compare open days by", ["Weekday", "Month", "Holiday", "Festival", "Brock term"],
                     horizontal=True)
    means, order = sales.pattern(frame, MEASURES[label], split)
    if means.empty:
        st.info("No open days with a recorded value. Try a longer date range.")
        return
    caption = "Each bar averages one store's open days in that group. Hover for the number of days behind it."
    charts.grouped_means(means, label, split, f"Average {label.lower()} by {split.lower()}", caption, order)
    top = means.loc[means.Value.idxmax()]
    finding(f"<b>{top.Store} · {top.Group}</b> had the highest average at "
            f"<b>{fmt(top.Value, label, precision=2)}</b> over {top.Days} recorded open day(s).")
    if split in ["Holiday", "Festival"]:
        st.caption("Some events occur just once a year. Check the day counts before planning staffing.")
    with st.expander("View averages and sample sizes"):
        display = means.rename(columns={"Group": split, "Value": label, "Days": "Open days"})
        measure_table(display.sort_values("Store"), [label], label)


def weather(frame, label):
    field = MEASURES[label]
    valid = frame.loc[frame.open.eq(1)].dropna(subset=[field, "temp_high_c"])
    if valid.empty:
        st.info("Choose dates when at least one selected store was open and recorded sales.")
        return
    low, high = int(np.floor(valid.temp_high_c.min())), int(np.ceil(valid.temp_high_c.max()))
    if high > low:
        bounds = st.slider("Daily high range (°C)", low, high, (low, high))
        valid = valid.loc[valid.temp_high_c.between(*bounds)]
    if valid.empty:
        st.info("No recorded open days in that temperature range.")
        return
    charts.temperature_scatter(valid, field, label)
    rows = []
    for name, group in valid.groupby("Store"):
        if group.temp_high_c.nunique() >= 2:
            # A simple regression gives the slope in the selected measure's own units.
            x = np.column_stack([np.ones(len(group)), group.temp_high_c])
            slope = OLS(group[field].to_numpy(), x).fit().params[1]
            rows.append({"Store": name, "Open days": len(group), "Change per 1 °C": slope})
    if rows:
        st.markdown(f"#### Average temperature relationship · {charts.units(label)} per °C")
        table(pd.DataFrame(rows), decimals=["Change per 1 °C"])
        st.caption("The slope describes how the measure moves with temperature. Seasons and events can also explain the difference.")
    rainfall = sales.wet_dry(valid, field)
    if rainfall.empty:
        st.info("There are only snowy days in this selection.")
        return
    charts.grouped_means(rainfall, label, "Weather", "Rainy and dry days",
                         "Compare each store's average on rainy days with sunny or cloudy days. Snow is excluded.",
                         ["Dry", "Rainy"])
    if rainfall.Group.nunique() < 2:
        st.caption("Select a wider period or temperature range to see both weather groups.")


def efficiency(frame, label):
    choice = st.radio("Operating measure", METRICS[2:], horizontal=True)
    grain = st.radio("Track by", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
    result = sales.efficiency(frame, grain)
    if result.empty:
        st.info("No recorded open days in this selection.")
        return
    caption = ("Divide total sales by customer transactions in each period to see the average purchase."
               if choice == METRICS[2] else
               "Divide customer transactions by paid hours to see how many purchases each staff hour serves.")
    charts.time_lines(result, choice, choice, grain, f"{choice} by store", caption)
    with st.expander("View both operating measures"):
        detail = result[["Period", "Store", *METRICS[2:]]].copy()
        detail["Period"] = detail.Period.dt.strftime("%Y-%m-%d")
        table(detail, money=[METRICS[2]], decimals=[METRICS[3]])
    st.markdown("### Coffee promotions")
    st.caption("The sidebar measure controls this comparison. On promotion days the app offered 10% off coffee.")
    pairs = sales.promotion_pairs(frame, MEASURES[label])
    if pairs.empty:
        st.info("No store has both ordinary and promotion days on the same weekday in this selection.")
        return
    options = ["All matched weekdays"] + [d for d in sales.WEEKDAYS if d in set(pairs.Weekday)]
    day = st.selectbox("Match by weekday", options)
    if day != options[0]:
        pairs = pairs[pairs.Weekday.eq(day)]
    matched = sales.matched_results(pairs)
    charts.compare_bars(matched, "Store", ["Ordinary", "Promotion"], label,
                        f"Average daily {label.lower()} on matched weekdays",
                        "Each promotion day is compared with the ordinary-day average for the same store and weekday.")
    measure_table(matched, ["Ordinary", "Promotion"], label, ["Change"])
    st.caption("Only matched weekdays count. Seasonal demand can affect the comparison, and sales alone cannot establish profit.")
    with st.expander("See the weekday matches and day counts"):
        measure_table(pairs, ["Ordinary", "Promotion"], label, ["Change"])


def forecast_page(history, ids):
    st.caption("Total sales in CAD for the selected stores. The weather settings affect June through August only.")
    cold, wet = st.columns(2)
    degrees = cold.slider("Change in summer highs (°C)", -5, 5, 0, key="summer_heat")
    rain = wet.slider("Change in summer rain chance (percentage points)", -25, 30, 0, step=5,
                      key="summer_rain", help="Adding 10 points changes a 25% chance of rain to 35%.")
    base, fits = projection()
    changed = degrees != 0 or rain != 0
    plan = projection(degrees, rain)[0] if changed else base
    actual = history.loc[history.store_id.isin(ids) & history.date.dt.year.eq(2025)]
    selected = plan.loc[plan.store_id.isin(ids)]
    typical = base.loc[base.store_id.isin(ids)]
    prior = actual.total_sales.sum()
    estimate = selected.forecast_total_sales.sum()
    normal = typical.forecast_total_sales.sum()
    a, b, c = st.columns(3)
    a.metric("2025 recorded", fmt(prior), border=True)
    b.metric("2026 forecast", fmt(estimate), f"{pct(change(estimate, prior))} vs. 2025", border=True)
    c.metric("Change from typical weather", fmt(estimate - normal),
             f"{pct(change(estimate, normal))} vs. typical", border=True)
    if changed:
        finding(f"Typical weather gives <b>{fmt(normal)}</b> in 2026. The summer scenario changes "
                f"annual sales by <b>{fmt(estimate - normal)}</b>. Set both sliders to zero to return to typical weather.")
    else:
        st.caption("Both sliders are at zero. This is the typical-weather forecast used in the forecast file.")
    grain = st.radio("Compare sales by", ["Monthly", "Weekly"], horizontal=True, key="forecast_period")
    comparison = sales.comparison(actual, selected, grain)
    if changed:
        comparison["Typical 2026"] = sales.comparison(actual, typical, grain)["2026 forecast"]
    charts.forecast_lines(comparison, grain, changed)
    missing = int(actual.total_sales.isna().sum())
    if missing:
        st.caption(f"The 2025 totals exclude {missing} open store-day(s) with missing sales.")
    st.markdown(f"#### {grain} totals · CAD")
    dollars = ["2025 actual", "2026 forecast"] + (["Typical 2026"] if changed else [])
    comparison["Change"] = comparison["2026 forecast"] - comparison["2025 actual"]
    table(comparison, money=dollars + ["Change"])
    st.markdown("#### Annual totals by store · CAD")
    annual = pd.DataFrame({
        "2025 actual": actual.groupby("Store").total_sales.sum(min_count=1),
        "Typical 2026": typical.groupby("Store").forecast_total_sales.sum(),
        "2026 forecast": selected.groupby("Store").forecast_total_sales.sum(),
    })
    annual["Change vs. 2025"] = annual["2026 forecast"] / annual["2025 actual"] - 1
    table(annual.reset_index(), money=annual.columns[:3], percent=["Change vs. 2025"])
    download(selected[OUTPUT], "scenario_2026.csv" if changed or len(ids) < 5 else "forecast_2026.csv",
             "Download daily forecast for selected stores")
    st.markdown("### What drives the forecast?")
    st.markdown(
        "Each store has its own regression for sales on open days. It accounts for the calendar, promotions, "
        "weather and changes in customer traffic. A scheduled closure always gives zero sales. "
        "Typical weather uses 2022–2025 highs and rain and snow frequencies around each date, "
        "averaged over a 15-day window."
    )
    st.markdown(
        "**Menu prices.** The starting point uses 2025 prices and a customer growth estimate. "
        "Only sales from April 1, 2026 onward receive the 3% price increase, applied once."
    )
    st.markdown("#### Fit to historical sales")
    fit = fits.loc[fits.Store.isin(selected.Store.unique())].copy()
    fit["R²"] = fit["R²"].map(lambda v: f"{v:.3f}")
    table(fit, percent=["Traffic growth"])
    st.caption("An R² of 0.90 means the model explains 90% of the variation in past daily sales. Forecasts can still miss future demand.")
    st.caption("Traffic growth comes from changes in customer counts over two years. Niagara Falls has only one full year, so its traffic is held flat.")
    with st.expander("How well did the method predict 2025?"):
        weeks = test_weeks()
        weeks = weeks.loc[weeks.Store.isin(selected.Store.unique())]
        if len(weeks):
            st.write(f"Average absolute weekly error was **{weeks.Error.mean():.2%}** over "
                     f"**{len(weeks)}** store-weeks with positive sales and complete readings.")
            summary = weeks.groupby("Store").Error.agg(["size", "mean"]).reset_index()
            summary["mean"] = summary["mean"].map(lambda v: f"{v:.2%}")
            table(summary.rename(columns={"size": "Weeks", "mean": "Average weekly error"}))
        st.caption("This check uses data through 2024 to predict 2025, without the 2026 price rise. "
                   "Niagara Falls had no early 2024 history and is excluded. The true 2026 error is unknown.")


def about(raw, calendar, ids):
    st.write("Gull & Grind is a simulated chain of five cafés in Niagara. One row represents one store on one date. "
             "Customers are transactions, sales are Canadian dollars and staff hours are paid hours.")
    st.markdown("#### Four years of history · all stores")
    a, b, c = st.columns(3)
    a.metric("Store-days", f"{len(raw):,}", border=True)
    b.metric("Closed store-days", f"{raw.open.eq(0).sum():,}", border=True)
    c.metric("Open days missing sales", str(raw.total_sales.isna().sum()), border=True)
    st.markdown(
        "**Closures.** Recorded zeros stay in totals. Only open days enter averages, ratios and regressions. "
        "Port Dalhousie closes November through March. Niagara Falls has no records before May 17, 2024. "
        "A date before opening is outside its history."
    )
    st.markdown(
        "**Missing till data.** The same eight open store-days lack customers, coffee, ice cream, food and total sales. "
        "We omit those readings from sums and averages, and exclude their hours from productivity ratios. "
        "Recorded totals can therefore be slightly low. A missing reading appears as a gap in a daily series."
    )
    st.markdown(
        "**Weather.** Thirty high-temperature entries are missing across seven dates. Every location shares one "
        "regional reading, so we interpolate the seven gaps between the nearest known dates, then use that high for all stores."
    )
    st.markdown("**Calendar.** Blank holiday and festival fields mean no such event. "
                "The 2026 calendar provides schedules and promotions but no sales or observed weather.")
    st.markdown("#### Data coverage · selected stores")
    part = raw.loc[raw.store_id.isin(ids)]
    counts = part.groupby("Store").agg(
        First=("date", "min"), Days=("date", "size"), Open=("open", "sum"),
        Recorded=("total_sales", "count"), Highs=("temp_high_c", "count"),
    )
    counts["First date"] = counts.First.dt.strftime("%Y-%m-%d")
    counts["Closed"] = counts.Days - counts.Open
    counts["Missing sales"] = counts.Days - counts.Recorded
    counts["Missing highs"] = counts.Days - counts.Highs
    counts["2026 closures"] = calendar.open.eq(0).groupby(calendar.Store).sum()
    table(counts[["First date", "Open", "Closed", "Missing sales", "Missing highs", "2026 closures"]].reset_index())
    with st.expander("Dates with missing readings"):
        missing = part.loc[part.total_sales.isna(), ["date", "Store"]].copy()
        missing["Date"] = missing.date.dt.strftime("%Y-%m-%d")
        st.write("Missing customer and sales readings")
        table(missing[["Date", "Store"]])
        dates = part.loc[part.temp_high_c.isna(), "date"].dt.strftime("%b %d, %Y").unique()
        st.write("Regional high temperature · " + " / ".join(dates))


def main():
    raw, history, stores, calendar = load_data()
    pages = ["Overview", "Trends", "Patterns", "Weather", "Efficiency", "2026 forecast", "About the data"]
    with st.sidebar:
        st.html('<div class="brand"><b>Gull &amp; Grind</b><small>CAFÉ &amp; CREAMERY · NIAGARA</small></div>')
        page = st.radio("Explore", pages, key="page", label_visibility="collapsed")
        st.divider()
        names = list(STORES.values())
        selected = st.multiselect("Stores", names, default=names, key="stores")
        ids = [key for key, name in STORES.items() if name in selected]
        explore = page in pages[:5]
        # Leave historical controls mounted so they keep their values between visits.
        label = st.selectbox("History measure", list(MEASURES), key="measure", disabled=not explore)
        dates = st.date_input("History dates", (pd.Timestamp("2025-01-01").date(), history.date.max().date()),
                              min_value=history.date.min().date(), max_value=history.date.max().date(),
                              format="YYYY-MM-DD", key="history_dates", disabled=not explore)
        if page == "2026 forecast":
            st.caption("The forecast compares full years of total sales. Only the store selector applies here.")
        elif page == "About the data":
            st.caption("Data quality counts cover the full history.")
        else:
            st.caption("2022–2025 · All amounts in CAD")
    if not ids:
        st.info("Select at least one store in the sidebar.")
        return
    if page == "2026 forecast":
        title("2026 sales forecast", "Planning  /  2025 vs. 2026")
        forecast_page(history, ids)
        return
    if page == "About the data":
        title(page, "Data quality  /  2022–2025")
        about(raw, calendar, ids)
        return
    if len(dates) != 2:
        st.info("Choose the end of the date range in the sidebar.")
        return
    start, end = map(pd.Timestamp, dates)
    scope = selected[0] if len(selected) == 1 else f"{len(ids)} stores"
    title("Store overview" if page == "Overview" else page,
          f"{scope}  /  {start:%b %d, %Y} – {end:%b %d, %Y}  /  {label}")
    frame = sales.select_dates(history, ids, start, end)
    if frame.empty:
        st.info("No history for these stores in this range. Niagara Falls opened May 17, 2024.")
        return
    if frame.store_id.nunique() < len(ids):
        st.caption("Niagara Falls had not opened yet and is absent from this period.")
    if frame.open.sum() == 0:
        st.info("The selected stores were closed throughout these dates. Try a different period to see open-day results.")
    missing = int(frame.total_sales.isna().sum())
    if missing:
        st.caption(f"Recorded totals exclude {missing} open store-day(s) with missing till readings.")
    if page == "Overview":
        previous = sales.year_ago(history, ids, start, end)
        overview(frame, previous, stores, start, label)
    else:
        render = {"Trends": trends, "Patterns": patterns, "Weather": weather, "Efficiency": efficiency}
        render[page](frame, label)


if __name__ == "__main__":
    main()
