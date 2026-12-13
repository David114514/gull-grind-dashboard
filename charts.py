"""Interactive Plotly charts shared by the dashboard pages."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from sales import STORES

INK = "#173E43"
TEAL = "#00796E"
ORANGE = "#C15B23"
SLATE = "#71859A"
COLORS = dict(zip(STORES.values(), [TEAL, ORANGE, "#5069B0", "#9D4970", "#907024"]))


def units(name):
    if name == "Customers":
        return "transactions"
    if name == "Sales per customer":
        return "CAD per transaction"
    if name == "Customers per staff hour":
        return "transactions per hour"
    return "CAD"


def number_format(name):
    if name == "Customers":
        return ",.0f"
    if name == "Customers per staff hour":
        return ",.2f"
    return "$,.2f"


def show(fig, title, caption, horizontal, vertical, height=355, *, date_axis=False):
    """Keep labels outside the marks and leave room for a wrapping legend."""
    st.markdown(f"#### {title}")
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=12, b=8),
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        paper_bgcolor="white", plot_bgcolor="white", barmode="group",
        legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom", font_size=12),
        hoverlabel=dict(bgcolor="white", font_color=INK), hovermode="closest",
    )
    fig.update_xaxes(title_text=horizontal, showgrid=False, automargin=True,
                     type="date" if date_axis else None, zeroline=False)
    fig.update_yaxes(title_text=vertical, gridcolor="#E3EBEA", automargin=True,
                     rangemode="tozero", tickformat=",.5~g", zerolinecolor="#D0DEDD")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False})
    st.caption(caption)


def time_lines(table, field, label, grain, title, caption):
    fig = go.Figure()
    for name, rows in table.groupby("Store"):
        fig.add_trace(go.Scatter(
            x=rows.Period, y=rows[field], name=name,
            mode="lines+markers" if len(rows) <= 55 else "lines",
            line=dict(color=COLORS[name], width=2.3), marker_size=5, connectgaps=False,
            hovertemplate="%{x|%d %b %Y}<br>%{y:" + number_format(label) + "}<extra>" + name + "</extra>",
        ))
    x_label = {"Daily": "Date", "Weekly": "Week starting Monday", "Monthly": "Month"}[grain]
    show(fig, title, caption, x_label, f"{label} ({units(label)})", 405, date_axis=True)


def compare_bars(table, category, columns, label, title, caption):
    fig = go.Figure()
    for column, color in zip(columns, [SLATE, TEAL]):
        if table[column].notna().any():
            fig.add_bar(x=table[category], y=table[column], name=column, marker_color=color,
                        hovertemplate="%{x}<br>%{y:" + number_format(label) + "}<extra>" + column + "</extra>")
    show(fig, title, caption, category, f"{label} ({units(label)})")


def grouped_means(data, label, group, title, caption, order=None):
    fig = go.Figure()
    for name, rows in data.groupby("Store"):
        fig.add_bar(
            x=rows.Group, y=rows.Value, name=name, marker_color=COLORS[name],
            customdata=rows.Days,
            hovertemplate="%{x}<br>%{y:" + number_format(label) +
                          "}<br>%{customdata} open days<extra>" + name + "</extra>",
        )
    if order:
        fig.update_xaxes(categoryorder="array", categoryarray=order)
    show(fig, title, caption, group, f"{label} per open day ({units(label)})", 390)


def temperature_scatter(data, field, label):
    fig = go.Figure()
    for name, rows in data.groupby("Store"):
        fig.add_scatter(
            x=rows.temp_high_c, y=rows[field], name=name, mode="markers",
            marker=dict(color=COLORS[name], size=6, opacity=0.52),
            text=rows.date.dt.strftime("%d %b %Y"),
            hovertemplate="%{text}<br>%{x:.1f} °C · %{y:" + number_format(label) + "}<extra>" + name + "</extra>",
        )
    show(fig, f"Temperature and {label.lower()}",
         "Each dot represents an open store on one day. Select a store in the legend to hide or show it.",
         "Daily high (°C)", f"{label} per open day ({units(label)})", 420)


def locations(stores, results, label):
    points = stores.merge(results, on="Store", how="inner")
    values = points["Selected period"].fillna(0).to_numpy()
    sizes = 12 + 18 * np.sqrt(values / max(values.max(), 1))
    fig = go.Figure(go.Scattermap(
        lat=points.latitude, lon=points.longitude, mode="markers",
        marker=dict(size=sizes, color=points.Store.map(COLORS).tolist(), opacity=0.87),
        text=points.store_name, customdata=points["Selected period"],
        hovertemplate="%{text}<br>" + label + " · %{customdata:" + number_format(label) + "}<extra></extra>",
    ))
    fig.update_layout(
        map=dict(style="carto-positron", zoom=9.55 if len(points) > 1 else 12,
                 center=dict(lat=points.latitude.mean(), lon=points.longitude.mean())),
        margin=dict(l=0, r=0, t=0, b=0), height=315, showlegend=False,
    )
    st.markdown("#### Niagara store locations")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "scrollZoom": False})
    st.caption(f"Larger circles indicate higher {label.lower()} in the selected period. Hover to see a store's total.")


def forecast_lines(table, grain, changed):
    fig = go.Figure()
    series = [("2025 actual", SLATE, "solid"), ("2026 forecast", TEAL, "solid")]
    if changed:
        series.append(("Typical 2026", ORANGE, "dot"))
    for column, color, style in series:
        fig.add_scatter(
            x=table.Period, y=table[column], name=column, mode="lines+markers",
            line=dict(color=color, width=2.7, dash=style), marker_size=5,
            hovertemplate="%{x}<br>%{y:$,.2f}<extra>" + column + "</extra>",
        )
    if grain == "Weekly":
        fig.update_xaxes(tickmode="array", tickvals=table.Period.iloc[::4].tolist())
        label = "Week of year (Monday to Sunday)"
        caption = "Weeks start on Monday. W01 and W53 include only days inside each year, so their lengths differ."
    else:
        label = "Calendar month"
        caption = "Where the green line sits above the grey line, expected 2026 sales exceed the same month in 2025."
    show(fig, "2025 actual sales and 2026 forecast", caption, label, "Total sales (CAD)", 395)
