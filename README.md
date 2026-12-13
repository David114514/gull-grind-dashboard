# Gull & Grind Sales Dashboard

Explore four years of daily sales at five cafés in Niagara and plan for 2026. With typical weather, the forecast is **CAD 3,970,600** across the chain, up **5.4%** from recorded 2025 sales. July is the busiest forecast month at **CAD 513,949**.

## Run the app

Open the repository in GitHub Codespaces and run these commands from the project root.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the forwarded port **8501**. The app starts with all five stores and 2025 selected. Use the sidebar to change stores, dates and the historical measure. Amounts are in Canadian dollars. A customer means one transaction.

## How to use each page

| Page | What to look for |
| --- | --- |
| Overview | Compare four operating measures with the same period a year earlier. Check store totals, averages and locations. The earlier period includes Niagara Falls only after its opening. |
| Trends | Switch between daily, weekly and monthly totals. Open the table to download the numbers. |
| Patterns | Compare average open days by weekday, month, holiday, festival or Brock term. Hover for sample sizes. |
| Weather | Narrow the temperature range, inspect store-level slopes and compare rain with dry weather. Snow is excluded from that comparison. |
| Efficiency | Track the average purchase and transactions per paid hour. Compare promotions with ordinary days at the same store on the same weekday. The combined view weights weekdays by promotion counts. |
| 2026 forecast | Select stores and compare full-year 2025 actuals with 2026 projections by month or week. Change summer highs or the chance of rain. Set both sliders to zero for typical weather. Download the daily values for the selection. |
| About the data | Check closures, missing readings and coverage by store. |

## Forecast method and model fit

Each store has separate least-squares regressions for log daily sales and log customer counts. This lets weekends, weather, promotions, holidays and festivals have different effects at each store. The models also account for month and year. Brock uses the academic calendar. Temperature effects can change above 12 °C and 25 °C and on very cold days.

The model sets aside unusually low traffic in January and February 2022. It allows for a lower Downtown traffic level from October 2024 and a start-up period at Niagara Falls through July 2024. Historical charts still include these dates.

| Store | Open days fitted | Sales R² | Assumed traffic growth | 2026 sales (CAD) |
| --- | ---: | ---: | ---: | ---: |
| Downtown | 1,379 | 0.788 | 4.7% | 971,114.18 |
| Port Dalhousie | 854 | 0.938 | 2.8% | 383,628.14 |
| Niagara-on-the-Lake | 1,397 | 0.933 | 2.8% | 888,499.20 |
| Brock Campus | 941 | 0.928 | 3.5% | 827,664.15 |
| Niagara Falls | 591 | 0.946 | 0.0% | 899,694.67 |

R² measures how much of the variation in historical daily sales the fitted dollar values explain. For example, 0.788 means 78.8%. To convert log predictions to average dollars, the model multiplies by the mean ratio of observed sales to exponentiated fitted values.

- **Growth and prices.** Forecasts start at the 2025 sales level. Growth comes from the annualized change in adjusted customer counts from 2023 to 2025. Niagara Falls has only one full year, so its traffic is held flat. The model multiplies sales by 1.03 once from April 1, 2026. It does not extend historical price growth.
- **Weather.** For each date the model averages regional highs and rain and snow frequencies from 2022–2025 within seven calendar days on either side. It weights dry, rainy and snowy sales by those probabilities. The sliders change June–August only.
- **Calendar.** The supplied 2026 schedule determines closures, promotions, holidays, festivals and the Brock term. All 276 closed store-days receive zero sales. Each Monday–Sunday week is clipped at the year boundary.

### Historical check

Fitting through 2024 and predicting 2025 with typical weather gave a **6.93% mean absolute weekly percentage error** across 185 store-weeks. Each store-week with positive sales and complete till readings counted equally. Niagara Falls lacked early 2024 history, so the check covers the other four stores. Port Dalhousie had the highest error at 11.25%. The actual 2026 error is unknown.

## Closed days and missing values

The three CSV files in `data/` are the simulated ECON 2P36 course data. The historical file contains 6,438 store-days.

- The 1,111 closed store-days contribute zero to totals and are excluded from averages and models. Port Dalhousie closes November through March. Niagara Falls opened May 17, 2024.
- Eight open store-days lack customer counts and all four sales values. The app omits those readings and the corresponding hours from productivity calculations. Recorded sales totals can be slightly low. Ratios use matching sums across valid open days.
- Thirty missing temperature entries represent seven regional dates. The app fills each gap by linear interpolation between nearby dates. Blank holiday and festival fields mean no event.

## Reproduce the forecast

Run `python forecast.py` to regenerate [forecast_2026.csv](forecast_2026.csv) for all stores with typical weather. It contains 1,825 rows in calendar order. The sliders never overwrite this file. Run `python checks.py` to check the export, scenarios and app pages.

## AI-use statement

I used OpenAI ChatGPT (Codex) to help inspect the course data, develop the Python and Streamlit code, design the store-level forecast, run checks, draft this README and set up the GitHub repository. The analysis uses only the three supplied CSV files.
