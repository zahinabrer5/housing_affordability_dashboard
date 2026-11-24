import pandas as pd
import panel as pn
import holoviews as hv
import hvplot.pandas  # noqa: registers .hvplot

pn.extension("tabulator")
hv.extension("bokeh")

df = pd.read_parquet("data/processed/tidy.parquet")
CITIES = sorted(df.city.unique())

# ---------- GLOBAL filters (sidebar: affect every panel) ----------
city = pn.widgets.MultiSelect(name="Cities", options=CITIES, value=CITIES[:4], size=8)
structure = pn.widgets.Select(name="Dwelling type", options=sorted(df.structure.unique()), value="Apartment + row")
bedroom = pn.widgets.Select(name="Bedrooms", options=["Bachelor", "1 Bedroom", "2 Bedroom", "3 Bedroom +", "Total"], value="2 Bedroom")
years = pn.widgets.IntRangeSlider(name="Years", start=int(df.year.min()), end=int(df.year.max()),
                                  value=(int(df.year.min()), int(df.year.max())), step=1)
income = pn.widgets.IntInput(name="Your household income ($/year)", value=70000, step=5000, start=10000)

# ---------- LOCAL filter (inside the trend panel) ----------
trend_mode = pn.widgets.RadioButtonGroup(name="Trend units", options=["$ per month", "Index (first year = 100)"], value="$ per month")

def subset(cities, structure, bedroom, years):
    return df[df.city.isin(cities) & (df.structure == structure) & (df.bedroom == bedroom)
              & df.year.between(*years)].dropna(subset=["avg_rent"])

# ---------- KPI cards (static summary statistics) ----------
def kpis(cities, structure, bedroom, years, income):
    d = subset(cities, structure, bedroom, years)
    if d.empty:
        return pn.pane.Markdown("No data for this selection.")
    last = d[d.year == d.year.max()]
    avg_rent = last.avg_rent.mean()
    n_over = int((last.avg_rent * 12 / income * 100 > 30).sum())
    growth = (avg_rent / d[d.year == d.year.min()].avg_rent.mean() - 1) * 100
    return pn.Row(
        pn.indicators.Number(name=f"Avg rent {int(d.year.max())}", value=round(avg_rent), format="${value:,}"),
        pn.indicators.Number(name="Rent growth over period", value=round(growth, 1), format="{value}%",
                             colors=[(10, "green"), (20, "orange"), (100, "red")]),
        pn.indicators.Number(name="Cities above 30% of your income", value=n_over, format="{value}",
                             colors=[(0, "green"), (len(last), "red")]),
    )

# ---------- Panel 1: trend ----------
def trend(cities, structure, bedroom, years, mode):
    d = subset(cities, structure, bedroom, years).copy()
    if d.empty:
        return pn.pane.Markdown("No data for this selection.")
    if mode.startswith("Index"):
        d["value"] = d.groupby("city").avg_rent.transform(lambda s: s / s.iloc[0] * 100)
        ylabel = "Rent index (first year = 100)"
    else:
        d["value"], ylabel = d.avg_rent, "Average rent ($ per month)"
    return d.hvplot.line(x="year", y="value", by="city", ylabel=ylabel, xlabel="Year (October survey)",
                         title="1. Average rent over time", legend="right", height=300, width=520,
                         hover_cols=["city"])

# ---------- Panel 2: affordability bars with 30% alert ----------
def afford(cities, structure, bedroom, years, income):
    d = subset(cities, structure, bedroom, years)
    if d.empty:
        return pn.pane.Markdown("No data for this selection.")
    last = d[d.year == d.year.max()].copy()
    last["pct_of_income"] = last.avg_rent * 12 / income * 100
    last = last.sort_values("pct_of_income", ascending=False)
    bars = last.hvplot.bar(x="city", y="pct_of_income", color="pct_of_income", cmap=["green", "orange", "red"],
                           clim=(15, 45), colorbar=False, ylabel="Rent as % of your income", xlabel="City",
                           title=f"2. Rent as % of your income ({int(last.year.max())}); red line = 30% threshold",
                           height=300, width=520, rot=30)
    return bars * hv.HLine(30).opts(color="red", line_dash="dashed")

# ---------- Panel 3: sortable table ----------
def table(cities, structure, bedroom, years):
    d = subset(cities, structure, bedroom, years)[["city", "year", "avg_rent", "median_family_income", "rent_to_income", "is_imputed"]]
    d = d.rename(columns={"avg_rent": "Avg rent ($/mo)", "median_family_income": "Median family income ($)",
                          "rent_to_income": "Rent-to-income", "is_imputed": "Imputed?"})
    return pn.widgets.Tabulator(d, height=300, width=520, show_index=False, disabled=True)

kpi_pane   = pn.bind(kpis, city, structure, bedroom, years, income)
trend_pane = pn.Column(trend_mode, pn.bind(trend, city, structure, bedroom, years, trend_mode))
bar_pane   = pn.bind(afford, city, structure, bedroom, years, income)
table_pane = pn.bind(table, city, structure, bedroom, years)

template = pn.template.FastListTemplate(
    title="Canadian Rental Affordability",
    sidebar=[pn.pane.Markdown("### Global filters\nThese change every panel."), city, structure, bedroom, years, income],
    main=[kpi_pane, pn.Row(trend_pane, bar_pane), pn.Row(table_pane)],
    accent="#2a6f97",
)
template.servable()
