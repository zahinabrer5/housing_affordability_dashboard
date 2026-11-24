from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import holoviews as hv
import hvplot.pandas
from bokeh.models import HoverTool, NumeralTickFormatter
from bokeh.models.widgets.tables import NumberFormatter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

pn.extension('tabulator')
hv.extension('bokeh')

# Keep every plot's pan/zoom ranges independent even when charts share dimension names ('avg_rent', 'city')
hv.opts.defaults(
    hv.opts.Curve(axiswise=True),
    hv.opts.Bars(axiswise=True),
    hv.opts.Points(axiswise=True),
    hv.opts.Labels(axiswise=True),
    hv.opts.HLine(axiswise=True),
    hv.opts.Overlay(axiswise=True),
)

df = pd.read_parquet('data/processed/tidy.parquet')
ZONES_PATH = Path('data/processed/zones.parquet')
zones_df = pd.read_parquet(ZONES_PATH) if ZONES_PATH.exists() else None

CITIES = sorted(df.city.unique())
MIN_YEAR, MAX_YEAR = int(df.year.min()), int(df.year.max())
BEDROOM_ORDER = ['Bachelor', '1 Bedroom', '2 Bedroom', '3 Bedroom +']

# Theme palette aligned with FastListTemplate accent='#3d8568' and green/orange/red alerts
ACCENT = '#3d8568'
ALERT_ORANGE = '#e69f00'
ALERT_RED = '#d9534f'
BEDROOM_PALETTE = ['#a3c9b8', '#68a68d', '#3d8568', '#1f4d3a']

CLUSTER_LABELS = {
    2: [
        'Lower rent / higher income',
        'Higher rent / lower income',
    ],
    3: [
        'Moderate rent / balanced',
        'High income, moderate-high rent',
        'High rent, stretched affordability',
    ],
}

# global filters
city = pn.widgets.MultiSelect(name='Cities', options=CITIES, value=CITIES[:4], size=8)
structure = pn.widgets.Select(name='Dwelling type', options=sorted(df.structure.unique()), value='Apartment + row')
bedroom = pn.widgets.Select(name='Bedrooms', options=BEDROOM_ORDER + ['Total'], value='2 Bedroom')
years = pn.widgets.IntRangeSlider(
    name='Years', start=MIN_YEAR, end=MAX_YEAR, value=(MIN_YEAR, MAX_YEAR), step=1
)
income = pn.widgets.IntInput(name='Your household income ($/year)', value=70000, step=5000, start=10000)

# the following ensures that the user input is preserved across browser reloads
if pn.state.location:
    pn.state.location.sync(city, {'value': 'city'})
    pn.state.location.sync(structure, {'value': 'structure'})
    pn.state.location.sync(bedroom, {'value': 'bedroom'})
    pn.state.location.sync(years, {'value': 'years'})
    pn.state.location.sync(income, {'value': 'income'})

# local filters
trend_mode = pn.widgets.RadioButtonGroup(
    name='Trend units', options=['$ per month', 'Index (first year = 100)'], value='$ per month'
)
cluster_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=95
)
cluster_k = pn.widgets.RadioButtonGroup(
    name='Clusters (k)', options=[2, 3], value=3, width=95, align='end'
)
cluster_highlight = pn.widgets.Select(
    name='Highlight cluster', options=['All'] + CLUSTER_LABELS[3], value='All', width=255
)
unit_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=110
)
swarm_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=110
)
afford_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=110
)


def _sync_cluster_options(event):
    opts = ['All'] + CLUSTER_LABELS[int(event.new)]
    new_val = cluster_highlight.value if cluster_highlight.value in opts else 'All'
    cluster_highlight.param.update(options=opts, value=new_val)


def _sync_year_selectors(event):
    lo, hi = int(event.new[0]), int(event.new[1])
    opts = list(range(lo, hi + 1))
    for w in (cluster_year, unit_year, swarm_year, afford_year):
        w.param.update(options=opts, value=min(max(w.value, lo), hi))


cluster_k.param.watch(_sync_cluster_options, 'value')
years.param.watch(_sync_year_selectors, 'value')


def subset(cities, structure, bedroom, years):
    return df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.bedroom == bedroom)
        & df.year.between(*years)
    ].dropna(subset=['avg_rent'])


def _beeswarm_offsets(values, y_span, max_offset=0.38, y_tol_frac=0.032, step=0.055):
    """Deterministic symmetric horizontal offsets so zone points do not overlap."""
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    if n <= 1:
        return np.zeros(n)

    y_tol = max(y_span * y_tol_frac, 30.0)
    order = np.argsort(vals)
    placed_x = np.zeros(n)
    placed_y = np.zeros(n)
    offsets = np.zeros(n)

    candidates = [0.0]
    m = 1
    while m * step <= max_offset:
        candidates.extend([m * step, -m * step])
        m += 1

    for k, idx in enumerate(order):
        y = vals[idx]
        chosen = 0.0
        if k > 0:
            found = False
            for cand in candidates:
                dy = np.abs(placed_y[:k] - y)
                dx = np.abs(placed_x[:k] - cand)
                if not np.any((dy / y_tol) ** 2 + (dx / (step * 0.95)) ** 2 < 1.0):
                    chosen = cand
                    found = True
                    break
            if not found:
                overlaps = [
                    np.sum(((np.abs(placed_y[:k] - y) / y_tol) ** 2
                            + (np.abs(placed_x[:k] - c) / (step * 0.95)) ** 2) < 1.0)
                    for c in candidates
                ]
                chosen = candidates[int(np.argmin(overlaps))]
        placed_x[k] = chosen
        placed_y[k] = y
        offsets[idx] = chosen
    return offsets


def _label_y_positions(frame, y_offset):
    """Place city labels above markers, flipping the lower city below when two points sit close together."""
    x_span = max(float(frame['median_family_income'].max() - frame['median_family_income'].min()), 1.0)
    y_span = max(float(frame['avg_rent'].max() - frame['avg_rent'].min()), 1.0)
    xs = frame['median_family_income'].to_numpy()
    ys = frame['avg_rent'].to_numpy()
    signs = np.ones(len(frame))

    for i in range(len(frame)):
        for j in range(i + 1, len(frame)):
            if abs(xs[i] - xs[j]) / x_span < 0.14 and abs(ys[i] - ys[j]) / y_span < 0.12:
                lower = i if ys[i] < ys[j] else j
                signs[lower] = -1.0
    return ys + signs * y_offset


# KPI cards (static summary statistics)
def kpis(cities, structure, bedroom, years, income, sel_year):
    d = subset(cities, structure, bedroom, years)
    if d.empty:
        return pn.pane.Markdown('No data for this selection.')
    last = d[d.year == d.year.max()]
    avg_rent = last.avg_rent.mean()
    n_over = int((d[d.year == sel_year].avg_rent * 12 / income * 100 > 30).sum())
    growth = (avg_rent / d[d.year == d.year.min()].avg_rent.mean() - 1) * 100
    return pn.Row(
        pn.indicators.Number(name=f'Average rent in {int(d.year.max())}', value=round(avg_rent), format='${value:,}'),
        pn.indicators.Number(
            name=f'Rent growth from {int(d.year.min())} to {int(d.year.max())}',
            value=round(growth, 1),
            format='{value}%',
            colors=[(10, 'green'), (20, 'orange'), (100, 'red')],
        ),
        pn.indicators.Number(
            name=f'Cities with rent above 30% of your income in {sel_year}',
            value=n_over,
            format='{value}',
            colors=[(0, 'green'), (max(len(last), 1), 'red')],
        ),
    )


# panel 1: trend
def trend(cities, structure, bedroom, years, mode):
    d = subset(cities, structure, bedroom, years).copy()
    if d.empty:
        return pn.pane.Markdown('No data for this selection.')
    if mode.startswith('Index'):
        d['value'] = d.groupby('city').avg_rent.transform(lambda s: s / s.iloc[0] * 100)
        ylabel = 'Rent index (first year = 100)'
    else:
        d['value'], ylabel = d.avg_rent, 'Average rent ($ per month)'
    return d.hvplot.line(
        x='year',
        y='value',
        by='city',
        ylabel=ylabel,
        xlabel='Year (October survey)',
        rot=25,
        title='1. Average rent over time',
        legend='right',
        height=425,
        width=800,
        hover_cols=['city'],
    ).opts(axiswise=True)


# panel 2: affordability bars with 30% alert
def afford(cities, structure, bedroom, sel_year, income):
    d = df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year == sel_year)
    ].dropna(subset=['avg_rent']).copy()
    if d.empty:
        return pn.pane.Markdown(f'No data for this selection in {sel_year}.')
    d['pct_of_income'] = d.avg_rent * 12 / income * 100
    d = d.sort_values('pct_of_income', ascending=False)
    bars = d.hvplot.bar(
        x='city',
        y='pct_of_income',
        color='pct_of_income',
        cmap=['green', 'orange', 'red'],
        clim=(15, 45),
        colorbar=False,
        ylabel='Rent as % of your income',
        xlabel='City',
        title=f'2. Rent as % of your income ({sel_year}); red line = 30% threshold',
        height=450,
        width=600,
        rot=30,
    ).opts(axiswise=True)
    return (bars * hv.HLine(30).opts(color='red', line_dash='dashed', axiswise=True)).opts(axiswise=True)


# panel 3: city-level K-means cluster scatter (income vs rent)
def cluster_scatter(cities, structure, bedroom, sel_year, k, highlight):
    d = df[
        (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year == sel_year)
    ].dropna(subset=['avg_rent', 'median_family_income']).copy().reset_index(drop=True)
    if d.empty:
        return pn.pane.Markdown(f'No data for this selection in {sel_year}.')
    if len(d) < k:
        return pn.pane.Markdown(f'Need at least {k} cities with data in {sel_year} for k={k} clustering.')

    X = StandardScaler().fit_transform(d[['median_family_income', 'avg_rent']])
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    d['raw_cluster'] = km.labels_

    sil_txt = ''
    if len(d) > k and len(np.unique(km.labels_)) > 1:
        sil_txt = f', sil={silhouette_score(X, km.labels_):.2f}'

    # Order clusters by ascending mean rent and map to descriptive regime labels
    labels_for_k = CLUSTER_LABELS[k]
    order = d.groupby('raw_cluster')['avg_rent'].mean().sort_values().index
    rank_map = {old: labels_for_k[i] for i, old in enumerate(order)}
    d['cluster'] = d['raw_cluster'].map(rank_map)
    d['rent_to_income_pct'] = d['rent_to_income'] * 100
    d['in_filter'] = np.where(d['city'].isin(cities), 'Yes', 'No')

    palette_colors = [ACCENT, ALERT_RED] if k == 2 else [ACCENT, ALERT_ORANGE, ALERT_RED]
    cluster_palette = dict(zip(labels_for_k, palette_colors))

    hover = HoverTool(tooltips=[
        ('City', '@city'),
        ('Cluster', '@cluster'),
        ('Median family income', '@median_family_income{$0,0}'),
        ('Avg rent', '@avg_rent{$0,0}/mo'),
        ('Rent / median income', '@rent_to_income_pct{0.1}%'),
        ('In city filter', '@in_filter'),
    ])

    layers = []
    for cname in labels_for_k:
        sub = d[d['cluster'] == cname]
        if sub.empty:
            continue
        is_active = (highlight == 'All') or (highlight == cname)
        pts = hv.Points(
            sub,
            kdims=['median_family_income', 'avg_rent'],
            vdims=['city', 'cluster', 'rent_to_income_pct', 'in_filter'],
            label=cname,
        ).opts(
            color=cluster_palette[cname],
            size=11 if is_active else 8,
            alpha=0.95 if is_active else 0.18,
            line_color='#222222' if is_active else '#999999',
            line_width=1.1 if is_active else 0.5,
            tools=[hover],
            axiswise=True,
        )
        layers.append(pts)

    y_span = float(d['avg_rent'].max() - d['avg_rent'].min())
    d['label_y'] = _label_y_positions(d, y_offset=max(y_span * 0.065, 42.0))
    label_df = d if highlight == 'All' else d[d['cluster'] == highlight]
    labels = hv.Labels(
        label_df, kdims=['median_family_income', 'label_y'], vdims=['city']
    ).opts(text_font_size='8pt', text_color='#222222', text_baseline='middle', axiswise=True)

    return (hv.Overlay(layers) * labels).opts(
        title=f'3. K-means clusters (k={k}, {sel_year}{sil_txt}, all {len(d)} cities)',
        xlabel='Median family income ($/year)',
        ylabel='Average rent ($ per month)',
        xformatter=NumeralTickFormatter(format='$0,0'),
        yformatter=NumeralTickFormatter(format='$0,0'),
        legend_position='bottom',
        legend_opts={'orientation': 'vertical', 'label_text_font_size': '8pt'},
        padding=0.18,
        height=500,
        width=600,
        axiswise=True,
    )


# panel 4: grouped bar chart of average rent by unit type
def unit_bars(cities, structure, sel_year):
    d = df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.year == sel_year)
        & df.bedroom.isin(BEDROOM_ORDER)
    ].dropna(subset=['avg_rent']).copy()
    if d.empty:
        return pn.pane.Markdown('No data for this selection.')

    # Preserve all 4 bedroom slots per city so order and colors stay consistent even when a unit type is missing
    sel_cities = sorted(d['city'].unique())
    grid = pd.MultiIndex.from_product([sel_cities, BEDROOM_ORDER], names=['city', 'bedroom'])
    d = d.set_index(['city', 'bedroom'])['avg_rent'].reindex(grid).reset_index()

    return d.hvplot.bar(
        x='city',
        y='avg_rent',
        by='bedroom',
        color=BEDROOM_PALETTE,
        xlabel='City',
        ylabel='Average rent ($ per month)',
        yformatter=NumeralTickFormatter(format='$0,0'),
        title=f'4. Average rent by unit type ({sel_year}, {structure})',
        legend='top',
        rot=90,
        height=500,
        width=800,
    ).opts(axiswise=True)


# panel 5: zone-level swarm plot with 30% affordable rent alert line
def zone_swarm(cities, structure, bedroom, sel_year, income):
    if zones_df is None:
        return pn.pane.Alert(
            '**Zone-level data not found (`data/processed/zones.parquet`).** '
            'Run `python main.py` to generate the zone dataset.',
            alert_type='warning',
            width=1050,
        )

    d = zones_df[
        zones_df.city.isin(cities)
        & (zones_df.structure == structure)
        & (zones_df.bedroom == bedroom)
        & (zones_df.year == sel_year)
    ].dropna(subset=['avg_rent']).copy()

    if d.empty:
        return pn.pane.Markdown(f'No zone-level data for this selection in {sel_year}.')

    affordable_rent = income * 0.30 / 12
    d['pct_of_income'] = d['avg_rent'] * 12 / income * 100
    d['above_limit'] = d['avg_rent'] > affordable_rent

    city_order = d.groupby('city')['avg_rent'].median().sort_values(ascending=False).index.tolist()
    city_to_idx = {c: i for i, c in enumerate(city_order)}
    y_span = float(d['avg_rent'].max() - d['avg_rent'].min())

    d['x_pos'] = np.nan
    for c in city_order:
        mask = d['city'] == c
        d.loc[mask, 'x_pos'] = city_to_idx[c] + _beeswarm_offsets(d.loc[mask, 'avg_rent'].to_numpy(), y_span)

    hover = HoverTool(tooltips=[
        ('City', '@city'),
        ('Zone', '@zone'),
        ('Avg rent', '@avg_rent{$0,0}/mo'),
        ('% of your income', '@pct_of_income{0.1}%'),
    ])

    layers = []
    for flag, label, color in [
        (False, 'Affordable (<= 30% income)', ACCENT),
        (True, 'Above 30% threshold', ALERT_RED),
    ]:
        sub = d[d['above_limit'] == flag]
        if sub.empty:
            continue
        layers.append(
            hv.Points(
                sub,
                kdims=['x_pos', 'avg_rent'],
                vdims=['city', 'zone', 'pct_of_income'],
                label=label,
            ).opts(
                color=color,
                size=8,
                alpha=0.88,
                line_color='white',
                line_width=0.6,
                tools=[hover],
                axiswise=True,
            )
        )

    hline = hv.HLine(affordable_rent).opts(color='red', line_dash='dashed', line_width=1.8, axiswise=True)
    n_above = int(d['above_limit'].sum())
    y_lo = min(float(d['avg_rent'].min()), affordable_rent) * 0.90
    y_hi = max(float(d['avg_rent'].max()), affordable_rent) * 1.07

    return (hv.Overlay(layers) * hline).opts(
        title=(
            f'5. Zone-level rents ({sel_year}, {bedroom}); '
            f'red line = 30% threshold (${affordable_rent:,.0f}/mo) — {n_above}/{len(d)} zones above'
        ),
        xlabel='City (each dot = 1 CMHC survey zone)',
        ylabel='Average rent ($ per month)',
        yformatter=NumeralTickFormatter(format='$0,0'),
        xticks=[(i, c) for i, c in enumerate(city_order)],
        xrotation=25,
        xlim=(-0.6, len(city_order) - 0.4),
        ylim=(y_lo, y_hi),
        legend_position='top_right',
        height=400,
        width=1050,
        axiswise=True,
    )


# panel 6: sortable table
def table(cities, structure, bedroom, years):
    #d = subset(cities, structure, bedroom, years)[
    #    ['city', 'year', 'avg_rent', 'median_family_income', 'rent_to_income', 'is_imputed']
    #]
    d = df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year.between(*years))
    ].dropna(subset=['avg_rent'])[
        ['city', 'year', 'structure', 'bedroom', 'avg_rent', 'median_family_income', 'rent_to_income', 'is_imputed']
    ]
    d = d.rename(columns={
        'city': 'City',
        'year': 'Year',
        'structure': 'Dwelling type',
        'bedroom': 'Bedrooms',
        'avg_rent': 'Avg rent ($/mo)',
        'median_family_income': 'Median family income ($)',
        'rent_to_income': 'Rent-to-income ratio',
        'is_imputed': 'Imputed?',
    })
    formatters = {
        'Year': NumberFormatter(format='0'),
        'Avg rent ($/mo)': NumberFormatter(format='$0,0'),
        'Median family income ($)': NumberFormatter(format='$0,0'),
        'Rent-to-income ratio': NumberFormatter(format='0.0%'),
    }
    return pn.widgets.Tabulator(
        d, height=400, width=400, show_index=False, disabled=True, formatters=formatters
    )


kpi_pane = pn.bind(kpis, city, structure, bedroom, years, income, afford_year)
trend_pane = pn.Column(trend_mode, pn.bind(trend, city, structure, bedroom, years, trend_mode))
bar_pane = pn.Column(afford_year, pn.bind(afford, city, structure, bedroom, afford_year, income))
cluster_pane = pn.Column(
    pn.Row(cluster_year, cluster_k, cluster_highlight),
    pn.bind(cluster_scatter, city, structure, bedroom, cluster_year, cluster_k, cluster_highlight),
)
unit_pane = pn.Column(unit_year, pn.bind(unit_bars, city, structure, unit_year))
swarm_pane = pn.Column(swarm_year, pn.bind(zone_swarm, city, structure, bedroom, swarm_year, income))
table_pane = pn.bind(table, city, structure, bedroom, years)


template = pn.template.FastListTemplate(
    title='Canadian Rental Affordability',
    sidebar=[
        pn.pane.Markdown('### Global filters\nThese filters impact every panel.'),
        city,
        structure,
        bedroom,
        years,
        income,
    ],
    main=[
        kpi_pane,
        pn.Row(trend_pane, bar_pane),
        pn.Row(cluster_pane, unit_pane),
        pn.Row(swarm_pane, pn.Column(
            pn.pane.Markdown("### 6. Data table"),
            table_pane
        )),
    ],
    accent=ACCENT,
)
template.servable()
