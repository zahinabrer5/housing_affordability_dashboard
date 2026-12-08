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

# Mobile-friendly CSS: prevent horizontal page overflow and tighten padding on phones
MOBILE_CSS = """
html, body {
    overflow-x: hidden;
}
@media (max-width: 768px) {
    .card-margin {
        margin: 4px !important;
        padding: 8px !important;
    }
    #main {
        padding: 6px !important;
    }
}
"""

pn.extension('tabulator', raw_css=[MOBILE_CSS])
hv.extension('bokeh')

# Keep every plot's pan/zoom ranges independent and avoid hijacking phone touch-scroll
hv.opts.defaults(
    hv.opts.Curve(axiswise=True, active_tools=[]),
    hv.opts.Bars(axiswise=True, active_tools=[]),
    hv.opts.Points(axiswise=True, active_tools=[]),
    hv.opts.Labels(axiswise=True),
    hv.opts.HLine(axiswise=True),
    hv.opts.Overlay(axiswise=True, active_tools=[]),
)

df = pd.read_parquet('data/processed/tidy.parquet')
ZONES_PATH = Path('data/processed/zones.parquet')
zones_df = pd.read_parquet(ZONES_PATH) if ZONES_PATH.exists() else None

# TODO: add language toggle
lang_toggle = pn.widgets.RadioButtonGroup(options=['EN', 'FR'], value='EN')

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

# global filters (stretch_width so sidebar fits cleanly on phones)
city = pn.widgets.MultiChoice(
    name='Cities', options=CITIES, value=CITIES[:4], sizing_mode='stretch_width'
)
structure = pn.widgets.Select(
    name='Dwelling type',
    options=sorted(df.structure.unique()),
    value='Apartment + row',
    sizing_mode='stretch_width',
)
bedroom = pn.widgets.Select(
    name='Bedrooms',
    options=BEDROOM_ORDER + ['Total'],
    value='2 Bedroom',
    sizing_mode='stretch_width',
)
years = pn.widgets.IntRangeSlider(
    name='Years',
    start=MIN_YEAR,
    end=MAX_YEAR,
    value=(MIN_YEAR, MAX_YEAR),
    step=1,
    sizing_mode='stretch_width',
)
income = pn.widgets.IntInput(
    name='Your household income (CAD/year)',
    value=70000,
    step=5000,
    start=10000,
    sizing_mode='stretch_width',
)
reset_btn = pn.widgets.Button(
    name='Reset Filters',
    color='danger',
)


def reset_filters(event):
    city.value = CITIES[:4]
    structure.value = 'Apartment + row'
    bedroom.value = '2 Bedroom'
    years.value = (MIN_YEAR, MAX_YEAR)
    income.value=70000


reset_btn.on_click(reset_filters)

# the following ensures that the user input is preserved across browser reloads
if pn.state.location:
    pn.state.location.sync(city, {'value': 'city'})
    pn.state.location.sync(structure, {'value': 'structure'})
    pn.state.location.sync(bedroom, {'value': 'bedroom'})
    pn.state.location.sync(years, {'value': 'years'})
    pn.state.location.sync(income, {'value': 'income'})

# local filters
trend_mode = pn.widgets.RadioButtonGroup(
    name='Trend units',
    options=['$ per month', 'Index (first year = 100)'],
    value='$ per month',
    sizing_mode='stretch_width',
    max_width=340,
)
cluster_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=90
)
# changing "widgets" to "ui" will show the name, but also changes the styling...
cluster_k = pn.widgets.RadioButtonGroup(
    name='Clusters (k)', options=[2, 3], value=3, width=90, align='end'
)
cluster_highlight = pn.widgets.Select(
    name='Highlight cluster',
    options=['All'] + CLUSTER_LABELS[3],
    value='All',
    sizing_mode='stretch_width',
    min_width=180,
    max_width=280,
)
unit_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=105
)
swarm_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=105
)
afford_year = pn.widgets.Select(
    name='Year', options=list(range(MIN_YEAR, MAX_YEAR + 1)), value=MAX_YEAR, width=105
)


# ensure "Highlight cluster" dropdown values are synced with k-value cluster labels
def _sync_cluster_options(event):
    opts = ['All'] + CLUSTER_LABELS[int(event.new)]
    new_val = cluster_highlight.value if cluster_highlight.value in opts else 'All'
    cluster_highlight.param.update(options=opts, value=new_val)


# ensure year dropdowns are synced with the user-inputted year range
def _sync_year_selectors(event):
    lo, hi = int(event.new[0]), int(event.new[1])
    opts = list(range(lo, hi + 1))
    for w in (cluster_year, unit_year, swarm_year, afford_year):
        w.param.update(options=opts, value=min(max(w.value, lo), hi))


cluster_k.param.watch(_sync_cluster_options, 'value')
years.param.watch(_sync_year_selectors, 'value')


def _panel_card(*items, basis=440, grow=1):
    """Responsive card that sits side-by-side on desktop and stacks 100% wide on phones."""
    return pn.Column(
        *items,
        sizing_mode='stretch_width',
        styles={
            'flex': f'{grow} 1 {basis}px',
            'min-width': '0',
            'max-width': '100%',
            'box-sizing': 'border-box',
        },
    )


def _panel_header(title, subtitle=None):
    """Wrapping Markdown header so long dynamic titles never clip on narrow phone screens."""
    md = f'## {title}'
    if subtitle:
        md += f'\n<span style="font-size:1em; color:#555;">{subtitle}</span>'
        #md += f'\n#### {subtitle}'
    return pn.pane.Markdown(md, sizing_mode='stretch_width', margin=(0, 0, 4, 0))


def _responsive_row(*cards):
    """Wrapping row container for responsive panel pairs."""
    return pn.FlexBox(
        *cards,
        flex_wrap='wrap',
        align_items='stretch',
        sizing_mode='stretch_width',
        styles={'gap': '16px'},
    )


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


# the horizon parameter defines how many years to forecast
def _holt_forecast_series(yrs, vals, horizon=3, alpha=0.8, beta=0.2):
    y = np.asarray(vals, dtype=float)
    x = np.asarray(yrs, dtype=int)
    if len(y) < 2:
        return [], []

    level = y[0]
    trend = y[1] - y[0]
    for t in range(1, len(y)):
        prev_level = level
        # apply equations for Holt Linear Trend Exponential Smoothing 
        level = alpha * y[t] + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend

    last_x = int(x[-1])
    last_y = float(y[-1])
    f_x = [last_x] + [last_x + h for h in range(1, horizon + 1)]
    f_y = [last_y] + [max(0.0, level + h * trend) for h in range(1, horizon + 1)]
    return f_x, f_y


# KPI cards (static summary statistics)
def kpis(cities, structure, bedroom, years, income, sel_year):
    d = subset(cities, structure, bedroom, years)
    if d.empty:
        return pn.pane.Markdown('No data for this selection.', sizing_mode='stretch_width')
    last = d[d.year == d.year.max()]
    avg_rent = last.avg_rent.mean()
    n_over = int((d[d.year == sel_year].avg_rent * 12 / income * 100 > 30).sum())
    growth = (avg_rent / d[d.year == d.year.min()].avg_rent.mean() - 1) * 100

    kpi_style = {
        'flex': '1 1 200px',
        'min-width': '0',
        'max-width': '100%',
        'padding': '8px 12px',
        'border': '1px solid #e6e6e6',
        'border-radius': '8px',
    }
    return pn.FlexBox(
        pn.indicators.Number(
            name=f'Average rent in {int(d.year.max())}',
            value=round(avg_rent),
            format='${value:,}',
            font_size='28pt',
            title_size='11pt',
            sizing_mode='stretch_width',
            styles=kpi_style,
        ),
        pn.indicators.Number(
            name=f'Rent growth ({int(d.year.min())}-{int(d.year.max())})',
            value=round(growth, 1),
            format='{value}%',
            colors=[(10, 'green'), (20, 'orange'), (100, 'red')],
            font_size='28pt',
            title_size='11pt',
            sizing_mode='stretch_width',
            styles=kpi_style,
        ),
        pn.indicators.Number(
            name=f'Cities > 30% of your income ({sel_year})',
            value=n_over,
            format='{value}',
            colors=[(0, 'green'), (max(len(last), 1), 'red')],
            font_size='28pt',
            title_size='11pt',
            sizing_mode='stretch_width',
            styles=kpi_style,
        ),
        flex_wrap='wrap',
        sizing_mode='stretch_width',
        styles={'gap': '12px'},
    )


# panel 1: trend + Holt linear forecast
def trend(cities, structure, bedroom, years, mode, horizon=3):
    d = subset(cities, structure, bedroom, years).sort_values(['city', 'year']).copy()
    if d.empty:
        return pn.pane.Markdown('No data for this selection.', sizing_mode='stretch_width')

    if mode.startswith('Index'):
        d['value'] = d.groupby('city').avg_rent.transform(lambda s: s / s.iloc[0] * 100)
        ylabel = 'Rent index (first year = 100)'
        yfmt = '0,0'
        val_fmt = '{0.1f}'
    else:
        d['value'], ylabel = d.avg_rent, 'Average rent ($/mo)'
        yfmt = '$0,0'
        val_fmt = '{$0,0}'

    palette = hv.Cycle('Category10').values
    obs_hover = HoverTool(tooltips=[
        ('City', '@city'),
        ('Year', '@year{0}'),
        ('Value', f'@value{val_fmt}'),
        ('Type', 'Observed'),
    ])
    fc_hover = HoverTool(tooltips=[
        ('City', '@city'),
        ('Year', '@year{0}'),
        ('Forecast', f'@value{val_fmt}'),
        ('Type', 'Holt forecast'),
    ])

    layers = []
    city_list = sorted(d['city'].unique())
    for i, c in enumerate(city_list):
        col = palette[i % len(palette)]
        sub = d[d['city'] == c].assign(series_type='Observed')

        obs_curve = hv.Curve(
            sub,
            kdims=['year'],
            vdims=['value', 'city', 'series_type'],
            label=c,
        ).opts(
            color=col,
            line_width=2.2,
            line_dash='solid',
            tools=[obs_hover],
            axiswise=True,
        )
        layers.append(obs_curve)

        f_yrs, f_vals = _holt_forecast_series(sub['year'], sub['value'], horizon=horizon)
        if f_yrs:
            fc_df = pd.DataFrame({
                'year': f_yrs,
                'value': f_vals,
                'city': c,
                'series_type': 'Holt forecast',
            })
            fc_curve = hv.Curve(
                fc_df,
                kdims=['year'],
                vdims=['value', 'city', 'series_type'],
                label=f'{c} (forecast)',
            ).opts(
                color=col,
                line_width=2.2,
                line_dash='dotted',
                tools=[fc_hover],
                axiswise=True,
            )
            layers.append(fc_curve)

    # Set x-axis ticks to integer years across both observed and forecast range
    all_years = sorted(set(d['year'].astype(int)).union(
        *[range(int(d['year'].max()) + 1, int(d['year'].max()) + horizon + 1)]
    ))

    plot = hv.Overlay(layers).opts(
        title='',
        xlabel='Year (October survey; dotted = Holt forecast)',
        ylabel=ylabel,
        xformatter=NumeralTickFormatter(format='0'),
        yformatter=NumeralTickFormatter(format=yfmt),
        xticks=all_years,
        xrotation=25,
        legend_position='right',
        height=675,
        responsive=True,
        toolbar='above',
        active_tools=[],
        axiswise=True,
    )
    return pn.Column(
        _panel_header('1. Average rent over time', 'Solid = historical data, dotted = Holt linear forecast'),
        pn.pane.HoloViews(plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
    )


# panel 2: affordability bars with 30% alert
def afford(cities, structure, bedroom, sel_year, income):
    d = df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year == sel_year)
    ].dropna(subset=['avg_rent']).copy()
    if d.empty:
        return pn.pane.Markdown(f'No data for this selection in {sel_year}.', sizing_mode='stretch_width')
    d['pct_of_income'] = d.avg_rent * 12 / income * 100
    d = d.sort_values('pct_of_income', ascending=False)
    max_pct_income = d.head(1)['pct_of_income'].item()
    d = d.rename(columns={'pct_of_income': '% of income'})
    bars = d.hvplot.bar(
        x='city',
        y='% of income',
        color='% of income',
        cmap=['green', 'orange', 'red'],
        clim=(15, 45),
        colorbar=True,
        ylabel='Rent as % of your income',
        ylim=(0, max(30, max_pct_income) + 5),
        xlabel='City',
        title='',
        height=300,
        responsive=True,
        rot=45,
    ).opts(axiswise=True, active_tools=[])
    plot = (bars * hv.HLine(30).opts(color='red', line_dash='dashed', axiswise=True)).opts(
        axiswise=True, responsive=True, height=650, toolbar='above', active_tools=[]
    )
    return pn.Column(
        _panel_header(
            f'2. Rent as % of your income ({sel_year})',
            'Red dashed line = 30% affordability threshold; Red bars = expensive cities, yellow bars = moderate, green bars = affordable cities',
        ),
        pn.pane.HoloViews(plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
    )


# panel 3: city-level K-means cluster scatter (income vs rent)
def cluster_scatter(cities, structure, bedroom, sel_year, k, highlight):
    d = df[
        (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year == sel_year)
    ].dropna(subset=['avg_rent', 'median_family_income']).copy().reset_index(drop=True)
    if d.empty:
        return pn.pane.Markdown(f'No data for this selection in {sel_year}.', sizing_mode='stretch_width')
    if len(d) < k:
        return pn.pane.Markdown(
            f'Need at least {k} cities with data in {sel_year} for k={k} clustering.',
            sizing_mode='stretch_width',
        )

    X = StandardScaler().fit_transform(d[['median_family_income', 'avg_rent']])
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    d['raw_cluster'] = km.labels_

    sil_txt = ''
    if len(d) > k and len(np.unique(km.labels_)) > 1:
        sil_txt = f', silhouette={silhouette_score(X, km.labels_):.2f}'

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

    plot = (hv.Overlay(layers) * labels).opts(
        title='',
        xlabel='Median family income ($/year)',
        ylabel='Average rent ($/mo)',
        xformatter=NumeralTickFormatter(format='$0,0'),
        yformatter=NumeralTickFormatter(format='$0,0'),
        xrotation=35,
        legend_position='bottom',
        legend_opts={'orientation': 'vertical', 'label_text_font_size': '8pt'},
        padding=0.18,
        height=500,
        responsive=True,
        toolbar='above',
        active_tools=[],
        axiswise=True,
    )
    return pn.Column(
        _panel_header(f'3. K-means clusters (k={k}, {sel_year})', f'All {len(d)} cities{sil_txt}'),
        pn.pane.HoloViews(plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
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
        return pn.pane.Markdown('No data for this selection.', sizing_mode='stretch_width')

    # Preserve all 4 bedroom slots per city so order and colors stay consistent even when a unit type is missing
    sel_cities = sorted(d['city'].unique())
    grid = pd.MultiIndex.from_product([sel_cities, BEDROOM_ORDER], names=['city', 'bedroom'])
    d = d.set_index(['city', 'bedroom'])['avg_rent'].reindex(grid).reset_index()

    plot = d.hvplot.bar(
        x='city',
        y='avg_rent',
        by='bedroom',
        color=BEDROOM_PALETTE,
        xlabel='City',
        ylabel='Average rent ($/mo)',
        yformatter=NumeralTickFormatter(format='$0,0'),
        title='',
        legend='top',
        rot=90,
        height=500,
        responsive=True,
    ).opts(axiswise=True, toolbar='above', active_tools=[])
    return pn.Column(
        _panel_header(f'4. Average rent by unit type ({sel_year})', f'Dwelling type selected = {structure}'),
        pn.pane.HoloViews(plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
    )


# panel 5: zone-level swarm plot with 30% affordable rent alert line
def zone_swarm(cities, structure, bedroom, sel_year, income):
    if zones_df is None:
        return pn.pane.Alert(
            '**Zone-level data not found (`data/processed/zones.parquet`).** '
            'Run `python main.py` to generate the zone dataset.',
            alert_type='warning',
            sizing_mode='stretch_width',
        )

    d = zones_df[
        zones_df.city.isin(cities)
        & (zones_df.structure == structure)
        & (zones_df.bedroom == bedroom)
        & (zones_df.year == sel_year)
    ].dropna(subset=['avg_rent']).copy()

    if d.empty:
        return pn.pane.Markdown(
            f'No zone-level data for this selection in {sel_year}.',
            sizing_mode='stretch_width',
        )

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

    min_rent_threshold = d['avg_rent'].min() + 100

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
        (False, 'Most affordable (min. avg. rent + $100)', 'orange'),
    ]:
        # select the most affordable data points if the color is orange, otherwise use the flag
        sub = d[d['avg_rent'] <= min_rent_threshold] if color == 'orange' else d[d['above_limit'] == flag]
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

    plot = (hv.Overlay(layers) * hline).opts(
        title='',
        xlabel='City (each dot = 1 CMHC survey zone)',
        ylabel='Average rent ($/mo)',
        yformatter=NumeralTickFormatter(format='$0,0'),
        xticks=[(i, c) for i, c in enumerate(city_order)],
        xrotation=45,
        xlim=(-0.6, len(city_order) - 0.4),
        ylim=(y_lo, y_hi),
        legend_position='bottom',
        height=500,
        responsive=True,
        toolbar='above',
        active_tools=[],
        axiswise=True,
    )
    return pn.Column(
        _panel_header(
            f'5. Zone-level rents ({sel_year}, {bedroom})',
            f'Red dashed line = 30% threshold (${affordable_rent:,.0f}/mo) - {n_above}/{len(d)} zones above. Each "zone" is a part of a city, representing a CMHC survey zone in the city.',
        ),
        pn.pane.HoloViews(plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
    )


# panel 6: sortable table
def table(cities, structure, bedroom, years):
    d = df[
        df.city.isin(cities)
        & (df.structure == structure)
        & (df.bedroom == bedroom)
        & (df.year.between(*years))
    ].dropna(subset=['avg_rent'])[
        ['city', 'year', 'structure', 'bedroom', 'avg_rent', 'median_family_income', 'rent_to_income', 'is_imputed']
    ]
    # filter out the top 3 and worst 3 renting cities (use average rent-to-income ratio as the metric)
    city_avg = (d.groupby('city', as_index=False)['rent_to_income']
        .mean()
        .rename(columns={'rent_to_income': 'mean_rent_to_income'})
        .sort_values('mean_rent_to_income', ascending=True))
    top5 = city_avg.head(3)
    worst5 = city_avg.iloc[::-1].head(3)
    top5 = top5.rename(columns={
        'city': 'City',
        'mean_rent_to_income': 'Average rent-to-income ratio',
    })
    worst5 = worst5.rename(columns={
        'city': 'City',
        'mean_rent_to_income': 'Average rent-to-income ratio',
    })
    '''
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
    '''
    formatters = {
        #'Year': NumberFormatter(format='0'),
        #'Avg rent ($/mo)': NumberFormatter(format='$0,0'),
        #'Median family income ($)': NumberFormatter(format='$0,0'),
        'Average rent-to-income ratio': NumberFormatter(format='0.0%'),
    }
    return pn.Column(
        pn.pane.Markdown('### Top 3 affordable cities'),
        pn.widgets.Tabulator(
            top5,
            height=200,
            sizing_mode='stretch_width',
            layout='fit_data',
            #pagination='local',
            #page_size=10,
            show_index=False,
            disabled=True,
            formatters=formatters,
        ),
        pn.pane.Markdown('### Top 3 expensive cities'),
        pn.widgets.Tabulator(
            worst5,
            height=200,
            sizing_mode='stretch_width',
            layout='fit_data',
            #pagination='local',
            #page_size=10,
            show_index=False,
            disabled=True,
            formatters=formatters,
        ),
    )


kpi_pane = pn.panel(
    pn.bind(kpis, city, structure, bedroom, years, income, afford_year),
    sizing_mode='stretch_width',
)
trend_pane = _panel_card(
    trend_mode,
    pn.panel(pn.bind(trend, city, structure, bedroom, years, trend_mode), sizing_mode='stretch_width'),
    basis=440,
    grow=1,
)
bar_pane = _panel_card(
    afford_year,
    pn.panel(pn.bind(afford, city, structure, bedroom, afford_year, income), sizing_mode='stretch_width'),
    basis=440,
    grow=1,
)
cluster_controls = pn.FlexBox(
    cluster_year,
    cluster_k,
    cluster_highlight,
    flex_wrap='wrap',
    align_items='end',
    sizing_mode='stretch_width',
    styles={'gap': '8px'},
)
cluster_pane = _panel_card(
    cluster_controls,
    pn.panel(
        pn.bind(cluster_scatter, city, structure, bedroom, cluster_year, cluster_k, cluster_highlight),
        sizing_mode='stretch_width',
    ),
    basis=440,
    grow=1,
)
unit_pane = _panel_card(
    unit_year,
    pn.panel(pn.bind(unit_bars, city, structure, unit_year), sizing_mode='stretch_width'),
    basis=440,
    grow=1,
)
swarm_pane = _panel_card(
    swarm_year,
    pn.panel(pn.bind(zone_swarm, city, structure, bedroom, swarm_year, income), sizing_mode='stretch_width'),
    basis=520,
    grow=2,
)
table_pane = _panel_card(
    _panel_header('6. Data table', 'Taking the average rent-to-income ratio over your selected year range'),
    pn.panel(pn.bind(table, city, structure, bedroom, years), sizing_mode='stretch_width'),
    basis=360,
    grow=1,
)


template = pn.template.FastListTemplate(
    title='Canadian Rental Affordability',
    sidebar_width=300,
    sidebar=[
        lang_toggle,
        pn.pane.Markdown('### Global filters\nThese filters impact every panel.'),
        city,
        structure,
        bedroom,
        years,
        income,
        reset_btn,
    ],
    main=[
        kpi_pane,
        _responsive_row(trend_pane, bar_pane),
        _responsive_row(cluster_pane, unit_pane),
        _responsive_row(swarm_pane, table_pane),
    ],
    accent=ACCENT,
    busy_indicator=None,
)
template.servable()
