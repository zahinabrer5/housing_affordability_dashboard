import numpy as np, pandas as pd

import requests
import time
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

XLSX_MAGIC = b'PK'
CITY_NAMES = {'ottawa': 'Ottawa', 'calgary': 'Calgary', 'montreal': 'Montreal', 'toronto': 'Toronto', 'edmonton': 'Edmonton', 'winnipeg': 'Winnipeg', 'vancouver': 'Vancouver', 'hamilton': 'Hamilton', 'quebec-cma': 'Quebec City', 'halifax': 'Halifax'}
# adjust the path accordingly:
DATA_DIR = Path('/home/zahin/Sync/school/Uni/3rd Year/Fall/SDS3386/Project/housing_affordability_dashboard/data')

def download_data():
    start_year, end_year = 2019, 2023
    
    for cma in CITY_NAMES.keys():
        for year in range(start_year, end_year+1):
            url = f'https://assets.cmhc-schl.gc.ca/sites/cmhc/professional/housing-markets-data-and-research/housing-data-tables/rental-market/rental-market-report-data-tables/{year}/rmr-{cma}-{year}-en.xlsx'
            if year < 2021:
                url = f'https://assets.cmhc-schl.gc.ca/sites/cmhc/data-research/data-tables/rental-market-data/rmr-data-tables/{year}/rmr-{cma}-{year}-en.xlsx'
            resp = requests.get(url, timeout=30)

            if resp.status_code != 200 or not resp.content.startswith(XLSX_MAGIC):
                print(f'FAILED {cma} {year} (HTTP {resp.status_code})')
                continue

            destination = DATA_DIR / 'rental' / f'{cma}_{year}.xlsx'
            destination.write_bytes(resp.content)
            print(f'Saved {destination}')
            time.sleep(0.5)


STRUCT = {'Table 1.1.2': 'Apartment', 'Table 2.1.2': 'Row (townhouse)',
          'Table 3.1.2': 'Apartment + row'}


def parse_rent_long(path, city):
    out = []
    for sheet, struct in STRUCT.items():
        try:
            raw = pd.read_excel(path, sheet_name=sheet, header=None)
        except ValueError:
            continue                                   # sheet missing in this file
        bed_row = raw.index[raw.iloc[:, 1:].eq('Total').any(axis=1)][0]
        date_row = bed_row + 1
        body = raw.iloc[date_row + 1:]
        row = body[body[0].astype(str).str.endswith('CMA')].iloc[0]
        for c in raw.columns[1:]:
            bedroom = raw.loc[bed_row, c]
            if pd.isna(bedroom):
                continue
            cur = c + 2                                # current-year October column
            year = 2000 + int(str(raw.loc[date_row, cur])[-2:])
            val = pd.to_numeric(str(row[cur]).replace(',', ''), errors='coerce')  # '**' -> NaN
            out.append({'city': city, 'year': year, 'structure': struct,
                        'bedroom': bedroom, 'avg_rent': val})

    if not out:
        raise ValueError(f'no rent tables found in {path.name}')

    return pd.DataFrame(out)


def make_rent_df():
    rental_dir = DATA_DIR / 'rental'
    files = sorted(rental_dir.glob('*.xlsx'))
    print(f'Looking in {rental_dir} (exists: {rental_dir.exists()}), found {len(files)} files')

    frames, failed = [], []
    for f in files:
        slug, file_year = f.stem.rsplit('_', 1)
        try:
            df_one = parse_rent_long(f, CITY_NAMES[slug])
            df_one = df_one[df_one['year'] == int(file_year)]
            frames.append(df_one)
        except Exception as e:
            failed.append((f.name, repr(e)))

    print('Failed files:', failed)          # moved above the concat
    if not frames:
        raise SystemExit('No files parsed. Check DATA_DIR and the failures above.')

    rent = pd.concat(frames, ignore_index=True)
    #rent = rent[rent["structure"] == "Apartment + row"]    # only if you're using Table 3.1.2 alone

    print("Failed files:", failed)
    print(rent.groupby("city")["year"].nunique())          # should be 5 for 2019-2023
    rent.to_parquet(DATA_DIR / "processed/rent_city.parquet")

    return rent


def get_series_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]
    return outliers


def impute(tidy):
    # check which imputation method would work the best
    # attach Total rent (same city/structure/year) as the predictor X
    tot = tidy[tidy.bedroom == "Total"][["city","structure","year","avg_rent"]].rename(columns={"avg_rent": "total_rent"})
    d = tidy.merge(tot, on=["city","structure","year"], how="left")
    d = d[d.bedroom != "Total"].reset_index(drop=True)
    GRP = ["structure", "bedroom"]


    def m_median(train, target):
        med = train.groupby(GRP)["avg_rent"].median()
        return np.array([med.get((s, b), train.avg_rent.median())
                         for s, b in zip(target.structure, target.bedroom)], dtype=float)


    def m_locf(train, target):
        full = pd.concat([train.assign(t=0), target.assign(avg_rent=np.nan, t=1)]).sort_values(["city","structure","bedroom","year"])
        full["avg_rent"] = full.groupby(["city","structure","bedroom"])["avg_rent"].ffill()
        out = full[full.t == 1].set_index(["city","structure","bedroom","year"])["avg_rent"]
        pred = out.reindex(pd.MultiIndex.from_frame(target[["city","structure","bedroom","year"]])).to_numpy()
        return np.where(np.isnan(pred), m_median(train, target), pred)     # fallback: median


    def m_corr(train, target):
        pred = m_median(train, target)
        for k, g in train.dropna(subset=["total_rent"]).groupby(GRP):
            if len(g) < 3: continue
            rho = g.avg_rent.corr(g.total_rent)
            idx = ((target.structure == k[0]) & (target.bedroom == k[1])).to_numpy()
            if not idx.any(): continue
            pred[idx] = (rho * g.avg_rent.std() / g.total_rent.std()
                         * (target.loc[idx, "total_rent"] - g.total_rent.mean()) + g.avg_rent.mean()).to_numpy()
        return pred


    def m_reg(train, target):
        pred = m_median(train, target)
        for k, g in train.dropna(subset=["total_rent"]).groupby(GRP):
            if len(g) < 5: continue
            idx = ((target.structure == k[0]) & (target.bedroom == k[1])).to_numpy()
            if not idx.any(): continue
            lr = LinearRegression().fit(g[["total_rent","year"]], g.avg_rent)
            pred[idx] = lr.predict(target.loc[idx, ["total_rent","year"]])
        return pred


    def m_interp(train, target):
        full = pd.concat([train.assign(t=0), target.assign(avg_rent=np.nan, t=1)])
        filled = {}
        for k, g in full.groupby(["city", "structure", "bedroom"]):
            s = g.sort_values("year").set_index("year")["avg_rent"].interpolate(method="index", limit_area="inside")
            for y, v in s.items():
                filled[(*k, y)] = v
        pred = np.array([filled.get((c, s, b, y), np.nan) for c, s, b, y in
                         zip(target.city, target.structure, target.bedroom, target.year)], dtype=float)
        return np.where(np.isnan(pred), m_median(train, target), pred)          # fallback: median


    def m_ratio(train, target):
        mean_ratio = (train.avg_rent / train.total_rent).groupby([train.city, train.structure, train.bedroom]).mean()
        ratio = np.array([mean_ratio.get((c, s, b), np.nan) for c, s, b in
                          zip(target.city, target.structure, target.bedroom)], dtype=float)
        pred = ratio * target.total_rent.to_numpy()
        return np.where(np.isnan(pred), m_median(train, target), pred)          # fallback: median


    METHODS = {"median": m_median, "LOCF": m_locf, "correlation": m_corr, "regression": m_reg,
               "interpolation": m_interp, "ratio_to_total": m_ratio}

    observed = d.dropna(subset=["avg_rent", "total_rent"])
    res = []
    for seed in [1, 2, 3, 4, 5]:                                   # lab: average over 5 runs
        test = observed.sample(frac=0.10, random_state=seed)       # hidden "df_test"
        # edge-gap test: hide early years, as in the real gaps
        #test = observed[observed.year.isin([2019, 2020])].sample(frac=0.20, random_state=seed)
        # interior-only test: a fair shot for interpolation
        #test = observed[observed.year.between(2020, 2022)].sample(frac=0.10, random_state=seed)
        train = d.drop(test.index).dropna(subset=["avg_rent"])     # held-out rows never used to learn
        for name, fn in METHODS.items():
            p = fn(train, test)
            res.append({"seed": seed, "method": name,
                        "MSE": mean_squared_error(test.avg_rent, p),
                        "MAE": mean_absolute_error(test.avg_rent, p)})
    print('Check which imputation method yields the best results:')
    print(pd.DataFrame(res).groupby("method")[["MSE","MAE"]].agg(["mean","std"]).round(1))
    print()

    '''
    # step 1: interpolate interior gaps
    filled = g.transform(lambda s: s.interpolate(limit_area="inside"))
    fix = tidy["avg_rent"].isna() & filled.notna()
    tidy.loc[fix, "avg_rent"] = filled[fix]
    tidy.loc[fix, "impute_method"] = "interpolation"

    # step 2: ratio-to-Total for what's left
    tot = (tidy[tidy.bedroom == "Total"][["city", "structure", "year", "avg_rent"]]
           .rename(columns={"avg_rent": "total_rent"}))
    tidy = tidy.merge(tot, on=["city", "structure", "year"], how="left")
    tidy["ratio"] = tidy["avg_rent"] / tidy["total_rent"]
    tidy["mean_ratio"] = tidy.groupby(key)["ratio"].transform("mean")   # observed years only

    fix2 = (tidy["avg_rent"].isna() & tidy["mean_ratio"].notna()
            & tidy["total_rent"].notna() & (tidy["bedroom"] != "Total"))
    tidy.loc[fix2, "avg_rent"] = (tidy["total_rent"] * tidy["mean_ratio"])[fix2]
    tidy.loc[fix2, "impute_method"] = "ratio_to_total"

    tidy["is_imputed"] = tidy["impute_method"].notna()
    tidy = tidy.drop(columns=["ratio", "mean_ratio", "total_rent"])
    tidy["rent_to_income"] = tidy["avg_rent"] * 12 / tidy["median_family_income"]   # recompute last
    '''

    '''
    print('Dataset head:')
    print(tidy.head(10))
    print('Dataset tail:')
    print(tidy.tail(10))
    print('10 random rows:')
    print(tidy.sample(n=10))
    print('Imputed rows:')
    print(tidy[tidy['is_imputed']])
    print()
    '''

    # do the actual cleaning/imputation:
    best = "ratio_to_total" # the best method seems to be ratio_to_total
    key = ["city", "year", "structure", "bedroom"]

    # fill only series that have at least 2 observed years (skips never-observed and one-year series)
    n_obs = d.groupby(["city", "structure", "bedroom"])["avg_rent"].transform("count")
    gaps = d[d["avg_rent"].isna() & (n_obs >= 2) & d["total_rent"].notna()]
    train = d.dropna(subset=["avg_rent"])                      # learn from all observed rows

    filled = gaps[key].assign(imputed=METHODS[best](train, gaps))

    tidy = tidy.merge(filled, on=key, how="left")
    fix = tidy["avg_rent"].isna() & tidy["imputed"].notna()
    tidy.loc[fix, "avg_rent"] = tidy.loc[fix, "imputed"]
    tidy["is_imputed"] = fix
    tidy["impute_method"] = np.where(fix, best, None)
    tidy = tidy.drop(columns="imputed")

    tidy["rent_to_income"] = tidy["avg_rent"] * 12 / tidy["median_family_income"]   # recompute last

    return tidy


def main():
    #download_data()

    rent = make_rent_df()

    inc = pd.read_csv(DATA_DIR / 'income' / '11100009.csv')
    inc = inc[(inc['Family characteristics'] == 'Median total income, all families')
              & (inc.REF_DATE.between(2019, 2023))]

    # crosswalk: CMHC city name -> StatCan DGUID
    xwalk = {'Ottawa': '2016S050535505', 'Calgary': '2016S0503825', 'Montreal': '2016S0503462', 'Toronto': '2016S0503535', 'Edmonton': '2016S0503835', 'Winnipeg': '2016S0503602', 'Vancouver': '2016S0503933', 'Hamilton': '2016S0503537', 'Quebec City': '2016S0503421', 'Halifax': '2016S0503205'}
    inc['city'] = inc['DGUID'].map({v: k for k, v in xwalk.items()})
    inc = inc.dropna(subset=['city']).rename(columns={'REF_DATE': 'year', 'VALUE': 'median_family_income'})

    tidy = rent.merge(inc[['city', 'year', 'median_family_income']],
                      on=['city', 'year'], how='left', indicator=True)
    tidy['rent_to_income'] = tidy['avg_rent'] * 12 / tidy['median_family_income']
    print(tidy['_merge'].value_counts())   # anything 'left_only' is a city/year that didn't match

    print()
    print('Datasets: The two complementary household income and rental datasets have been merged:')
    print(tidy.head(10))
    print()

    key = ["city", "structure", "bedroom"]
    tidy = tidy.sort_values(key + ["year"]).reset_index(drop=True)
    tidy['impute_method'] = None
    g = tidy.groupby(key)["avg_rent"]

    # 1. quantify and classify
    tidy["n_missing"] = g.transform(lambda s: s.isna().sum())
    tidy["n_years"]   = g.transform("size")
    never = tidy["n_missing"] == tidy["n_years"]

    print('Quantify and classify missing values:')
    print("Number of never observed groups:", tidy[never].groupby(key).ngroups)
    print("Number of rows with gaps:", (tidy["avg_rent"].isna() & ~never).sum())
    print(f'Total rows: {len(tidy)}')
    print()

    print('EDA and cleaning:')
    print(f'Does every series have at least 5 years (2019 to 2023)? {'Yes' if tidy.groupby(key).size().eq(5).all() else 'No'}')          # every series has exactly 5 years
    print(f'Number of duplicated rows: {tidy.duplicated(key + ["year"]).sum()}')         # should be 0
    print(f'The never observed groups:\n{tidy[never].groupby(key).size()}')               # which 8 groups never exist
    print(f'The rows with gaps:\n{tidy[tidy.avg_rent.isna() & ~never][key + ['year']]}')   # the 10 gap rows (run before imputing)
    print()

    tidy = impute(tidy)

    print('Some more validation checks after imputation:')
    print(f'Number of rows in tidy: {len(tidy)}')
    n_rows_merge_fail = len(tidy[tidy['_merge'] != 'both'])
    print(f'All rows have "both" for _merge column? (Ensures that the merge worked properly): {'Yes' if n_rows_merge_fail == 0 else 'No'}')
    print(f'Minimum rent_to_income: {tidy['rent_to_income'].min()}')
    print(f'Maximum rent_to_income: {tidy['rent_to_income'].max()}')
    print(f'rent_to_income outliers:\n{get_series_outliers(tidy['rent_to_income']).to_list()}')
    print(f'Number of imputed rows: {tidy['is_imputed'].sum()}')
    print(f'Number of unknown avg_rent: {tidy["avg_rent"].isna().sum()}')

    # save progress on data cleaning:
    tidy.to_parquet(DATA_DIR / 'processed/tidy.parquet')

    # do some more EDA and visualizations


if __name__ == '__main__':
    main()
