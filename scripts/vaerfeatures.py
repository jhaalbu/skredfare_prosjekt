"""Historical weather/hydrology as explicit perfect-forecast experiments.

An intentional perfect-forecast experiment. These values are not observations
available at the start of the target day, nor archived operational forecasts.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PERFEKT_FEATURES = ['rr_neste24h_perfekt', 'tm_neste24h_perfekt']

# The user's selected daily themes. rr/tm are calculated from the established
# three-hour archive; the remaining themes use an explicit target-end timestamp.
VALDE_DOEGNTEMA = [
    'rr', 'rr3d', 'rrl', 'rr3hprrr3hxm5', 'rrsc', 'sd', 'swepr', 'qtt',
    'qtt7d', 'qttsdai', 'qtt3dls', 'gwb_landslideindex1',
    'windDirection10m24h06', 'windSpeed10m24h06', 'fmi10d', 'fsm2_frd',
    'gwb_qprqxyrx30yr', 'gwb_sssdev', 'tm',
]
PERFEKT_DOEGNTEMA = [t for t in VALDE_DOEGNTEMA if t not in ['rr', 'tm']]
ALLE_PERFEKT_FEATURES = PERFEKT_FEATURES + [
    'rr_neste3h_perfekt', 'rr_neste6h_perfekt',
] + [f'{t}_slutt24h_perfekt' for t in PERFEKT_DOEGNTEMA]


def legg_til_perfekt_vaer(vegdagar, data_rot, *, ta_med_korte_vindauge=False):
    """Join complete 06–06 precipitation/temperature windows by cell and date.

    Three-hour records carry the end time of their interval. The eight records
    ending at D 09,12,15,18,21 and D+1 00,03,06 belong to target day D.
    No target or quality flag is used here. Preserve rows, order and missingness.
    """
    data_rot = Path(data_rot)
    keys = vegdagar[['nve_celle', 'pred_dato']].drop_duplicates().copy()
    assert keys.nve_celle.notna().all()
    yearly = []
    for year, cell_days in keys.groupby(keys.pred_dato.dt.year, sort=True):
        start, end = cell_days.pred_dato.min(), cell_days.pred_dato.max()
        first = start.tz_localize('UTC') + pd.Timedelta(hours=6)
        stop = end.tz_localize('UTC') + pd.Timedelta(hours=30)
        cell_ids = cell_days.nve_celle.astype(int).unique().tolist()
        months = pd.period_range(start.to_period('M'), stop.tz_localize(None).to_period('M'))
        parts = []
        for month in months:
            path = data_rot / 'vaer' / 'tretimar' / f'year={month.year}' / f'month={month.month:02d}' / 'data.parquet'
            parts.append(pd.read_parquet(path,
                columns=['nve_celle', 'valid_time', 'rr_3h_mm', 'temp_mean_3h_c'],
                filters=[('nve_celle', 'in', cell_ids), ('valid_time', '>', first), ('valid_time', '<=', stop)]))
        weather = pd.concat(parts, ignore_index=True)
        assert not weather.duplicated(['nve_celle', 'valid_time']).any()
        assert weather.valid_time.eq(weather.valid_time.dt.floor('3h')).all()
        weather['pred_dato'] = (weather.valid_time - pd.Timedelta(hours=9)).dt.tz_convert(None).dt.normalize()
        assert weather.pred_dato.between(start, end).all()
        weather = weather.merge(cell_days, on=['nve_celle', 'pred_dato'],
                                 how='inner', validate='many_to_one')
        fields = ['rr_3h_mm', 'temp_mean_3h_c']
        weather[fields] = weather[fields].where(np.isfinite(weather[fields]))
        groups = weather.groupby(['nve_celle', 'pred_dato'])
        assert groups.size().le(8).all()
        counts = groups[fields].count()
        values = pd.DataFrame({
            'rr_neste24h_perfekt': groups.rr_3h_mm.sum(min_count=8).where(counts.rr_3h_mm.eq(8)),
            'tm_neste24h_perfekt': groups.temp_mean_3h_c.mean().where(counts.temp_mean_3h_c.eq(8)),
        })
        if ta_med_korte_vindauge:
            # First 3 / 6 hours after D06, not the wettest interval of the day.
            hour = weather.valid_time.dt.hour
            for hours, end_hours in [(3, [9]), (6, [9, 12])]:
                short = weather.loc[hour.isin(end_hours)].groupby(['nve_celle', 'pred_dato']).rr_3h_mm
                n = hours // 3
                values[f'rr_neste{hours}h_perfekt'] = short.sum(min_count=n).where(short.count().eq(n))
        yearly.append(values.reset_index())
    future = pd.concat(yearly, ignore_index=True)
    new_columns = [c for c in future if c not in ['nve_celle', 'pred_dato']]
    result = vegdagar.drop(columns=new_columns, errors='ignore').merge(
        future, on=['nve_celle', 'pred_dato'], how='left', validate='many_to_one')
    assert len(result) == len(vegdagar)
    pd.testing.assert_frame_equal(result[['strekning_id', 'pred_dato']].reset_index(drop=True),
                                   vegdagar[['strekning_id', 'pred_dato']].reset_index(drop=True))
    return result


def legg_til_alle_perfekte_prognosar(vegdagar, data_rot):
    """Add 21 forecast proxies for the 21 selected dynamic parameters.

    Four precipitation/temperature features are calculated from three-hour
    blocks. Each other daily theme uses the value timestamped D+1 06 UTC.
    State variables, indices, rolling products and wind keep their native
    meaning and units; they are never summed or averaged here.

    D+1 06 is an explicit experiment convention, not a verified validity-window
    definition for every NVE theme. Actual forecast issue time is not archived.
    """
    data_rot = Path(data_rot)
    result = legg_til_perfekt_vaer(vegdagar, data_rot, ta_med_korte_vindauge=True)
    keys = vegdagar[['nve_celle', 'pred_dato']].drop_duplicates()
    cells = keys.nve_celle.astype(int).unique().tolist()
    first = keys.pred_dato.min().tz_localize('UTC') + pd.Timedelta(hours=30)
    last = keys.pred_dato.max().tz_localize('UTC') + pd.Timedelta(hours=30)
    columns = []
    for theme in PERFEKT_DOEGNTEMA:
        pieces = []
        for year in range(first.year, last.year + 1):
            path = data_rot / 'vaer' / 'temalag' / f'tema={theme}' / f'year={year}' / 'data.parquet'
            if path.exists():
                pieces.append(pd.read_parquet(path,
                    columns=['nve_celle', 'valid_time', 'verdi'],
                    filters=[('nve_celle', 'in', cells),
                             ('valid_time', '>=', first), ('valid_time', '<=', last)]))
        name = f'{theme}_slutt24h_perfekt'
        if not pieces:
            # Some themes do not extend back to the first training years.
            columns.append(keys.assign(**{name: np.float32(np.nan)}).set_index(['nve_celle', 'pred_dato'])[name])
            continue
        raw = pd.concat(pieces, ignore_index=True)
        assert raw.valid_time.eq(raw.valid_time.dt.normalize() + pd.Timedelta(hours=6)).all(), theme
        assert not raw.duplicated(['nve_celle', 'valid_time']).any(), theme
        raw['pred_dato'] = raw.valid_time.dt.tz_convert(None).dt.normalize() - pd.Timedelta(days=1)
        raw = raw.merge(keys, on=['nve_celle', 'pred_dato'], how='inner', validate='many_to_one')
        raw['verdi'] = raw.verdi.where(np.isfinite(raw.verdi))
        columns.append(raw.set_index(['nve_celle', 'pred_dato']).verdi.rename(name))
    daily = pd.concat(columns, axis=1).reset_index()
    names = [f'{t}_slutt24h_perfekt' for t in PERFEKT_DOEGNTEMA]
    result = result.drop(columns=names, errors='ignore').merge(
        daily, on=['nve_celle', 'pred_dato'], how='left', validate='many_to_one')
    assert len(result) == len(vegdagar)
    pd.testing.assert_frame_equal(result[['strekning_id', 'pred_dato']].reset_index(drop=True),
                                  vegdagar[['strekning_id', 'pred_dato']].reset_index(drop=True))
    return result


def perfekt_featureoversikt(data_rot):
    """Names, units and exact time conventions for the notebook tables."""
    catalogue = pd.read_csv(Path(data_rot) / 'vaer' / 'temalag' / 'oversikt.csv').set_index('Name')
    rows = [
        ('rr_neste24h_perfekt', 'rr3h', 'Nedbørssum neste 24 timar', 'mm', 'D06–D+1 06, åtte blokker'),
        ('tm_neste24h_perfekt', 'tm3h', 'Middeltemperatur neste 24 timar', '°C', 'D06–D+1 06, åtte blokker'),
        ('rr_neste3h_perfekt', 'rr3h', 'Nedbørssum neste 3 timar', 'mm', 'D06–D09, éi blokk'),
        ('rr_neste6h_perfekt', 'rr3h', 'Nedbørssum neste 6 timar', 'mm', 'D06–D12, to blokker'),
    ]
    for theme in PERFEKT_DOEGNTEMA:
        row = catalogue.loc[theme]
        rows.append((f'{theme}_slutt24h_perfekt', theme, row.Fullname,
                     row.api_eining if pd.notna(row.api_eining) else 'uavklart',
                     'Lagra temaverdi med stempel D+1 kl. 06 UTC'))
    return pd.DataFrame(rows, columns=['feature', 'tema', 'namn', 'eining', 'tidsgrunnlag']).set_index('feature')
