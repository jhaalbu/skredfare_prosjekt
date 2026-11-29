"""Check target-end alignment, incomplete windows and target independence.

Run from the project root: .venv/Scripts/python.exe tests/check_all_perfect_features.py
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.vaerfeatures import (
    ALLE_PERFEKT_FEATURES, PERFEKT_FEATURES, PERFEKT_DOEGNTEMA,
    legg_til_perfekt_vaer, legg_til_alle_perfekte_prognosar,
)


def check_windows():
    with tempfile.TemporaryDirectory(dir='.uv-cache', prefix='forecast-check-') as folder:
        data = Path(folder)
        # Target D = Dec 31. A huge value at the start must be excluded.
        times = pd.date_range('2023-12-31 06:00', periods=17, freq='3h', tz='UTC')
        weather = pd.DataFrame({
            'nve_celle': 123, 'valid_time': times,
            'rr_3h_mm': np.array([9999] + list(range(1, 17)), dtype='float32'),
            'temp_mean_3h_c': np.arange(17, dtype='float32'),
        })

        def write_weather():
            for (year, month), part in weather.groupby([weather.valid_time.dt.year, weather.valid_time.dt.month]):
                path = data / 'vaer' / 'tretimar' / f'year={year}' / f'month={month:02d}' / 'data.parquet'
                path.parent.mkdir(parents=True, exist_ok=True)
                part.to_parquet(path, index=False)

        write_weather()
        for i, theme in enumerate(PERFEKT_DOEGNTEMA):
            for year, date, value in [(2023, '2023-12-31', -9999), (2024, '2024-01-01', 100+i), (2024, '2024-01-02', 200+i)]:
                path = data / 'vaer' / 'temalag' / f'tema={theme}' / f'year={year}' / 'data.parquet'
                path.parent.mkdir(parents=True, exist_ok=True)
                part = pd.DataFrame({'nve_celle': [123],
                    'valid_time': [pd.Timestamp(date, tz='UTC') + pd.Timedelta(hours=6)],
                    'verdi': np.array([value], dtype='float32')})
                if path.exists():part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
                part.to_parquet(path, index=False)
        # Unsorted dates and two roads sharing one cell exercise row/key preservation.
        roads = pd.DataFrame({'strekning_id': [9, 3, 5], 'nve_celle': [123]*3,
            'pred_dato': pd.to_datetime(['2024-01-01', '2023-12-31', '2023-12-31']),
            'kandidat': [False, True, False], 'aktsemd_del': [.1, .2, .3]})
        result = legg_til_alle_perfekte_prognosar(roads, data)
        assert len(ALLE_PERFEKT_FEATURES) == len(set(ALLE_PERFEKT_FEATURES)) == 21
        pd.testing.assert_frame_equal(result[roads.columns], roads)
        np.testing.assert_array_equal(result.rr_neste24h_perfekt, [100, 36, 36])
        np.testing.assert_array_equal(result.tm_neste24h_perfekt, [12.5, 4.5, 4.5])
        np.testing.assert_array_equal(result.rr_neste3h_perfekt, [9, 1, 1])
        np.testing.assert_array_equal(result.rr_neste6h_perfekt, [19, 3, 3])
        for i, theme in enumerate(PERFEKT_DOEGNTEMA):
            np.testing.assert_array_equal(result[f'{theme}_slutt24h_perfekt'], [200+i, 100+i, 100+i])
        flipped = legg_til_alle_perfekte_prognosar(roads.assign(kandidat=~roads.kandidat), data)
        pd.testing.assert_frame_equal(result[ALLE_PERFEKT_FEATURES], flipped[ALLE_PERFEKT_FEATURES])
        pd.testing.assert_frame_equal(result, legg_til_alle_perfekte_prognosar(result, data))
        old = legg_til_perfekt_vaer(roads, data)
        pd.testing.assert_frame_equal(old[PERFEKT_FEATURES], result[PERFEKT_FEATURES])
        # One late missing rain block invalidates the daily sum, not the short windows.
        # A missing temperature block must not erase valid rainfall.
        weather.loc[7, 'rr_3h_mm'] = np.nan
        weather.loc[10, 'temp_mean_3h_c'] = np.nan
        write_weather()
        incomplete = legg_til_alle_perfekte_prognosar(roads, data)
        assert incomplete.rr_neste24h_perfekt.iloc[1:].isna().all()
        assert incomplete.tm_neste24h_perfekt.iloc[0:1].isna().all()
        assert incomplete.rr_neste24h_perfekt.iloc[0] == 100
        np.testing.assert_array_equal(incomplete.rr_neste6h_perfekt, [19, 3, 3])
        weather.loc[1, 'rr_3h_mm'] = np.inf
        write_weather()
        short_gap = legg_til_alle_perfekte_prognosar(roads, data)
        assert short_gap[['rr_neste3h_perfekt', 'rr_neste6h_perfekt']].iloc[1:].isna().all().all()
        assert short_gap.rr_neste6h_perfekt.iloc[0] == 19
        path = data / 'vaer' / 'temalag' / 'tema=sd' / 'year=2024' / 'data.parquet'
        daily = pd.read_parquet(path)
        daily.loc[daily.valid_time.eq(pd.Timestamp('2024-01-01 06:00', tz='UTC')), 'verdi'] = np.nan
        daily.to_parquet(path, index=False)
        daily_gap = legg_til_alle_perfekte_prognosar(roads, data)
        assert daily_gap.sd_slutt24h_perfekt.iloc[1:].isna().all()
        assert daily_gap.sd_slutt24h_perfekt.iloc[0] == 200 + PERFEKT_DOEGNTEMA.index('sd')


if __name__ == '__main__':
    check_windows()
    print('OK: 21 features, exact year boundary, native daily values, short windows, missingness, row order and target independence.')
