"""Check embedded data and independent raw-data/model samples for the HTML map.

Run: .venv/Scripts/python.exe tests/check_perfect_html.py
"""
from pathlib import Path
from html.parser import HTMLParser
import base64
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datapakke_skredfare' / 'data'
GENERATED = ROOT / '.uv-cache' / 'alle_perfekte_veg_kartdata'


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts, self.active = {}, None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script':
            assert 'src' not in attrs
            self.active = attrs.get('id')
            assert self.active not in self.scripts
            self.scripts[self.active] = ''
        if tag == 'link':
            assert attrs.get('href', '').startswith('data:')

    def handle_data(self, text):
        if self.active is not None:
            self.scripts[self.active] += text

    def handle_endtag(self, tag):
        if tag == 'script':
            self.active = None


def main():
    html = (ROOT / 'github-pages/index.html').read_text(encoding='utf-8')
    page = Page()
    page.feed(html)
    for name in ['metadata.json', 'roads.geojson', 'scores.bin', 'observations.bin']:
        original = (GENERATED / name).read_bytes()
        embedded = page.scripts['embedded-' + name]
        if name.endswith('.bin'):
            assert base64.b64decode(embedded, validate=True) == original
        else:
            assert json.loads(embedded) == json.loads(original)
    assert 'topograatone/default/webmercator/{z}/{y}/{x}.png' in html
    assert 'Historiske verdiar for vêr og hydrologi blir brukte som perfekte prognosar.' in html
    assert 'Perfekte prognosar for vêr og hydrologi' in html
    assert 'XGBoost · 43 features · terskel frå 2024' in html
    assert 'gyldigheitsvindauget må stadfestast per produkt' in html
    assert 'OpenStreetMap' not in html
    script = page.scripts['standalone-app']
    assert not re.search(r'\bfetch\s*\(', script)
    (ROOT / '.uv-cache/perfect-html-check.js').write_text(script, encoding='utf-8')
    meta = json.loads(page.scripts['embedded-metadata.json'])
    roads = json.loads(page.scripts['embedded-roads.geojson'])['features']
    scores = np.frombuffer(base64.b64decode(page.scripts['embedded-scores.bin']), dtype='<f4').reshape(362, 1328)
    status = np.frombuffer(base64.b64decode(page.scripts['embedded-observations.bin']), dtype='u1').reshape(scores.shape)
    config = json.loads((ROOT / 'assets/alle_perfekte_vegmodell_config.json').read_bytes())
    assert meta['model']['features'] == config['features'] and len(config['features']) == 43
    assert meta['model']['sha256'] == hashlib.sha256((ROOT / 'assets/alle_perfekte_vegmodell.json').read_bytes()).hexdigest()
    assert meta['calibration']['threshold'] == config['threshold']
    assert meta['calibration']['calibration_year'] == 2024
    assert meta['calibration']['selected_length_share'] == config['validation']['vegandel_%'] / 100
    assert meta['dates'][0] == '2025-01-04' and meta['dates'][-1] == '2025-12-31'
    old_status = (ROOT / 'nettkart-2025/dist/data/observations.bin').read_bytes()
    assert status.tobytes() == old_status  # Prediction/label availability is unchanged.
    assert (GENERATED / 'roads.geojson').read_bytes() == (ROOT / 'nettkart-2025/dist/data/roads.geojson').read_bytes()
    lengths = np.array([r['properties']['length_m'] for r in roads])
    known_total, positive_total, hit_total = 0, 0, 0
    selected_length, known_length = 0.0, 0.0
    for d, row in enumerate(meta['daily']):
        available = (status[d] & 4) != 0
        known = available & ((status[d] & 2) != 0)
        positive = known & ((status[d] & 1) != 0)
        flagged = available & (scores[d] >= config['threshold'])
        assert row['flagged_count'] == flagged.sum()
        assert abs(row['flagged_km'] - lengths[flagged].sum() / 1000) < .00051
        assert row['known_positive'] == positive.sum()
        assert row['caught_positive'] == (flagged & positive).sum()
        known_total += int(known.sum())
        positive_total += int(positive.sum())
        hit_total += int((flagged & positive).sum())
        selected_length += float(lengths[flagged & known].sum())
        known_length += float(lengths[known].sum())
    assert (known_total, positive_total, hit_total) == (480412, 53, 38)
    np.testing.assert_allclose(meta['evaluation']['recall'], hit_total / positive_total)
    np.testing.assert_allclose(meta['evaluation']['selected_length_share'], selected_length / known_length)

    # Reconstruct nine feature rows directly from independent raw-file reads.
    raw = pd.read_parquet(DATA / 'modellgrunnlag/year=2025/data.parquet').set_index(['pred_dato', 'strekning_id'])
    model = XGBClassifier()
    model.load_model(ROOT / 'assets/alle_perfekte_vegmodell.json')
    for date in ['2025-01-04', '2025-07-14', '2025-12-31']:
        d = meta['dates'].index(date)
        start = pd.Timestamp(date, tz='UTC') + pd.Timedelta(hours=6)
        stop = start + pd.Timedelta(days=1)
        old_time = start - pd.Timedelta(days=1)
        for i in [0, 664, 1327]:
            row = raw.loc[(pd.Timestamp(date), roads[i]['properties']['id'])]
            values = {f: row[f] for f in ['aktsemd_del', 'rr_3h', 'rr_6h']}
            for feature in config['features']:
                if not feature.endswith('_lag1d'):
                    continue
                theme = feature.removesuffix('_lag1d')
                data = pd.read_parquet(DATA / 'vaer/temalag' / f'tema={theme}' / f'year={old_time.year}' / 'data.parquet',
                    columns=['verdi'], filters=[('nve_celle', '=', int(row.nve_celle)), ('valid_time', '=', old_time)])
                assert len(data) == 1
                values[feature] = data.verdi.iloc[0]
            months = pd.period_range(start.tz_localize(None).to_period('M'), stop.tz_localize(None).to_period('M'))
            blocks = pd.concat([pd.read_parquet(DATA / 'vaer/tretimar' / f'year={m.year}' / f'month={m.month:02d}' / 'data.parquet',
                filters=[('nve_celle', '=', int(row.nve_celle)), ('valid_time', '>', start), ('valid_time', '<=', stop)]) for m in months])
            assert len(blocks) == 8
            assert blocks.valid_time.min() == start + pd.Timedelta(hours=3) and blocks.valid_time.max() == stop
            # Independent high-precision sum, then round to the float32 inputs
            # used in training. A naive float32 sum can cross a tree split.
            values['rr_neste24h_perfekt'] = np.float32(math.fsum(map(float, blocks.rr_3h_mm)))
            values['tm_neste24h_perfekt'] = np.float32(math.fsum(map(float, blocks.temp_mean_3h_c)) / 8)
            for hours in [3, 6]:
                short = blocks.loc[blocks.valid_time.le(start + pd.Timedelta(hours=hours)), 'rr_3h_mm']
                assert len(short) == hours // 3
                values[f'rr_neste{hours}h_perfekt'] = np.float32(math.fsum(map(float, short)))
            for feature in config['features']:
                if not feature.endswith('_slutt24h_perfekt'):
                    continue
                theme = feature.removesuffix('_slutt24h_perfekt')
                data = pd.read_parquet(DATA / 'vaer/temalag' / f'tema={theme}' / f'year={stop.year}' / 'data.parquet',
                    columns=['verdi'], filters=[('nve_celle', '=', int(row.nve_celle)), ('valid_time', '=', stop)])
                assert len(data) == 1
                values[feature] = data.verdi.iloc[0]
            expected = model.predict_proba(pd.DataFrame([values], columns=config['features']))[0, 1]
            np.testing.assert_allclose(scores[d, i], expected, rtol=1e-6, atol=1e-10)
    print('OK: embedded data, all 362 daily states, frozen 43-feature model/threshold and nine independent raw-data model samples.')


if __name__ == '__main__':
    main()
