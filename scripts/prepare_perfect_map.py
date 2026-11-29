"""Prepare static 2025 road scores for the observed-future-weather experiment.

No fitting or threshold selection happens here. The reviewed model and its
2024 threshold live in assets/. Raw data are only used to construct inputs.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.vaerfeatures import legg_til_alle_perfekte_prognosar, ALLE_PERFEKT_FEATURES

DATA = ROOT / 'datapakke_skredfare' / 'data'
OUTPUT = ROOT / '.uv-cache' / 'alle_perfekte_veg_kartdata'
MODEL = ROOT / 'assets' / 'alle_perfekte_vegmodell.json'
CONFIG = ROOT / 'assets' / 'alle_perfekte_vegmodell_config.json'
GEOMETRY = ROOT / 'nettkart-2025' / 'dist' / 'data' / 'roads.geojson'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                               allow_nan=False), encoding='utf-8')


def prepare():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    model = XGBClassifier()
    model.load_model(MODEL)
    features = model.get_booster().feature_names
    assert features == config['features'] and len(features) == 43
    assert model.get_booster().num_boosted_rounds() == config['best_params']['n_estimators']
    assert config['threshold_period'] == ['2024-01-04', '2024-12-31']
    assert config['train_period'] == ['2015-01-01', '2023-12-31']
    split = pd.read_csv(DATA / 'modellgrunnlag' / 'datodeling.csv').set_index('periode')
    start = max(pd.Timestamp('2025-01-01'), pd.Timestamp(split.loc['test', 'fra']))
    end = min(pd.Timestamp('2025-12-31'), pd.Timestamp(split.loc['test', 'til']))
    days = pd.date_range(start, end, freq='D')
    rows = pd.read_parquet(DATA / 'modellgrunnlag' / 'year=2025' / 'data.parquet')
    rows = rows.loc[rows.pred_dato.between(start, end)].copy()
    assert not rows.duplicated(['pred_dato', 'strekning_id']).any()
    cell_ids = rows.nve_celle.dropna().astype(int).unique().tolist()

    first = start.tz_localize('UTC') - pd.Timedelta(hours=18)
    stop = end.tz_localize('UTC') + pd.Timedelta(hours=6)
    columns = []
    for feature in features:
        if not feature.endswith('_lag1d'):
            continue
        theme = feature.removesuffix('_lag1d')
        paths = [DATA / 'vaer' / 'temalag' / f'tema={theme}' / f'year={y}' / 'data.parquet'
                 for y in range(first.year, stop.year + 1)]
        parts = [pd.read_parquet(path, columns=['nve_celle', 'valid_time', 'verdi'],
            filters=[('nve_celle', 'in', cell_ids), ('valid_time', '>=', first), ('valid_time', '<', stop)])
            for path in paths if path.exists()]
        series = pd.concat(parts, ignore_index=True)
        assert series.valid_time.eq(series.valid_time.dt.normalize() + pd.Timedelta(hours=6)).all()
        series['pred_dato'] = series.valid_time.dt.tz_convert(None).dt.normalize() + pd.Timedelta(days=1)
        values = series.set_index(['nve_celle', 'pred_dato']).verdi
        assert values.index.is_unique
        columns.append(values.rename(feature))
    rows = rows.merge(pd.concat(columns, axis=1).reset_index(), on=['nve_celle', 'pred_dato'],
                      how='left', validate='many_to_one')
    future_keys = rows.loc[rows.nve_celle.notna(), ['strekning_id', 'nve_celle', 'pred_dato']]
    future = legg_til_alle_perfekte_prognosar(future_keys, DATA)
    rows = rows.merge(future[['strekning_id', 'pred_dato'] + ALLE_PERFEKT_FEATURES],
                      on=['strekning_id', 'pred_dato'], how='left', validate='one_to_one')
    # Prediction eligibility is independent of the target and label quality.
    usable = rows.overflate_m.gt(0) & rows.nve_celle.notna() & rows.rr_24h.notna()
    assert rows.loc[usable, ['rr_neste24h_perfekt', 'tm_neste24h_perfekt']].notna().all().all()
    rows['score'] = -1.0
    rows.loc[usable, 'score'] = model.predict_proba(rows.loc[usable, features])[:, 1]
    rows['status'] = (rows.kandidat.astype(np.uint8) + 2 * rows.modellrad_felles.astype(np.uint8)
                      + 4 * usable.astype(np.uint8))

    geo = json.loads(GEOMETRY.read_text(encoding='utf-8'))
    ids = [road['properties']['id'] for road in geo['features']]
    assert ids == sorted(rows.strekning_id.unique())
    lengths = np.array([r['properties']['length_m'] for r in geo['features']], dtype=float)
    raw_lengths = rows.groupby('strekning_id').overflate_m.first().reindex(ids).to_numpy(dtype=float)
    np.testing.assert_allclose(lengths, raw_lengths, atol=.0051, rtol=0)
    index = pd.MultiIndex.from_product([days, ids], names=['pred_dato', 'strekning_id'])
    ordered = rows.set_index(['pred_dato', 'strekning_id']).reindex(index)
    scores = ordered.score.fillna(-1).to_numpy(dtype='<f4').reshape(len(days), len(ids))
    status = ordered.status.fillna(0).to_numpy(dtype='u1').reshape(scores.shape)
    assert np.isfinite(scores).all()
    threshold = config['threshold']
    daily, known_count, positives, caught = [], 0, 0, 0
    flagged_known_m = total_known_m = 0.0
    for d, date in enumerate(days):
        available = (status[d] & 4) != 0
        known = available & ((status[d] & 2) != 0)
        positive = known & ((status[d] & 1) != 0)
        flagged = available & (scores[d] >= threshold)
        hit = flagged & positive
        known_count += int(known.sum())
        positives += int(positive.sum())
        caught += int(hit.sum())
        flagged_known_m += float(lengths[known & flagged].sum())
        total_known_m += float(lengths[known].sum())
        daily.append({'date': date.strftime('%Y-%m-%d'), 'flagged_count': int(flagged.sum()),
            'flagged_km': round(float(lengths[flagged].sum() / 1000), 3),
            'total_km': round(float(lengths[available].sum() / 1000), 3),
            'available_count': int(available.sum()), 'known_positive': int(positive.sum()),
            'caught_positive': int(hit.sum()), 'known_count': int(known.sum())})
    # Verify matrix indexing against the original road-day rows. Neither model
    # settings nor the 2024 threshold are selected using this 2025 evaluation.
    assert len(days) == 362 and len(ids) == 1328
    assert known_count == 480412 and positives == 53
    evaluated = rows.loc[usable & rows.modellrad_felles]
    raw_flagged = evaluated.score.ge(threshold)
    assert caught == int((raw_flagged & evaluated.kandidat).sum())
    raw_share = evaluated.overflate_m.astype(float).where(raw_flagged, 0).sum() / evaluated.overflate_m.astype(float).sum()
    assert abs(flagged_known_m / total_known_m - raw_share) < 1e-7
    calibration = {k: config[k] for k in ['threshold', 'recall_goal']}
    calibration.update({'calibration_year': 2024,
        'observed_recall': config['validation']['treff_%'] / 100,
        'selected_length_share': config['validation']['vegandel_%'] / 100,
        'train_from': config['train_period'][0], 'train_to': config['train_period'][1]})
    metadata = {'schema': 1, 'year': 2025, 'dates': [x['date'] for x in daily], 'daily': daily,
        'road_count': len(ids), 'score_format': 'little-endian-float32-date-major',
        'status_bits': {'reported_episode': 1, 'reliable_label': 2, 'predictable': 4},
        'calibration': calibration,
        'model': {'name': 'XGBoost med perfekt vêr og hydrologi, CV-vald', 'features': features,
                  **config['best_params'], 'sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                  'experiment': config['experiment']},
        'evaluation': {'known_rows': known_count, 'positive_road_days': positives,
            'caught_positive_road_days': caught, 'recall': caught / positives,
            'selected_length_share': flagged_known_m / total_known_m},
        'notes': ['Historiske analysar av vêr og hydrologi som perfekte prognosar.',
            '43 features: 22 historikkparametrar og 21 prognosevariantar; aktsemd_del er statisk.',
            'Modelldøgnet er D06–D+1 06 UTC. Nedbør neste 3/6 timar er D06–09 og D06–12.',
            'Nedbørssum og middeltemperatur neste døgn krev åtte komplette 3-timarsblokker.',
            '17 døgnprodukt brukar stempel D+1 kl. 06 UTC direkte; gyldigheitsvindauge må stadfestast per produkt.',
            'Modellen er trent på 2015–2023. Hyperparameterane er valde frå tre treningsfoldar.',
            'Terskelen er vald på 2024 ved minst 70 % treff og er låst i 2025.',
            'Prediksjonane brukar ikkje fasiten. Treffer blir målte på vegdagar med brukbar fasit.',
            '2025 er brukt til utforsking og er ikkje ein urørt test. Ekte prognosefeil er ikkje målte.']}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GEOMETRY, OUTPUT / 'roads.geojson')
    scores.tofile(OUTPUT / 'scores.bin')
    status.tofile(OUTPUT / 'observations.bin')
    dump(OUTPUT / 'metadata.json', metadata)
    print(json.dumps({'days': len(days), 'roads': len(ids), 'threshold': threshold,
        'evaluation': metadata['evaluation'], 'first_day': daily[0]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    prepare()
