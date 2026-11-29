"""Compare the local NVE export with the frozen map on identical road-days.

No fitting, threshold selection or database mutation. Absence of a record is
an absent export hit, never a documented green assessment. Native minute-level
ValidTo values include their final minute, converted to half-open intervals.
"""
from html.parser import HTMLParser
from pathlib import Path
import base64
import hashlib
import json

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely


class _Embedded(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values, self.active = {}, None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script' and attrs.get('id', '').startswith('embedded-'):
            self.active = attrs['id']
            self.values[self.active] = ''

    def handle_data(self, data):
        if self.active is not None:
            self.values[self.active] += data

    def handle_endtag(self, tag):
        if tag == 'script':
            self.active = None


def les_felles_grunnlag(root):
    """Use HTML ordering, verify against the original 2025 model rows."""
    root = Path(root)
    page = _Embedded()
    page.feed((root / 'github-pages/index.html').read_text(encoding='utf-8'))
    meta = json.loads(page.values['embedded-metadata.json'])
    roads = json.loads(page.values['embedded-roads.geojson'])['features']
    ids = [r['properties']['id'] for r in roads]
    dates = pd.DatetimeIndex(pd.to_datetime(meta['dates']))
    shape = (len(dates), len(ids))
    scores = np.frombuffer(base64.b64decode(page.values['embedded-scores.bin']), dtype='<f4').reshape(shape)
    status = np.frombuffer(base64.b64decode(page.values['embedded-observations.bin']), dtype='u1').reshape(shape)
    config = json.loads((root / 'assets/alle_perfekte_vegmodell_config.json').read_text(encoding='utf-8'))
    assert len(config['features']) == 43 and meta['model']['features'] == config['features']
    assert meta['calibration']['threshold'] == config['threshold']
    assert meta['model']['sha256'] == hashlib.sha256((root / 'assets/alle_perfekte_vegmodell.json').read_bytes()).hexdigest()
    raw = pd.read_parquet(root / 'datapakke_skredfare/data/modellgrunnlag/year=2025/data.parquet')
    raw = raw.loc[raw.pred_dato.isin(dates) & raw.strekning_id.isin(ids)].copy()
    assert not raw.duplicated(['pred_dato', 'strekning_id']).any()
    assert raw.groupby('strekning_id').overflate_m.nunique().eq(1).all()
    index = pd.MultiIndex.from_product([dates, ids], names=['pred_dato', 'strekning_id'])
    ordered = raw.set_index(['pred_dato', 'strekning_id']).reindex(index)
    assert len(raw) == len(index) and ordered.kandidat.notna().all()
    usable = ordered.overflate_m.gt(0) & ordered.nve_celle.notna() & ordered.rr_24h.notna()
    known = (ordered.modellrad_felles & usable).to_numpy().reshape(shape)
    positive = ordered.kandidat.to_numpy(dtype=bool).reshape(shape)
    np.testing.assert_array_equal(known, ((status & 4) != 0) & ((status & 2) != 0))
    np.testing.assert_array_equal(positive, (status & 1) != 0)
    lengths = ordered.overflate_m.to_numpy(dtype=float).reshape(shape)[0]
    geo_path = root / 'datapakke_skredfare/data/geografi/strekningar.parquet'
    geo_meta = json.loads(pq.read_schema(geo_path).metadata[b'geo'])
    assert geo_meta['columns']['geometry']['crs']['id'] == {'authority': 'EPSG', 'code': 25833}
    geo = pd.read_parquet(geo_path).set_index('ny_strekning_id').loc[ids]
    geometry = shapely.from_wkb(geo.geometry.to_numpy())
    assert shapely.is_valid(geometry).all()
    np.testing.assert_allclose(lengths, [r['properties']['length_m'] for r in roads], atol=.0051, rtol=0)
    assert (int(known.sum()), int((positive & known).sum())) == (480412, 53)
    return {'meta': meta, 'config': config, 'ids': ids, 'dates': dates,
            'starts': dates.tz_localize('UTC') + pd.Timedelta(hours=6),
            'scores': scores, 'known': known, 'positive': positive,
            'lengths': lengths, 'geometry': geometry}


def les_nve(database):
    """Read all versions present; explicitly preserve UTC and native timestamps."""
    database = Path(database)
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    with duckdb.connect(str(database), read_only=True) as connection:
        connection.execute("SET TimeZone='UTC'")
        warnings = connection.sql('SELECT * FROM nve_varsel WHERE typevarsel=2 AND erpublisert=1').df()
        areas = connection.sql('SELECT * FROM nve_omrade').df()
        source = dict(connection.sql('SELECT nokkel, verdi FROM metadata').fetchall())
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    assert source['nve_crs'] == 'EPSG:25833'
    assert warnings.capstatus.str.casefold().eq('actual').all()
    for source_col, dest in [('gyldigfratid_utc', 'start'), ('gyldigtiltid_utc', 'end_native'),
                             ('publiserttid_utc', 'issued')]:
        warnings[dest] = pd.to_datetime(warnings[source_col], utc=True)
        assert warnings[dest].notna().all()
    # NVE's stored validity uses e.g. 07:00 to next-day 06:59. Include that
    # final minute, then compare half-open intervals without date truncation.
    assert warnings.end_native.dt.second.eq(0).all()
    assert warnings.end_native.dt.microsecond.eq(0).all()
    warnings['end'] = warnings.end_native + pd.Timedelta(minutes=1)
    assert warnings.start.lt(warnings.end).all()
    assert warnings.aktsomhetsnivaa.isin([1, 2, 3, 4]).all()
    assert areas.geometri_id.is_unique and warnings.varselid.is_unique
    assert warnings.geometri_id.isin(areas.geometri_id).all()
    return warnings, areas, {**source, 'database_sha256': before}


def _polygon_parts(geometry):
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if hasattr(geometry, 'geoms'):
        return [p for g in geometry.geoms for p in _polygon_parts(g)]
    return []


def kopla_omraade_til_veg(areas, road_geometry):
    """Any polygon/line intersection flags the whole modeled road segment."""
    polygons = shapely.from_wkt(areas.geometri_wkt.to_numpy())
    invalid = ~shapely.is_valid(polygons)
    for i in np.flatnonzero(invalid):
        polygons[i] = shapely.union_all(_polygon_parts(shapely.make_valid(polygons[i])))
    assert shapely.is_valid(polygons).all() and not shapely.is_empty(polygons).any()
    pairs = shapely.STRtree(road_geometry).query(polygons, predicate='intersects')
    hits = {key: pairs[1, pairs[0] == i] for i, key in enumerate(areas.geometri_id)}
    return hits, {'repaired_polygons': int(invalid.sum()), 'polygon_road_pairs': int(pairs.shape[1])}


def nivaa_per_dogn(starts, warnings, road_hits, road_count, *, before_start=False):
    """Highest exported level overlapping any part of a target 24-hour window.

    Zero means no matching record in this export. In before_start mode only
    versions issued by D06 may be used; select latest per MasterId *before*
    considering geometry or interval, so stale geometry cannot remain active.
    """
    result = np.zeros((len(starts), road_count), dtype='u1')
    for d, start in enumerate(starts):
        available = warnings.loc[warnings.issued.le(start)] if before_start else warnings
        latest = available.sort_values(['issued', 'versjon', 'varselid']).drop_duplicates('masterid', keep='last')
        overlap = latest.loc[latest.start.lt(start + pd.Timedelta(days=1)) & latest.end.gt(start)]
        for row in overlap.itertuples():
            indexes = road_hits[row.geometri_id]
            result[d, indexes] = np.maximum(result[d, indexes], row.aktsomhetsnivaa)
    return result


def vurder(namn, flags, known, positive, lengths):
    """Fixed-policy metrics, with identical eligibility and length weights."""
    assert flags.shape == known.shape == positive.shape and flags.dtype == bool
    assert positive[known].sum() > 0
    tp = int((known & positive & flags).sum())
    fp = int((known & ~positive & flags).sum())
    fn = int((known & positive & ~flags).sum())
    tn = int((known & ~positive & ~flags).sum())
    daily_selected_m = ((known & flags) * lengths).sum(axis=1)
    all_m = (known * lengths).sum()
    return {'oppsett': namn, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'treff_%': 100 * tp / (tp + fn),
            'precision_%': 100 * tp / (tp + fp) if tp + fp else 0.0,
            'merkte_strekningdagar_%': 100 * (tp + fp) / known.sum(),
            'vegandel_%': 100 * daily_selected_m.sum() / all_m,
            'km_per_doegn': daily_selected_m.sum() / 1000 / known.any(axis=1).sum()}
