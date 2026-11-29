"""Temporal/version boundaries and consistent length-weighted evaluation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.nve_samanlikning import kopla_omraade_til_veg, nivaa_per_dogn, vurder


def warning(master, version, geometry, start, end, issued, level=2):
    return {'masterid': master, 'versjon': version, 'varselid': master * 10 + version,
            'geometri_id': geometry, 'start': pd.Timestamp(start, tz='UTC'),
            'end': pd.Timestamp(end, tz='UTC'), 'issued': pd.Timestamp(issued, tz='UTC'),
            'aktsomhetsnivaa': level}


def check():
    roads = shapely.from_wkt(['LINESTRING (0 0, 1 0)', 'LINESTRING (10 0, 11 0)',
                              'LINESTRING (20 0, 21 0)'])
    areas = pd.DataFrame({'geometri_id': ['a', 'b'], 'geometri_wkt': [
        'POLYGON ((-1 -1, 2 -1, 2 1, -1 1, -1 -1))',
        'POLYGON ((9 -1, 12 -1, 12 1, 9 1, 9 -1))']})
    hits, audit = kopla_omraade_til_veg(areas, roads)
    assert hits['a'].tolist() == [0] and hits['b'].tolist() == [1]
    assert audit['polygon_road_pairs'] == 2
    starts = pd.date_range('2025-01-01 06:00', periods=2, freq='D', tz='UTC')
    records = pd.DataFrame([
        warning(1, 1, 'a', '2025-01-01 06:00', '2025-01-02 06:00', '2024-12-31 12:00'),
        warning(1, 2, 'b', '2025-01-01 06:00', '2025-01-02 06:00', '2025-01-01 09:00', 3),
    ])
    retrospective = nivaa_per_dogn(starts, records, hits, 3)
    available = nivaa_per_dogn(starts, records, hits, 3, before_start=True)
    np.testing.assert_array_equal(retrospective, [[0, 3, 0], [0, 0, 0]])
    np.testing.assert_array_equal(available, [[2, 0, 0], [0, 0, 0]])
    # Replacement can change validity, too. Select latest before filtering time.
    changed = pd.concat([records, pd.DataFrame([
        warning(1, 3, 'a', '2025-01-03 06:00', '2025-01-04 06:00', '2025-01-02 05:00', 1)
    ])], ignore_index=True)
    np.testing.assert_array_equal(nivaa_per_dogn(starts, changed, hits, 3, before_start=True),
                                  [[2, 0, 0], [0, 0, 0]])
    # A same-calendar-day warning must survive. An interval touching the
    # start/end boundary without positive temporal overlap must not count.
    boundary = pd.DataFrame([
        warning(2, 1, 'a', '2025-01-01 10:00', '2025-01-01 18:00', '2025-01-01 05:00'),
        warning(3, 1, 'b', '2024-12-31 06:00', '2025-01-01 06:00', '2024-12-30 12:00'),
        warning(4, 1, 'b', '2025-01-02 06:00', '2025-01-03 06:00', '2025-01-01 06:00:01'),
    ])
    np.testing.assert_array_equal(nivaa_per_dogn(starts, boundary, hits, 3, before_start=True),
                                  [[2, 0, 0], [0, 2, 0]])
    # A 05–05 UTC summer product overlaps two 06–06 model days, for 1h/23h.
    summer = pd.DataFrame([
        warning(5, 1, 'a', '2025-07-01 05:00', '2025-07-02 05:00', '2025-06-30 04:00')])
    summer_starts = pd.date_range('2025-06-30 06:00', periods=3, freq='D', tz='UTC')
    np.testing.assert_array_equal(nivaa_per_dogn(summer_starts, summer, hits, 3),
                                  [[2, 0, 0], [2, 0, 0], [0, 0, 0]])
    known = np.array([[True, True, False], [True, True, True]])
    positive = np.array([[True, False, True], [False, True, False]])
    flags = np.array([[True, False, True], [False, True, True]])
    metrics = vurder('synthetic', flags, known, positive, np.array([1., 10., 100.]))
    assert [metrics[k] for k in ['TP', 'FP', 'FN', 'TN']] == [2, 1, 0, 2]
    assert metrics['merkte_strekningdagar_%'] == 60
    np.testing.assert_allclose(metrics['vegandel_%'], 100 * 111 / 122)
    print('OK: polygon mapping, publication cutoff, revised geometry/validity, same-day warnings, interval boundaries, summer windows and kilometer-day weighting.')


if __name__ == '__main__':
    check()
