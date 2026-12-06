"""Verify the two published TurboFNO comparisons using only the Python standard library."""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
FULL = ROOT / 'turbofno-full-layer'


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def check_equal(actual, expected):
    if actual != expected:
        raise ValueError(f'Expected {expected}, got {actual}')


def check_close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12):
        raise ValueError(f'Expected {expected}, got {actual}')


def shape(row):
    return tuple(int(row[k]) for k in ('B', 'H', 'Cin', 'Cout'))


def main():
    manifest = [tuple(v) for v in json.loads((FULL / 'manifest.json').read_text())]
    shape_set = set(itertools.product((1, 2, 4, 8, 16), (128, 256, 512), (16, 32, 64, 128), (64, 128)))
    check_equal(len(manifest), 120)
    check_equal(set(manifest), shape_set)
    spectral = rows(ROOT / 'turbofno-spectral/per_configuration.csv')
    check_equal(len(spectral), 120)
    check_equal({shape(r) for r in spectral}, shape_set)
    threshold = json.loads((FULL / 'protocol.json').read_text())['threshold']
    check_equal(threshold, 1e-4)
    for row in spectral:
        check_close(float(row['runtime_ratio']), float(row['turbo_ms']) / float(row['fnobridge_ms']))

    arms = ('turbofno', 'fnobridge')
    trials = range(2)
    samples = range(7)
    raw = rows(FULL / 'raw_samples.csv')
    reference = rows(FULL / 'correctness.csv')
    check_equal(len(raw), 3360)
    check_equal(len(reference), 240)
    durations = defaultdict(dict)
    for row in raw:
        index, trial, sample, position = (int(row[k]) for k in ('index', 'trial', 'sample', 'position'))
        arm = row['backend']
        check_equal(shape(row), manifest[index])
        check_equal(position, arms.index(arm) if trial == 0 else 1 - arms.index(arm))
        durations[index, arm][trial, sample] = float(row['ms'])
    passes = {}
    for row in reference:
        index = int(row['index'])
        check_equal(shape(row), manifest[index])
        passed = row['finite'] == 'True' and all(float(row[k]) <= threshold for k in
                                                   ('spectral_rel_l2', 'native_complex_rel_l2', 'output_rel_l2'))
        check_equal(passed, row['passed'] == 'True')
        passes[index, row['backend']] = passed
    per_case = rows(FULL / 'per_configuration.csv')
    check_equal(len(per_case), 120)
    for index, row in enumerate(per_case):
        check_equal(index, int(row['index']))
        check_equal(shape(row), manifest[index])
        for arm in arms:
            observations = durations[index, arm]
            check_equal(set(observations), set(itertools.product(trials, samples)))
            check_close(float(row[arm + '_median_ms']), median(observations.values()))
            check_equal(row[arm + '_passed'] == 'True', passes[index, arm])
        check_equal(row['both_passed'] == 'True', all(passes[index, arm] for arm in arms))
        check_close(float(row['runtime_ratio']), float(row['turbofno_median_ms']) / float(row['fnobridge_median_ms']))

    for group in rows(FULL / 'group_summary.csv'):
        selected = [r for r in per_case if group['H'] in ('all', r['H']) and
                    (group['group'] == 'all' or (r['both_passed'] == 'True') == (group['group'] == 'both_validation_pass'))]
        ratios = [float(r['runtime_ratio']) for r in selected]
        check_equal(len(ratios), int(group['count']))
        check_equal(sum(x > 1 for x in ratios), int(group['fnobridge_wins']))
        if ratios:
            check_close(geometric_mean(ratios), float(group['geometric_mean']))
            check_close(min(ratios), float(group['minimum']))
            check_close(max(ratios), float(group['maximum']))
    for label, data, flag in [('Spectral', spectral, 'turbo_correctness_passed'), ('Complete layer', per_case, 'both_passed')]:
        eligible = [r for r in data if r[flag] == 'True']
        for selection, table in [('all', data), ('validated', eligible)]:
            ratio = geometric_mean(float(r['runtime_ratio']) for r in table)
            print(f'{label}, {selection}: {len(table)} configurations, geometric mean {ratio:.4f}x')


if __name__ == '__main__':
    main()
