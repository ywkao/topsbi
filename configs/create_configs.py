"""Training configs of the round-1 EFT ensemble (every point and seed), the condor lists and the validation config.

usage (from the repo root): python configs/create_configs.py --sample Run2_v6b --seeds 2 3 [--tag ...]
See configs/README.md.
"""
import argparse
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WCS = ['cQd1', 'ctj1', 'cQj31', 'ctj8', 'ctd1', 'ctd8', 'ctGRe', 'ctGIm',
       'cQj11', 'cQj18', 'ctu8', 'cQd8', 'ctu1', 'cQu1', 'cQj38', 'cQu8']  # coefs order
LEVELS = ['y2p5', 'y5', 'y10']  # order of the roots lists
SAMPLES = {
    '2017_v4': {
        'data': '/eos/cms/store/user/ykao/ttsmeft/merged/2017_v4/nominal',  # 61 features (42 low + 19 high level)
        'features': str(REPO / 'features_reco_v4.yml'),  # all 61 columns
        'year_loc': 61,  # era column
        'njets_loc': 22,  # closure group next to the era (must be a network input; None: era only)
        'lumi': [19.52, 16.81, 41.48, 59.83],
        'eras': ['2016APV', '2016', '2017', '2018'],
        # constructive roots c_p at 2.5 / 5 / 10% yield (find_roots.py); points +c_p and -c_p
        'roots': {
            'cQd1': [1.23023, 1.75018, 2.48557],
            'ctj1': [0.71576, 1.03312, 1.48231],
            'cQj31': [0.74707, 1.07428, 1.5373],
            'ctj8': [0.87711, 1.48954, 2.42238],
            'ctd1': [-1.16688, -1.67259, -2.38805],
            'ctd8': [1.91051, 3.07426, 4.77965],
            'ctGRe': [-0.07782, -0.15285, -0.29566],
            'ctGIm': [0.59878, 0.84705, 1.19816],
            'cQj11': [-0.76883, -1.09633, -1.55955],
            'cQj18': [1.07591, 1.79178, 2.86494],
            'ctu8': [1.50204, 2.44051, 3.82374],
            'cQd8': [1.84918, 2.95456, 4.56808],
            'ctu1': [-0.99283, -1.40599, -1.99029],
            'cQu1': [0.95927, 1.37983, 1.97494],
            'cQj38': [1.795, 2.60379, 3.74912],
            'cQu8': [1.43234, 2.31481, 3.61127],
        },
        # one point per kept pair, each WC at its 5% root, diagonal with the highest n_eff/N (find_cross_points.py)
        'cross': {
            'cQd1_ctd1_pm_y5': {'cQd1': 1.75018, 'ctd1': 1.67259},
            'cQd1_ctd8_pp_y5': {'cQd1': 1.75018, 'ctd8': 3.07426},
            'cQd1_ctGRe_pp_y5': {'cQd1': 1.75018, 'ctGRe': -0.15285},
            'cQd1_ctGIm_pm_y5': {'cQd1': 1.75018, 'ctGIm': -0.84705},
            'cQd1_cQd8_pp_y5': {'cQd1': 1.75018, 'cQd8': 2.95456},
            'ctj1_cQj31_pm_y5': {'ctj1': 1.03312, 'cQj31': -1.07428},
            'ctj1_ctj8_pp_y5': {'ctj1': 1.03312, 'ctj8': 1.48954},
            'ctj1_ctGRe_pp_y5': {'ctj1': 1.03312, 'ctGRe': -0.15285},
            'ctj1_ctGIm_pm_y5': {'ctj1': 1.03312, 'ctGIm': -0.84705},
            'ctj1_cQj11_pm_y5': {'ctj1': 1.03312, 'cQj11': 1.09633},
            'ctj1_cQj18_pp_y5': {'ctj1': 1.03312, 'cQj18': 1.79178},
            'ctj1_cQj38_pp_y5': {'ctj1': 1.03312, 'cQj38': 2.60379},
            'cQj31_ctj8_mp_y5': {'cQj31': -1.07428, 'ctj8': 1.48954},
            'cQj31_ctGRe_mp_y5': {'cQj31': -1.07428, 'ctGRe': -0.15285},
            'cQj31_ctGIm_mm_y5': {'cQj31': -1.07428, 'ctGIm': -0.84705},
            'cQj31_cQj11_pm_y5': {'cQj31': 1.07428, 'cQj11': 1.09633},
            'cQj31_cQj18_mp_y5': {'cQj31': -1.07428, 'cQj18': 1.79178},
            'cQj31_cQj38_mp_y5': {'cQj31': -1.07428, 'cQj38': 2.60379},
            'ctj8_ctGRe_pp_y5': {'ctj8': 1.48954, 'ctGRe': -0.15285},
            'ctj8_ctGIm_pm_y5': {'ctj8': 1.48954, 'ctGIm': -0.84705},
            'ctj8_cQj11_pm_y5': {'ctj8': 1.48954, 'cQj11': 1.09633},
            'ctj8_cQj18_pp_y5': {'ctj8': 1.48954, 'cQj18': 1.79178},
            'ctj8_cQj38_pp_y5': {'ctj8': 1.48954, 'cQj38': 2.60379},
            'ctd1_ctd8_mp_y5': {'ctd1': 1.67259, 'ctd8': 3.07426},
            'ctd1_ctGRe_mp_y5': {'ctd1': 1.67259, 'ctGRe': -0.15285},
            'ctd1_ctGIm_mm_y5': {'ctd1': 1.67259, 'ctGIm': -0.84705},
            'ctd1_cQd8_mp_y5': {'ctd1': 1.67259, 'cQd8': 2.95456},
            'ctd8_ctGRe_pp_y5': {'ctd8': 3.07426, 'ctGRe': -0.15285},
            'ctd8_ctGIm_pm_y5': {'ctd8': 3.07426, 'ctGIm': -0.84705},
            'ctd8_cQd8_pp_y5': {'ctd8': 3.07426, 'cQd8': 2.95456},
            'ctGRe_ctGIm_pm_y5': {'ctGRe': -0.15285, 'ctGIm': -0.84705},
            'ctGRe_cQj11_pm_y5': {'ctGRe': -0.15285, 'cQj11': 1.09633},
            'ctGRe_cQj18_pp_y5': {'ctGRe': -0.15285, 'cQj18': 1.79178},
            'ctGRe_ctu8_pp_y5': {'ctGRe': -0.15285, 'ctu8': 2.44051},
            'ctGRe_cQd8_pp_y5': {'ctGRe': -0.15285, 'cQd8': 2.95456},
            'ctGRe_ctu1_pm_y5': {'ctGRe': -0.15285, 'ctu1': 1.40599},
            'ctGRe_cQu1_pp_y5': {'ctGRe': -0.15285, 'cQu1': 1.37983},
            'ctGRe_cQj38_pp_y5': {'ctGRe': -0.15285, 'cQj38': 2.60379},
            'ctGRe_cQu8_pp_y5': {'ctGRe': -0.15285, 'cQu8': 2.31481},
            'ctGIm_cQj11_mm_y5': {'ctGIm': -0.84705, 'cQj11': 1.09633},
            'ctGIm_cQj18_mp_y5': {'ctGIm': -0.84705, 'cQj18': 1.79178},
            'ctGIm_ctu8_mp_y5': {'ctGIm': -0.84705, 'ctu8': 2.44051},
            'ctGIm_cQd8_mp_y5': {'ctGIm': -0.84705, 'cQd8': 2.95456},
            'ctGIm_ctu1_mm_y5': {'ctGIm': -0.84705, 'ctu1': 1.40599},
            'ctGIm_cQu1_mp_y5': {'ctGIm': -0.84705, 'cQu1': 1.37983},
            'ctGIm_cQj38_mp_y5': {'ctGIm': -0.84705, 'cQj38': 2.60379},
            'ctGIm_cQu8_mp_y5': {'ctGIm': -0.84705, 'cQu8': 2.31481},
            'cQj11_cQj18_mp_y5': {'cQj11': 1.09633, 'cQj18': 1.79178},
            'cQj11_cQj38_pp_y5': {'cQj11': -1.09633, 'cQj38': 2.60379},
            'cQj18_cQj38_pp_y5': {'cQj18': 1.79178, 'cQj38': 2.60379},
            'ctu8_ctu1_pp_y5': {'ctu8': 2.44051, 'ctu1': -1.40599},
            'ctu8_cQu1_pp_y5': {'ctu8': 2.44051, 'cQu1': 1.37983},
            'ctu8_cQu8_pp_y5': {'ctu8': 2.44051, 'cQu8': 2.31481},
            'ctu1_cQu1_mp_y5': {'ctu1': 1.40599, 'cQu1': 1.37983},
            'ctu1_cQu8_mp_y5': {'ctu1': 1.40599, 'cQu8': 2.31481},
            'cQu1_cQu8_pp_y5': {'cQu1': 1.37983, 'cQu8': 2.31481},
        },
        # pairs without a term in this sample, 153 -> 89 terms (find_zero_terms.py, tol 1e-4)
        'zero_terms': [
            ['ctj1', 'cQd1'], ['cQj31', 'cQd1'], ['ctj8', 'cQd1'], ['ctd1', 'ctj1'],
            ['ctd1', 'cQj31'], ['ctd1', 'ctj8'], ['ctd8', 'ctj1'], ['ctd8', 'cQj31'],
            ['ctd8', 'ctj8'], ['cQj11', 'cQd1'], ['cQj11', 'ctd1'], ['cQj11', 'ctd8'],
            ['cQj18', 'cQd1'], ['cQj18', 'ctd1'], ['cQj18', 'ctd8'], ['ctu8', 'cQd1'],
            ['ctu8', 'ctj1'], ['ctu8', 'cQj31'], ['ctu8', 'ctj8'], ['ctu8', 'ctd1'],
            ['ctu8', 'ctd8'], ['ctu8', 'cQj11'], ['ctu8', 'cQj18'], ['cQd8', 'ctj1'],
            ['cQd8', 'cQj31'], ['cQd8', 'ctj8'], ['cQd8', 'cQj11'], ['cQd8', 'cQj18'],
            ['cQd8', 'ctu8'], ['ctu1', 'cQd1'], ['ctu1', 'ctj1'], ['ctu1', 'cQj31'],
            ['ctu1', 'ctj8'], ['ctu1', 'ctd1'], ['ctu1', 'ctd8'], ['ctu1', 'cQj11'],
            ['ctu1', 'cQj18'], ['ctu1', 'cQd8'], ['cQu1', 'cQd1'], ['cQu1', 'ctj1'],
            ['cQu1', 'cQj31'], ['cQu1', 'ctj8'], ['cQu1', 'ctd1'], ['cQu1', 'ctd8'],
            ['cQu1', 'cQj11'], ['cQu1', 'cQj18'], ['cQu1', 'cQd8'], ['cQj38', 'cQd1'],
            ['cQj38', 'ctd1'], ['cQj38', 'ctd8'], ['cQj38', 'ctu8'], ['cQj38', 'cQd8'],
            ['cQj38', 'ctu1'], ['cQj38', 'cQu1'], ['cQu8', 'cQd1'], ['cQu8', 'ctj1'],
            ['cQu8', 'cQj31'], ['cQu8', 'ctj8'], ['cQu8', 'ctd1'], ['cQu8', 'ctd8'],
            ['cQu8', 'cQj11'], ['cQu8', 'cQj18'], ['cQu8', 'cQd8'], ['cQu8', 'cQj38'],
        ],
    },
}
# 2017_v4 with the features in float32 (needed by weight_shift); every other tensor identical, so same points
SAMPLES['2017_v5'] = {**SAMPLES['2017_v4'], 'data': '/eos/cms/store/user/ykao/ttsmeft/merged/2017_v5/nominal'}
# the 19 high-level features + era only (local/extract_features.py from 2017_v4); same events, so same points
SAMPLES['2017_v4_hl19'] = {
    **SAMPLES['2017_v4'],
    'data': '/eos/cms/store/user/ykao/topsbi/data/2017_v4_hl19/nominal',
    'features': str(REPO / 'features_reco_hl.yml'),
    'year_loc': 19,
    'njets_loc': None,
}


def sample_from_files(sample_yml, **extra):
    """SAMPLES entry from a local/samples/<sample>.yml and the roots / zero terms / cross points files it names
    (written by local/find_roots.py, find_zero_terms.py, find_cross_points.py); None while those do not exist yet."""
    if not (REPO / sample_yml).exists():  # local/ is not in git: skipped in a fresh checkout
        return None
    s = yaml.safe_load(open(REPO / sample_yml))
    if not all((REPO / s[k]).exists() for k in ('roots', 'zero_terms', 'cross_points')):
        return None
    roots = yaml.safe_load(open(REPO / s['roots']))['roots']
    cross = yaml.safe_load(open(REPO / s['cross_points']))
    level = cross['level']
    return {
        'data': s['data'], 'year_loc': s['year_loc'], 'njets_loc': s['njets_loc'], 'lumi': s['lumi'], 'eras': s['eras'],
        'roots': {wc: [roots[wc][lv]['c'] for lv in LEVELS] for wc in WCS},
        'cross': {f"{pair}_{p['best']}_{level}": p[p['best']]['point'] for pair, p in cross['points'].items()},
        'zero_terms': yaml.safe_load(open(REPO / s['zero_terms']))['zero_terms'],
        **extra,
    }


# full Run 2 (run2_v6_handoff.md): 74 features (61 of v4 + 12 reco) + era in col 73
_run2 = sample_from_files('local/samples/Run2_v6.yml', features=str(REPO / 'features_reco_v6.yml'))
if _run2:
    SAMPLES['Run2_v6'] = _run2
# full Run 2, complete skims and fixed 2017 norm; values written in from local/*_reco_Run2_v6b.yml
SAMPLES['Run2_v6b'] = {
    'data': '/eos/cms/store/user/ykao/ttsmeft/merged/Run2_v6b/nominal',
    'features': str(REPO / 'features_reco_v6.yml'),  # 74 columns
    'year_loc': 73,  # era column
    'njets_loc': 22,
    'lumi': [19.52, 16.81, 41.48, 59.83],
    'eras': ['2016APV', '2016', '2017', '2018'],
    # constructive roots c_p at 2.5 / 5 / 10% yield (find_roots.py); points +c_p and -c_p
    'roots': {
        'cQd1': [1.5556, 2.21036, 3.13635],
        'ctj1': [0.89717, 1.29233, 1.85155],
        'cQj31': [0.96414, 1.37843, 1.96447],
        'ctj8': [1.10371, 1.86938, 3.03295],
        'ctd1': [-1.45603, -2.08348, -2.97108],
        'ctd8': [2.35154, 3.7854, 5.88709],
        'ctGRe': [-0.07747, -0.15242, -0.29566],
        'ctGIm': [0.62733, 0.88731, 1.25498],
        'cQj11': [-0.97334, -1.38772, -1.97381],
        'cQj18': [1.36014, 2.2635, 3.61701],
        'ctu8': [1.87729, 3.04304, 4.75876],
        'cQd8': [2.32613, 3.71617, 5.74507],
        'ctu1': [-1.23192, -1.74646, -2.47413],
        'cQu1': [1.21587, 1.74766, 2.50014],
        'cQj38': [2.27902, 3.29881, 4.74264],
        'cQu8': [1.83337, 2.95323, 4.5953],
    },
    # one point per kept pair, each WC at its 5% root, diagonal with the highest n_eff/N (find_cross_points.py)
    'cross': {
        'cQd1_ctd1_pm_y5': {'cQd1': 2.21036, 'ctd1': 2.08348},
        'cQd1_ctd8_pp_y5': {'cQd1': 2.21036, 'ctd8': 3.7854},
        'cQd1_ctGRe_pp_y5': {'cQd1': 2.21036, 'ctGRe': -0.15242},
        'cQd1_ctGIm_pm_y5': {'cQd1': 2.21036, 'ctGIm': -0.88731},
        'cQd1_cQd8_pp_y5': {'cQd1': 2.21036, 'cQd8': 3.71617},
        'ctj1_cQj31_mm_y5': {'ctj1': -1.29233, 'cQj31': -1.37843},
        'ctj1_ctj8_pp_y5': {'ctj1': 1.29233, 'ctj8': 1.86938},
        'ctj1_ctGRe_pp_y5': {'ctj1': 1.29233, 'ctGRe': -0.15242},
        'ctj1_ctGIm_pm_y5': {'ctj1': 1.29233, 'ctGIm': -0.88731},
        'ctj1_cQj11_pm_y5': {'ctj1': 1.29233, 'cQj11': 1.38772},
        'ctj1_cQj18_pp_y5': {'ctj1': 1.29233, 'cQj18': 2.2635},
        'ctj1_cQj38_pp_y5': {'ctj1': 1.29233, 'cQj38': 3.29881},
        'cQj31_ctj8_mp_y5': {'cQj31': -1.37843, 'ctj8': 1.86938},
        'cQj31_ctGRe_mp_y5': {'cQj31': -1.37843, 'ctGRe': -0.15242},
        'cQj31_ctGIm_mm_y5': {'cQj31': -1.37843, 'ctGIm': -0.88731},
        'cQj31_cQj11_pm_y5': {'cQj31': 1.37843, 'cQj11': 1.38772},
        'cQj31_cQj18_mp_y5': {'cQj31': -1.37843, 'cQj18': 2.2635},
        'cQj31_cQj38_pp_y5': {'cQj31': 1.37843, 'cQj38': 3.29881},
        'ctj8_ctGRe_pp_y5': {'ctj8': 1.86938, 'ctGRe': -0.15242},
        'ctj8_ctGIm_pm_y5': {'ctj8': 1.86938, 'ctGIm': -0.88731},
        'ctj8_cQj11_pm_y5': {'ctj8': 1.86938, 'cQj11': 1.38772},
        'ctj8_cQj18_pp_y5': {'ctj8': 1.86938, 'cQj18': 2.2635},
        'ctj8_cQj38_pp_y5': {'ctj8': 1.86938, 'cQj38': 3.29881},
        'ctd1_ctd8_mp_y5': {'ctd1': 2.08348, 'ctd8': 3.7854},
        'ctd1_ctGRe_mp_y5': {'ctd1': 2.08348, 'ctGRe': -0.15242},
        'ctd1_ctGIm_mm_y5': {'ctd1': 2.08348, 'ctGIm': -0.88731},
        'ctd1_cQd8_mp_y5': {'ctd1': 2.08348, 'cQd8': 3.71617},
        'ctd8_ctGRe_pp_y5': {'ctd8': 3.7854, 'ctGRe': -0.15242},
        'ctd8_ctGIm_pm_y5': {'ctd8': 3.7854, 'ctGIm': -0.88731},
        'ctd8_cQd8_pp_y5': {'ctd8': 3.7854, 'cQd8': 3.71617},
        'ctGRe_ctGIm_pm_y5': {'ctGRe': -0.15242, 'ctGIm': -0.88731},
        'ctGRe_cQj11_pm_y5': {'ctGRe': -0.15242, 'cQj11': 1.38772},
        'ctGRe_cQj18_pp_y5': {'ctGRe': -0.15242, 'cQj18': 2.2635},
        'ctGRe_ctu8_pp_y5': {'ctGRe': -0.15242, 'ctu8': 3.04304},
        'ctGRe_cQd8_pp_y5': {'ctGRe': -0.15242, 'cQd8': 3.71617},
        'ctGRe_ctu1_pm_y5': {'ctGRe': -0.15242, 'ctu1': 1.74646},
        'ctGRe_cQu1_pp_y5': {'ctGRe': -0.15242, 'cQu1': 1.74766},
        'ctGRe_cQj38_pp_y5': {'ctGRe': -0.15242, 'cQj38': 3.29881},
        'ctGRe_cQu8_pp_y5': {'ctGRe': -0.15242, 'cQu8': 2.95323},
        'ctGIm_cQj11_mm_y5': {'ctGIm': -0.88731, 'cQj11': 1.38772},
        'ctGIm_cQj18_mp_y5': {'ctGIm': -0.88731, 'cQj18': 2.2635},
        'ctGIm_ctu8_mp_y5': {'ctGIm': -0.88731, 'ctu8': 3.04304},
        'ctGIm_cQd8_mp_y5': {'ctGIm': -0.88731, 'cQd8': 3.71617},
        'ctGIm_ctu1_mm_y5': {'ctGIm': -0.88731, 'ctu1': 1.74646},
        'ctGIm_cQu1_mp_y5': {'ctGIm': -0.88731, 'cQu1': 1.74766},
        'ctGIm_cQj38_mp_y5': {'ctGIm': -0.88731, 'cQj38': 3.29881},
        'ctGIm_cQu8_mp_y5': {'ctGIm': -0.88731, 'cQu8': 2.95323},
        'cQj11_cQj18_mp_y5': {'cQj11': 1.38772, 'cQj18': 2.2635},
        'cQj11_cQj38_pp_y5': {'cQj11': -1.38772, 'cQj38': 3.29881},
        'cQj18_cQj38_pp_y5': {'cQj18': 2.2635, 'cQj38': 3.29881},
        'ctu8_ctu1_pm_y5': {'ctu8': 3.04304, 'ctu1': 1.74646},
        'ctu8_cQu1_pp_y5': {'ctu8': 3.04304, 'cQu1': 1.74766},
        'ctu8_cQu8_pp_y5': {'ctu8': 3.04304, 'cQu8': 2.95323},
        'ctu1_cQu1_mp_y5': {'ctu1': 1.74646, 'cQu1': 1.74766},
        'ctu1_cQu8_mp_y5': {'ctu1': 1.74646, 'cQu8': 2.95323},
        'cQu1_cQu8_pp_y5': {'cQu1': 1.74766, 'cQu8': 2.95323},
    },
    # pairs without a term in this sample, 153 -> 89 terms (find_zero_terms.py, tol 1e-4)
    'zero_terms': [
        ['ctj1', 'cQd1'], ['cQj31', 'cQd1'], ['ctj8', 'cQd1'], ['ctd1', 'ctj1'],
        ['ctd1', 'cQj31'], ['ctd1', 'ctj8'], ['ctd8', 'ctj1'], ['ctd8', 'cQj31'],
        ['ctd8', 'ctj8'], ['cQj11', 'cQd1'], ['cQj11', 'ctd1'], ['cQj11', 'ctd8'],
        ['cQj18', 'cQd1'], ['cQj18', 'ctd1'], ['cQj18', 'ctd8'], ['ctu8', 'cQd1'],
        ['ctu8', 'ctj1'], ['ctu8', 'cQj31'], ['ctu8', 'ctj8'], ['ctu8', 'ctd1'],
        ['ctu8', 'ctd8'], ['ctu8', 'cQj11'], ['ctu8', 'cQj18'], ['cQd8', 'ctj1'],
        ['cQd8', 'cQj31'], ['cQd8', 'ctj8'], ['cQd8', 'cQj11'], ['cQd8', 'cQj18'],
        ['cQd8', 'ctu8'], ['ctu1', 'cQd1'], ['ctu1', 'ctj1'], ['ctu1', 'cQj31'],
        ['ctu1', 'ctj8'], ['ctu1', 'ctd1'], ['ctu1', 'ctd8'], ['ctu1', 'cQj11'],
        ['ctu1', 'cQj18'], ['ctu1', 'cQd8'], ['cQu1', 'cQd1'], ['cQu1', 'ctj1'],
        ['cQu1', 'cQj31'], ['cQu1', 'ctj8'], ['cQu1', 'ctd1'], ['cQu1', 'ctd8'],
        ['cQu1', 'cQj11'], ['cQu1', 'cQj18'], ['cQu1', 'cQd8'], ['cQj38', 'cQd1'],
        ['cQj38', 'ctd1'], ['cQj38', 'ctd8'], ['cQj38', 'ctu8'], ['cQj38', 'cQd8'],
        ['cQj38', 'ctu1'], ['cQj38', 'cQu1'], ['cQu8', 'cQd1'], ['cQu8', 'ctj1'],
        ['cQu8', 'cQj31'], ['cQu8', 'ctj8'], ['cQu8', 'ctd1'], ['cQu8', 'ctd8'],
        ['cQu8', 'cQj11'], ['cQu8', 'cQj18'], ['cQu8', 'cQd8'], ['cQu8', 'cQj38'],
    ],
}

# Run2_v6b with the 30 features of the reco feature study (feature_study/plan_spin_features.md; local/select_columns.py
# with features_reco_v6_sel30.yml); same events and coefs, so same points
SAMPLES['Run2_v6b_sel30'] = {
    **SAMPLES['Run2_v6b'],
    'data': '/eos/cms/store/user/ykao/ttsmeft/merged/Run2_v6b_sel30/nominal',
    'features': str(REPO / 'features_reco_v6b_sel30.yml'),  # 30 columns
    'year_loc': 29,
    'njets_loc': 5,
}

# Run2_v6b_sel30 with log1p on lep_pt, met_pt, b0_pt, b1_pt, q0_pt, ht (local/select_columns.py with
# features_reco_v6_sel30_log.yml); same columns, events and coefs, so same points
SAMPLES['Run2_v6b_sel30_log'] = {
    **SAMPLES['Run2_v6b_sel30'],
    'data': '/eos/cms/store/user/ykao/ttsmeft/merged/Run2_v6b_sel30_log/nominal',
    'features': str(REPO / 'features_reco_v6b_sel30_log.yml'),
}

# Run2_v7 (merged/Run2_v7): sel30_log + log1p of b0_mass, m_j0j1 and the pT of the 4 jet-assigned objects, 35 + era
# (local/select_columns.py with features_reco_v7_sel35_log_spec.yml). Points and zero terms from the full Run2_v7
# (local/samples/Run2_v7.yml, prep_sample.sub): same events and coefs; None until those files exist
_v7 = sample_from_files(
    'local/samples/Run2_v7.yml',
    data='/eos/cms/store/user/ykao/ttsmeft/merged/Run2_v7_sel35_log/nominal',
    features=str(REPO / 'features_reco_v7_sel35_log.yml'),  # written by select_columns.py
    year_loc=35,
    njets_loc=6,
)
if _v7:
    SAMPLES['Run2_v7_sel35_log'] = _v7

ap = argparse.ArgumentParser()
ap.add_argument('--sample', required=True, choices=sorted(SAMPLES))
ap.add_argument('--tag', help='name of this ensemble, e.g. hl_L2_N256', default='L3_128')
ap.add_argument('--depth', type=int, help='number of hidden layers', default=3)
ap.add_argument('--width', type=int, help='nodes per hidden layer', default=128)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--dropout', type=float, default=0.2, help='0: no Dropout layer')
ap.add_argument('--batch', type=int, default=10000)
ap.add_argument('--scheduler', choices=['cosine', 'plateau'], default='cosine')
ap.add_argument('--patience', type=int, default=20, help='early stopping')
ap.add_argument('--seeds', type=int, nargs='+', required=True, help='ensemble members, e.g. 0 1')
ap.add_argument('--reference', choices=['sm', 'generation'], default='sm',
                help='c0: the SM, or the generation point (ctGRe = ctGIm = -0.5, other WCs 1.5; adds one SM network)')
ap.add_argument('--results', help='default /eos/cms/store/user/$USER/topsbi/results/reco/<sample>/round1')
args = ap.parse_args()
S = SAMPLES[args.sample]
args.results = args.results or f"/eos/cms/store/user/{os.environ['USER']}/topsbi/results/reco/{args.sample}/round1"
sm = [1.0] + [0.0] * len(WCS)
generation = [1.0] + [-0.5 if wc in ('ctGRe', 'ctGIm') else 1.5 for wc in WCS]  # point the samples were generated at
c0 = sm if args.reference == 'sm' else generation


def point(values):
    c = list(sm)
    for wc, value in values.items():
        c[1 + WCS.index(wc)] = value
    return c


points = {}
for wc, roots in S['roots'].items():
    for level, c in zip(LEVELS, roots):
        points[f'{wc}_p_{level}'] = point({wc: c})
        points[f'{wc}_m_{level}'] = point({wc: -c})
points.update({name: point(values) for name, values in S['cross'].items()})
if args.reference == 'generation':
    points['SM'] = sm  # r_hat(x; theta_SM) is learned, not 1: the SM row of the ensemble fit (seeds.<s>.sm)

n_kept = (len(WCS) + 1) * (len(WCS) + 2) // 2 - len(S['zero_terms'])
n_rows = len(points) + (args.reference == 'sm')  # + the SM row, exactly 1 when c0 = SM
assert n_rows >= n_kept, f'{n_rows} rows of Theta < {n_kept} kept terms'  # docs/ensemble.md
out = REPO / 'configs/round1' / args.sample / args.tag
out.mkdir(parents=True, exist_ok=True)
zero_terms = out / 'zero_terms.yml'  # topsbi reads zero terms from a file
zero_terms.write_text(yaml.safe_dump({'zero_terms': S['zero_terms']}, default_flow_style=None))

network = [{'type': 'Linear', 'out': args.width, 'activation': 'LeakyReLU'}]
network += [{'type': 'Linear', 'in': args.width, 'out': args.width, 'activation': 'LeakyReLU',
             **({'dropout': args.dropout} if args.dropout else {})}
            for _ in range(args.depth - 1)]  # separate dicts: a repeated one makes yaml write &id001 / *id001
network += [{'type': 'Linear', 'in': args.width, 'out': 1, 'activation': 'Sigmoid'}]

common = {
    'lumi': S['lumi'],
    'eras': S['eras'],
    'year_loc': S['year_loc'],
    'wcs': WCS,
    'c0': c0,
    'features': S['features'],
}
seeds = {}
for seed in args.seeds:
    (out / f'seed_{seed}').mkdir(parents=True, exist_ok=True)
    seeds[seed] = {'networks': [], 'sm': None}  # sm None: c0 = SM, its row of R is 1 (build_ratio.fit_seed needs the key)
    listing = []
    for name, c1 in points.items():
        config = {
            'method': 'eft',
            'data': S['data'],
            **common,
            'closure_groups': [{'loc': S['year_loc']}]
            + ([{'loc': S['njets_loc'], 'label': 'jets', 'cap': 6}] if S['njets_loc'] is not None else []),
            'zero_terms': str(zero_terms),
            'c1': c1,
            'network': network,
            'seed': seed,
            'batchSize': args.batch,
            'learningRate': args.lr,
            'scheduler': args.scheduler,
            **({'factor': 0.5, 'lr_patience': 5} if args.scheduler == 'plateau' else {'warmup_epochs': 5}),
            'epochs': 200,
            'patience': args.patience,
            'device': 'cuda',
            'features_to_animate': [],
            'animate_per_epoch': 1000,  # no animation frames
            'name': f'{args.results}/{args.tag}/seed_{seed}/{name}',
        }
        path = out / f'seed_{seed}' / name / 'training.yml'  # one directory per network: validation names networks by it
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
        if name == 'SM' and args.reference == 'generation':
            seeds[seed]['sm'] = str(path)
        else:
            seeds[seed]['networks'].append(str(path))
        listing.append(str(path))
    (out / f'seed_{seed}' / 'list.txt').write_text('\n'.join(listing) + '\n')

validation = {
    'data': f"{S['data']}/validation.p",
    **common,
    'seeds': seeds,
    'device': 'cpu',
    'n_threads': 1,
    'workers': len(args.seeds),
    'name': f"{args.results}/{args.tag}/validation_seeds_{'_'.join(map(str, args.seeds))}",
}
vpath = out / f"validation_seeds_{'_'.join(map(str, args.seeds))}.yml"
vpath.write_text(yaml.safe_dump(validation, sort_keys=False, default_flow_style=None))
print(f'{len(points)} points x seeds {args.seeds} = {len(points) * len(args.seeds)} configs in {out}; {n_kept} kept terms')
print(f'condor lists: {out}/seed_<s>/list.txt; validation: {vpath}')
