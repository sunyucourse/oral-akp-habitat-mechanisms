#!/usr/bin/env python3
"""05_shapley_mediation_resistance.py - exact Shapley (LMG) engine shares,
dual-engine mediation, turnover-AKP regression, and biofilm resistance.

Blocks (all deterministic; validated 1:1 against the frozen
data/frozen_stats/S48_Shapley_Mediation.csv):
  MEDIATION : local fluid vs local biofilm (n=23; tissue excluded) BC logR
              gap; coefficient reduction (a - a')/a with dual engines
              (logR_pair_turn, delta_SES_BC) jointly. Target 75.0%.
              Alternative specifications (WLS; pair-level BC outcome) are
              reported alongside for honest sensitivity.
  SHAPLEY   : LMG decomposition (mean sequential R2 over all 3! orderings)
              of per-cell BC logR on three engines: pure turnover
              (logR_pair_turn), variable selection (delta_SES_BC), dominance
              release (-g_Top3_sum). Scopes: local n=23 and all 35.
  PANEL_B   : Pearson r / R2 / P of logR vs logR_pair_turn (Figure 4b).
  PANEL_D   : resistance % = (1 - joint_biofilm / joint_fluid) x 100 from the
              frozen joint mechanism pools (Figure 4d).

Input : data/frozen_stats/cells_35_dual_metric.csv,
        data/frozen_stats/M1_null_model_cells.csv,
        data/frozen_stats/M2_baselga_cells.csv,
        data/frozen_stats/M3_dominance_cells.csv,
        data/frozen_stats/mechanism_meta_pools.csv
Output: outputs/05_S48_Shapley_Mediation.csv + console validation report
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261204  # frozen pipeline seed (documented; this script uses no RNG)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'frozen_stats'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

PASS = []


def check(name, cond, detail=''):
    PASS.append(bool(cond))
    print(f'  [{"PASS" if cond else "FAIL"}] {name} {detail}')


def cell_frame():
    d_all = pd.read_csv(DATA / 'cells_35_dual_metric.csv')
    bc = d_all[d_all['metric'] == 'braycurtis'].copy()
    se = bc['SE'].to_numpy().copy()
    m16 = (bc['tech'] == '16S').to_numpy()
    se[m16] = ((np.log(bc.loc[m16, 'high']) - np.log(bc.loc[m16, 'low']))
               / (2 * 1.959964)).to_numpy()
    q = bc[['id', 'disease_class', 'habitat3', 'logR']].copy()
    q['SE'] = se
    m1 = pd.read_csv(DATA / 'M1_null_model_cells.csv')[['id', 'delta_SES_BC']]
    m2 = pd.read_csv(DATA / 'M2_baselga_cells.csv')
    m2 = m2[m2['incidence_rule'] == 'gt0'][['id', 'logR_pair_turn',
                                           'logR_pair_BC']]
    m3 = pd.read_csv(DATA / 'M3_dominance_cells.csv')
    m3 = m3[m3['metric'] == 'Top3_sum'][['id', 'hedges_g']]
    m3 = m3.rename(columns={'hedges_g': 'g_Top3_sum'})
    d = q.merge(m1, on='id').merge(m2, on='id').merge(m3, on='id')
    d['fluid'] = (d['habitat3'] == 'fluid').astype(float)
    d['DOM'] = -d['g_Top3_sum']          # dominance release (positive = release)
    return d


def ols(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, r2


def wls(y, X, w):
    X = np.column_stack([np.ones(len(X)), X])
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return b


def lmg_shares(y, Z):
    """LMG/Shapley: each predictor's mean sequential R2 over all orderings."""
    p = Z.shape[1]
    acc = np.zeros(p)
    for perm in itertools.permutations(range(p)):
        prev = 0.0
        for k, j in enumerate(perm):
            _, r2 = ols(y, Z[:, list(perm[:k + 1])])
            acc[j] += r2 - prev
            prev = r2
    return acc / math.factorial(p)


def main():
    print('05_shapley_mediation_resistance: recomputing S48 blocks')
    d = cell_frame()
    local = (d['disease_class'] == 'local') & (d['habitat3'] != 'tissue')
    check('local fluid+biofilm scope is n=23', int(local.sum()) == 23,
          f'(n={int(local.sum())})')
    rows = []

    # ---- MEDIATION (coefficient reduction, dual engines jointly)
    variants = []
    yv = {'frozen_logR': d['logR'], 'pair_logR_BC': d['logR_pair_BC']}
    for yname, yall in yv.items():
        y = yall[local].to_numpy()
        fl = d.loc[local, 'fluid'].to_numpy()
        E = d.loc[local, ['logR_pair_turn', 'delta_SES_BC']].to_numpy()
        b0, _ = ols(y, fl[:, None])
        b1, _ = ols(y, np.column_stack([fl, E]))
        a, a1 = b0[1], b1[1]
        variants.append((f'OLS/{yname}', a, a1, (a - a1) / a * 100))
        w = 1 / d.loc[local, 'SE'].to_numpy() ** 2
        b0w = wls(y, fl[:, None], w)
        b1w = wls(y, np.column_stack([fl, E]), w)
        variants.append((f'WLS/{yname}', b0w[1], b1w[1],
                         (b0w[1] - b1w[1]) / b0w[1] * 100))
    for name, a, a1, prop in variants:
        rows.append(dict(block='MEDIATION', scope='local_n23', n=23,
                         engine='dual(turn+SES)', stat=name,
                         value=round(prop, 4), target=75.0))
        print(f'  MEDIATION {name}: a={a:.4f} -> a\'={a1:.4f}  '
              f'prop={prop:.2f}% (target 75.0)')

    # ---- SHAPLEY (LMG)
    for scope, mask in [('local_n23', local), ('all_35', d.index == d.index)]:
        y = d.loc[mask, 'logR'].to_numpy()
        Z = d.loc[mask, ['logR_pair_turn', 'delta_SES_BC', 'DOM']].to_numpy()
        sh = lmg_shares(y, Z)
        _, r2full = ols(y, Z)
        pct = sh / sh.sum() * 100
        for eng, v in zip(['turnover', 'variable_selection',
                           'dominance_release'], pct):
            rows.append(dict(block='SHAPLEY', scope=scope, n=int(mask.sum()),
                             engine=eng, stat='LMG_share_pct',
                             value=round(v, 4), target=np.nan))
        print(f'  SHAPLEY {scope}: shares={np.round(pct, 2)}% '
              f'R2_full={r2full:.4f}')

    # ---- PANEL_B
    for scope, mask in [('local_n23', local), ('all_35', d.index == d.index)]:
        x, y = d.loc[mask, 'logR_pair_turn'], d.loc[mask, 'logR']
        r, p = stats.pearsonr(x, y)
        rows.append(dict(block='PANEL_B', scope=scope, n=int(mask.sum()),
                         engine='', stat='pearson_r', value=r,
                         target=0.71 if scope == 'local_n23' else 0.58))
        rows.append(dict(block='PANEL_B', scope=scope, n=int(mask.sum()),
                         engine='', stat='R2_pct', value=round(r ** 2 * 100, 4),
                         target=50.9 if scope == 'local_n23' else np.nan))
        rows.append(dict(block='PANEL_B', scope=scope, n=int(mask.sum()),
                         engine='', stat='P', value=p,
                         target=0.00013 if scope == 'local_n23' else np.nan))
        print(f'  PANEL_B {scope}: r={r:+.4f} R2={r**2*100:.2f}% P={p:.2e}')

    # ---- PANEL_D (joint pools from the mechanism meta layer)
    pools = pd.read_csv(DATA / 'mechanism_meta_pools.csv')
    spec = [('Paired Bray-Curtis', 'logR_pair_BC'),
            ('Variable selection (SES)', 'delta_SES_BC'),
            ('Core-lock release (RC stochastic)', 'delta_frac_stoch'),
            ('Richness (observed S)', 'g_Observed_S'),
            ('Pure turnover', 'logR_pair_turn'),
            ('Dominance release (Top3)', 'g_Top3_sum')]
    targets = dict(zip([s[0] for s in spec], [130.4, 92.6, 85.9, 67.6,
                                              64.3, 40.5]))
    for label, met in spec:
        f = pools[(pools['metric'] == met) & (pools['pool'] == 'joint')
                  & (pools['stratum'] == 'local x fluid')]['beta'].iloc[0]
        b = pools[(pools['metric'] == met) & (pools['pool'] == 'joint')
                  & (pools['stratum'] == 'local x biofilm')]['beta'].iloc[0]
        res = (1 - b / f) * 100
        rows.append(dict(block='PANEL_D', scope='joint', n=np.nan, engine=label,
                         stat='resistance_pct', value=round(res, 4),
                         target=targets[label]))
        print(f'  PANEL_D {label}: fluid={f:+.4f} biofilm={b:+.4f} -> '
              f'{res:.2f}% (target {targets[label]})')

    out = pd.DataFrame(rows)
    out.to_csv(OUT / '05_S48_Shapley_Mediation.csv', index=False)

    # ---- 1:1 validation against the frozen S48 table
    fr = pd.read_csv(DATA / 'S48_Shapley_Mediation.csv')
    check('row count matches frozen S48', len(out) == len(fr),
          f'({len(out)} vs {len(fr)})')
    for frame in (out, fr):
        frame['engine'] = frame['engine'].fillna('')
    key = ['block', 'scope', 'engine', 'stat']
    g = out.set_index(key).sort_index()
    t = fr.set_index(key).sort_index()
    check('keys match frozen S48', list(g.index) == list(t.index))
    dv = np.nanmax(abs(g['value'] - t['value']))
    check('all values match frozen S48 (<1e-4)', dv < 1e-4,
          f'(max dev {dv:.2e})')

    if not all(PASS):
        raise SystemExit('validation FAILED')
    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
