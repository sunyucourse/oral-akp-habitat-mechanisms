#!/usr/bin/env python3
"""04_null_baselga_dominance.py - meta layer for the ecological mechanism
modules: PF null model (M1), Baselga turnover/nestedness partition (M2), and
dominance/diversity Hedges' g (M3).

The per-cell mechanism values (data/frozen_stats/M1/M2/M3 CSVs) were computed
from the public per-sample abundance tables with the frozen pipeline
(seed = 20261204). This script recomputes, deterministically, the whole
pooled layer and validates it against the frozen pooled tables:
  - five-stratum pools for every M1/M2/M3 metric: 16S two-stage
    (within-origin REML -> cross-origin REML + modified HK) and joint
    (16S origin-nested stage-1 + shotgun cells via plain REML),
    validated against data/frozen_stats/mechanism_meta_pools.csv;
  - 16S main-cell habitat omnibus meta-regression (fluid reference) per
    metric: Q_M, Q_M P, tau2_null/tau2_resid, R2_meta, validated against
    data/frozen_stats/mechanism_meta_omnibus.csv.

Input : data/frozen_stats/M1_null_model_cells.csv,
        data/frozen_stats/M2_baselga_cells.csv,
        data/frozen_stats/M3_dominance_cells.csv (+ validation targets)
Output: outputs/04_mechanism_meta_pools.csv,
        outputs/04_mechanism_meta_omnibus.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import akp_reml as ar  # noqa: E402

SEED = 20261204  # frozen pipeline seed (documented; this script uses no RNG)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'frozen_stats'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

STRATA = [('local', 'fluid'), ('local', 'tissue'), ('local', 'biofilm'),
          ('systemic', 'fluid'), ('systemic', 'biofilm')]
PASS = []


def check(name, cond, detail=''):
    PASS.append(bool(cond))
    print(f'  [{"PASS" if cond else "FAIL"}] {name} {detail}')


def metric_frames():
    """Yield (module, metric, scope, frame[eff,se,...]) for every M1-M3 metric."""
    def load(name):
        return pd.read_csv(DATA / name)

    m1 = load('M1_null_model_cells.csv')
    for eff, se in [('delta_NST', 'delta_NST_SE'),
                    ('delta_SES_BC', 'delta_SES_SE'),
                    ('delta_frac_stoch', 'delta_frac_SE')]:
        f = m1.dropna(subset=[eff, se]).copy()
        f['eff'], f['se'] = f[eff], f[se]
        yield 'M1', eff, 'primary', f

    m2 = load('M2_baselga_cells.csv')
    for rule, scope in [('gt0', 'primary'), ('ge1e-4', 'sensitivity_ge1e-4')]:
        q = m2[m2['incidence_rule'] == rule]
        for eff, se in [('logR_pair_SOR', 'SE_logR_pair_SOR'),
                        ('logR_pair_turn', 'SE_logR_pair_turn'),
                        ('logR_pair_nest', 'SE_logR_pair_nest'),
                        ('delta_turn_share', 'delta_turn_share_SE'),
                        ('PERMDISP_SOR_logR', 'PERMDISP_SOR_SE'),
                        ('PERMDISP_turn_logR', 'PERMDISP_turn_SE')]:
            f = q.dropna(subset=[eff, se]).copy()
            if not len(f):
                continue
            f['eff'], f['se'] = f[eff], f[se]
            yield 'M2', eff, scope, f
    q = m2[m2['incidence_rule'] == 'gt0']
    f = q.dropna(subset=['logR_pair_BC', 'SE_logR_pair_BC']).copy()
    f['eff'], f['se'] = f['logR_pair_BC'], f['SE_logR_pair_BC']
    yield 'M2', 'logR_pair_BC', 'primary', f

    m3 = load('M3_dominance_cells.csv')
    for met, q in m3.groupby('metric'):
        f = q.dropna(subset=['hedges_g', 'g_se']).copy()
        f['eff'], f['se'] = f['hedges_g'], f['g_se']
        yield 'M3', f'g_{met}', 'primary', f


def pools_for(module, metric, scope, f):
    rows = []
    f16 = f[f['tech'] == '16S']
    fsg = f[f['tech'] == 'shotgun']
    for dc, hab in STRATA:
        q16 = f16[(f16['disease_class'] == dc) & (f16['habitat3'] == hab)]
        qsg = fsg[(fsg['disease_class'] == dc) & (fsg['habitat3'] == hab)]
        if len(q16):
            r = ar.pool_16s_two_stage(q16)
            r.update(module=module, metric=metric, scope=scope,
                     pool='16S_two_stage', stratum=f'{dc} x {hab}')
            rows.append(r)
        if len(q16) or len(qsg):
            r = ar.pool_joint(q16, qsg)
            r.update(module=module, metric=metric, scope=scope,
                     pool='joint', stratum=f'{dc} x {hab}')
            rows.append(r)
    return rows


def omnibus_for(module, metric, scope, f):
    s = f[(f['tech'] == '16S') & (f['layer'] == 'main')].reset_index(drop=True)
    if len(s) < 6:
        return []
    n = len(s)
    X = np.c_[np.ones(n), (s['habitat3'] == 'biofilm').astype(float).to_numpy(),
              (s['habitat3'] == 'tissue').astype(float).to_numpy()]
    null = ar.meta_reml(s['eff'].to_numpy(), s['se'].to_numpy())
    fit = ar.meta_reg_qm(s['eff'].to_numpy(), s['se'].to_numpy(), X)
    r2 = ar.r2_meta(null['tau2'], fit['tau2'])
    return [dict(module=module, metric=metric, scope=scope, K_cells=n,
                 Q_M=fit['Q_M'], Q_M_df=fit['Q_M_df'], Q_M_p=fit['Q_M_p'],
                 tau2_null=null['tau2'], tau2_resid=fit['tau2'], R2_meta=r2)]


def main():
    print('04_null_baselga_dominance: recomputing mechanism meta layer')
    pool_rows, omni_rows = [], []
    for module, metric, scope, f in metric_frames():
        pool_rows.extend(pools_for(module, metric, scope, f))
        omni_rows.extend(omnibus_for(module, metric, scope, f))
    pools = pd.DataFrame(pool_rows)
    omni = pd.DataFrame(omni_rows)

    tp = pd.read_csv(DATA / 'mechanism_meta_pools.csv')
    check('pools row count matches frozen', len(pools) == len(tp),
          f'({len(pools)} vs {len(tp)})')
    key = ['module', 'metric', 'scope', 'pool', 'stratum']
    g = pools.set_index(key).sort_index()
    t = tp.set_index(key).sort_index()
    check('pools keys match frozen', list(g.index) == list(t.index))
    dv = max(abs(g['beta'] - t['beta']).max(), abs(g['SE'] - t['SE']).max(),
             np.nanmax(abs(g['hk_low'] - t['hk_low'])),
             np.nanmax(abs(g['hk_high'] - t['hk_high'])))
    check('pooled beta/SE/HK match frozen (<5e-9)', dv < 5e-9,
          f'(max dev {dv:.2e})')
    di2 = np.nanmax(abs(g['I2'] - t['I2']))
    check('pooled I2 matches frozen (<1e-7)', di2 < 1e-7,
          f'(max dev {di2:.2e})')

    to = pd.read_csv(DATA / 'mechanism_meta_omnibus.csv')
    check('omnibus row count matches frozen', len(omni) == len(to),
          f'({len(omni)} vs {len(to)})')
    go = omni.set_index(['module', 'metric', 'scope']).sort_index()
    tt = to.set_index(['module', 'metric', 'scope']).sort_index()
    dq = max(abs(go['Q_M'] - tt['Q_M']).max(),
             abs(go['Q_M_p'] - tt['Q_M_p']).max(),
             np.nanmax(abs(go['R2_meta'] - tt['R2_meta'])))
    check('omnibus Q_M / P / R2_meta match frozen (<1e-6)', dq < 1e-6,
          f'(max dev {dq:.2e})')

    pools.to_csv(OUT / '04_mechanism_meta_pools.csv', index=False)
    omni.to_csv(OUT / '04_mechanism_meta_omnibus.csv', index=False)
    j = pools[(pools['pool'] == 'joint') & (pools['stratum'] == 'local x fluid')]
    print('\nlocal x fluid joint pools (headline):')
    print(j[['module', 'metric', 'beta', 'SE', 'hk_low', 'hk_high', 'I2']]
          .round(4).to_string(index=False))
    if not all(PASS):
        raise SystemExit('validation FAILED')
    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
