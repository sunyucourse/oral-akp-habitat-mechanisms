#!/usr/bin/env python3
"""02_two_stage_reml_metareg.py - stratified REML/HK pools, joint 16S+shotgun
pools, the S11b overall two-stage REML, and the 16S habitat meta-regression.

Four blocks, all deterministic given the frozen per-cell inputs:
  A. 16S five-stratum two-stage pools (within-origin REML -> cross-origin
     REML + modified HK), both metrics, main and main+extension scopes.
     Validated against data/frozen_stats/meta16s_pools.csv.
  B. Joint 35-cell five-stratum pools (16S origin-nested stage-1 + shotgun
     cells via plain REML; frozen joint35 pattern), main+extension scope.
     Validated against data/frozen_stats/joint35_pools.csv.
  C. S11b overall pools (within-origin fixed-effect -> cross-origin REML +
     modified HK): All 35 contrasts and Non-local-biofilm 26 contrasts.
     16S SE is derived from the frozen Wald CI exactly as in the frozen
     pipeline; validated against data/frozen_stats/S11b_Overall_REML.csv.
  D. 16S main-21-cell REML meta-regression: habitat model (biofilm
     reference) with omnibus Q_M and R2_meta, plus the disease-class model.
     Validated against data/frozen_stats/metareg_omnibus_habitat.csv and
     data/frozen_stats/meta16s_regs.csv.

Input : data/frozen_stats/cells_35_dual_metric.csv (+ validation targets)
Output: outputs/02_stratified_pools.csv, outputs/02_joint35_pools.csv,
        outputs/02_S11b_Overall_REML.csv, outputs/02_meta16s_metareg.csv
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
STRATUM = {k: f'{k[0]} x {k[1]}' for k in STRATA}
TOL = 5e-9
PASS = []


def check(name, cond, detail=''):
    PASS.append(bool(cond))
    print(f'  [{"PASS" if cond else "FAIL"}] {name} {detail}')


def load_cells():
    d = pd.read_csv(DATA / 'cells_35_dual_metric.csv')
    return d


def block_a(d):
    print('\nA. 16S five-stratum two-stage pools (frozen meta16s pattern)')
    target = pd.read_csv(DATA / 'meta16s_pools.csv')
    rows = []
    for metric in ['braycurtis', 'aitchison']:
        m = d[(d['tech'] == '16S') & (d['metric'] == metric)]
        for scope, sub in [('main', m[m['layer'] == 'main']),
                           ('main_ext', m)]:
            for dc, hab in STRATA:
                q = sub[(sub['disease_class'] == dc)
                        & (sub['habitat3'] == hab)].copy()
                if not len(q):
                    continue
                q['eff'], q['se'] = q['logR'], q['SE']
                r = ar.pool_16s_two_stage(q)
                r.update(metric=metric, scope=scope,
                         stratum='class_x_habitat', disease_class=dc,
                         habitat=hab, R_beta=float(np.exp(r['beta'])))
                rows.append(r)
    got = pd.DataFrame(rows)
    t = target[target['stratum'] == 'class_x_habitat'].set_index(
        ['metric', 'scope', 'disease_class', 'habitat'])
    g = got.set_index(['metric', 'scope', 'disease_class', 'habitat'])
    check('row count matches frozen', len(got) == len(t),
          f'({len(got)} vs {len(t)})')
    dv = max(abs(g['R_beta'] - np.exp(t['beta'])).max(),
             abs(g['SE'] - t['SE']).max(),
             np.nanmax(abs(g['hk_low'] - t['hk_low'])),
             np.nanmax(abs(g['hk_high'] - t['hk_high'])))
    check('beta/SE/HK match frozen (<5e-9)', dv < TOL, f'(max dev {dv:.2e})')
    di2 = np.nanmax(abs(g['I2'] - t['I2']))
    check('I2 matches frozen (<1e-7)', di2 < 1e-7, f'(max dev {di2:.2e})')
    got.to_csv(OUT / '02_stratified_pools.csv', index=False)


def block_b(d):
    print('\nB. Joint 35-cell five-stratum pools (frozen joint35 pattern)')
    target = pd.read_csv(DATA / 'joint35_pools.csv')
    target = target[target['scope'] == 'main_ext'].set_index(
        ['disease_class', 'habitat']).sort_index()
    bc = d[d['metric'] == 'braycurtis']
    rows = []
    for dc, hab in STRATA:
        q16 = bc[(bc['tech'] == '16S') & (bc['disease_class'] == dc)
                 & (bc['habitat3'] == hab)].copy()
        qsg = bc[(bc['tech'] == 'shotgun') & (bc['disease_class'] == dc)
                 & (bc['habitat3'] == hab)].copy()
        q16['eff'], q16['se'] = q16['logR'], q16['SE']
        qsg['eff'], qsg['se'] = qsg['logR'], qsg['SE']
        r = ar.pool_joint(q16, qsg)
        rows.append(dict(disease_class=dc, habitat=hab,
                         K_16S_cells=len(q16), K_shotgun_cells=len(qsg),
                         K_cohorts_joint=r['K_units'], R_joint=np.exp(r['beta']),
                         wald_low=np.exp(r['wald_low']),
                         wald_high=np.exp(r['wald_high']),
                         hk_low=np.exp(r['hk_low']) if np.isfinite(r['hk_low'])
                         else np.nan,
                         hk_high=np.exp(r['hk_high']) if np.isfinite(r['hk_high'])
                         else np.nan,
                         I2_pct=r['I2'], p=r['p'], hk_p=r['hk_p'],
                         pi_low=np.exp(r['pi_low']) if np.isfinite(r['pi_low'])
                         else np.nan,
                         pi_high=np.exp(r['pi_high']) if np.isfinite(r['pi_high'])
                         else np.nan))
    got = pd.DataFrame(rows).set_index(['disease_class', 'habitat']).sort_index()
    dv = max(abs(got['R_joint'] - target['R_joint']).max(),
             np.nanmax(abs(got['hk_low'] - target['hk_low'])),
             np.nanmax(abs(got['hk_high'] - target['hk_high'])))
    check('joint R / HK match frozen (<5e-9)', dv < TOL, f'(max dev {dv:.2e})')
    dk = (got['K_cohorts_joint'] == target['K_cohorts_joint']).all()
    check('K_cohorts_joint matches frozen', dk,
          f"({dict(got['K_cohorts_joint'])})")
    di2 = np.nanmax(abs(got['I2_pct'] - target['I2_pct']))
    check('I2 matches frozen (<1e-5)', di2 < 1e-5, f'(max dev {di2:.2e})')
    got.reset_index().to_csv(OUT / '02_joint35_pools.csv', index=False)


def s11b_frame(d):
    """Frozen S11b per-cell frame: BC logR; 16S SE derived from the frozen
    Wald CI (exactly as the frozen pipeline); shotgun SE as stored."""
    bc = d[d['metric'] == 'braycurtis'].copy()
    se = bc['SE'].to_numpy().copy()
    m16 = (bc['tech'] == '16S').to_numpy()
    se[m16] = ((np.log(bc.loc[m16, 'high']) - np.log(bc.loc[m16, 'low']))
               / (2 * 1.959964)).to_numpy()
    bc['SE_use'] = se
    return bc


def block_c(d):
    print('\nC. S11b overall two-stage REML (within-origin FE -> REML + HK)')
    target = pd.read_csv(DATA / 'S11b_Overall_REML.csv')
    q = s11b_frame(d)
    rows = []
    for scope, sub in [('All 35 contrasts', q),
                       ('Non-local-biofilm 26 contrasts',
                        q[~((q['disease_class'] == 'local')
                            & (q['habitat3'] == 'biofilm'))])]:
        q2 = sub[['id', 'origin', 'logR', 'SE_use']].rename(
            columns={'SE_use': 'SE'})
        r, k_units = ar.s11b_two_stage(q2)
        rows.append(dict(Scope=scope, K_cohorts=k_units, K_cells=len(sub),
                         n_R_gt1=int((sub['R'] > 1).sum()),
                         n_R_lt1=int((sub['R'] < 1).sum()),
                         Pooled_R=float(np.exp(r['beta'])), logR=r['beta'],
                         SE=r['SE'], Wald_low=float(np.exp(r['wald_low'])),
                         Wald_high=float(np.exp(r['wald_high'])), Wald_P=r['p'],
                         HK_low=float(np.exp(r['hk_low'])), HK_high=float(np.exp(r['hk_high'])),
                         HK_P=r['hk_p'], I2_pct=r['I2'], tau2=r['tau2']))
    got = pd.DataFrame(rows).set_index('Scope')
    t = target.set_index('Scope')
    for col in ['K_cohorts', 'K_cells', 'n_R_gt1', 'n_R_lt1']:
        check(f'{col} matches frozen', (got[col] == t[col]).all(),
              f'({list(got[col])})')
    dv = max(abs(got['Pooled_R'] - t['Pooled_R']).max(),
             abs(got[['Wald_low', 'Wald_high', 'HK_low', 'HK_high']]
                 - t[['Wald_low', 'Wald_high', 'HK_low', 'HK_high']]).max().max(),
             abs(got['Wald_P'] - t['Wald_P']).max(),
             abs(got['HK_P'] - t['HK_P']).max())
    check('R / CI / P match frozen (<5e-9)', dv < TOL, f'(max dev {dv:.2e})')
    got.reset_index().to_csv(OUT / '02_S11b_Overall_REML.csv', index=False)
    print(got[['Pooled_R', 'Wald_low', 'Wald_high', 'Wald_P', 'HK_low',
               'HK_high', 'HK_P', 'I2_pct']].round(4).to_string())


def block_d(d):
    print('\nD. 16S main-21 REML meta-regression (habitat + disease class)')
    om = pd.read_csv(DATA / 'metareg_omnibus_habitat.csv')
    regs = pd.read_csv(DATA / 'meta16s_regs.csv')
    rows = []
    for metric in ['braycurtis', 'aitchison']:
        s = d[(d['tech'] == '16S') & (d['metric'] == metric)
              & (d['layer'] == 'main')].reset_index(drop=True)
        check(f'{metric}: 21 main cells', len(s) == 21, f'(n={len(s)})')
        y, se = s['logR'].to_numpy(), s['SE'].to_numpy()
        X = np.c_[np.ones(len(s)),
                  (s['habitat3'] == 'fluid').astype(float),
                  (s['habitat3'] == 'tissue').astype(float)]
        null = ar.meta_reml(y, se)
        fit = ar.meta_reg_qm(y, se, X)
        r2 = ar.r2_meta(null['tau2'], fit['tau2'])
        t = om[om['metric'] == metric]
        qm_row = t[t['term'].str.contains('OMNIBUS')].iloc[0]
        check(f'{metric}: omnibus Q_M matches frozen', abs(fit['Q_M'] - qm_row['coef']) < 1e-6,
              f"({fit['Q_M']:.4f} vs {qm_row['coef']:.4f})")
        check(f'{metric}: omnibus P matches frozen', abs(fit['Q_M_p'] - qm_row['p']) < 1e-6,
              f"({fit['Q_M_p']:.6f} vs {qm_row['p']:.6f})")
        coefs = dict(zip(['fluid vs biofilm', 'tissue vs biofilm'], fit['beta'][1:]))
        ses = np.sqrt(np.diag(fit['covb']))[1:]
        for (term, b, s_i) in zip(['fluid vs biofilm', 'tissue vs biofilm'],
                                  fit['beta'][1:], ses):
            tr = t[t['term'] == term].iloc[0]
            ok = (abs(b - tr['coef']) < 1e-6
                  and abs(b - 1.96 * s_i - tr['wald_low']) < 1e-6
                  and abs(b + 1.96 * s_i - tr['wald_high']) < 1e-6)
            check(f'{metric}: term "{term}" coef + Wald CI match frozen', ok,
                  f'({b:.6f})')
        t_row = t[t['term'].str.contains('tau2_null')].iloc[0]
        check(f'{metric}: tau2_null / tau2_resid / R2_meta match frozen',
              abs(null['tau2'] - t_row['coef']) < 1e-9
              and abs(fit['tau2'] - t_row['SE']) < 1e-9
              and abs(r2 - t_row['p']) < 1e-6,
              f'(R2_meta={r2:.4f})')
        rows.append(dict(metric=metric, model='habitat', K_cells=len(s),
                         Q_M=fit['Q_M'], Q_M_df=fit['Q_M_df'], Q_M_p=fit['Q_M_p'],
                         tau2_null=null['tau2'], tau2_resid=fit['tau2'],
                         R2_meta=r2,
                         coef_fluid_vs_biofilm=coefs['fluid vs biofilm'],
                         coef_tissue_vs_biofilm=coefs['tissue vs biofilm']))
    s = d[(d['tech'] == '16S') & (d['metric'] == 'braycurtis')
          & (d['layer'] == 'main')].reset_index(drop=True)
    X = np.c_[np.ones(len(s)), (s['disease_class'] == 'systemic').astype(float)]
    fit = ar.meta_reg_qm(s['logR'].to_numpy(), s['SE'].to_numpy(), X)
    tr = regs[(regs['metric'] == 'braycurtis')
              & (regs['model'] == 'disease_class')].iloc[0]
    check('disease-class model Q_M P matches frozen (Figure 2B P=0.61)',
          abs(fit['Q_M_p'] - tr['p']) < 1e-6, f"({fit['Q_M_p']:.4f} vs {tr['p']:.4f})")
    rows.append(dict(metric='braycurtis', model='disease_class', K_cells=len(s),
                     Q_M=fit['Q_M'], Q_M_df=fit['Q_M_df'], Q_M_p=fit['Q_M_p'],
                     tau2_null=tr['tau2_null'], tau2_resid=fit['tau2'],
                     R2_meta=ar.r2_meta(tr['tau2_null'], fit['tau2']),
                     coef_fluid_vs_biofilm=np.nan, coef_tissue_vs_biofilm=np.nan))
    pd.DataFrame(rows).to_csv(OUT / '02_meta16s_metareg.csv', index=False)


def main():
    print('02_two_stage_reml_metareg: recomputing and validating pools')
    d = load_cells()
    block_a(d)
    block_b(d)
    block_c(d)
    block_d(d)
    if not all(PASS):
        raise SystemExit('validation FAILED')
    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
