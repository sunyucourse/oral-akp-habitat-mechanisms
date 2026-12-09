#!/usr/bin/env python3
"""03_paired_within_host_did.py - within-host paired habitat
difference-in-differences (DiD) for the five paired cohorts.

Frozen per-cohort DiD contrasts (data/frozen_stats/paired_did_frozen.csv):
  Casey 2019 (plaque - saliva, periodontitis), PRJNA248613 (supragingival -
  saliva, periodontitis), Galimanas 2014 (subgingival - tongue and
  supragingival - tongue, periodontitis), HIV cohort (plaque - saliva,
  systemic), RA-China 2015 (dental - saliva, systemic; shotgun).
Each DiD contrast is the mean within-person habitat difference in dispersion
distance, with a paired t confidence interval and a sign-flip permutation P.

The RA-China Bray-Curtis DiD is additionally recomputed here from the
per-person paired distances (data/frozen_stats/ra_paired_plot_data.csv) and
must reproduce the frozen anchor beta = +0.06872 (95% CI 0.0327-0.1047).
The permutation P carries Monte Carlo error (nperm=9999), so it is compared
with tolerance 3e-4.

Input : data/frozen_stats/paired_did_frozen.csv,
        data/frozen_stats/ra_paired_plot_data.csv
Output: outputs/03_paired_did.csv + console validation report
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261204  # frozen pipeline seed for the sign-flip permutation
NPERM = 9999

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'frozen_stats'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

PASS = []


def check(name, cond, detail=''):
    PASS.append(bool(cond))
    print(f'  [{"PASS" if cond else "FAIL"}] {name} {detail}')


def main():
    print('03_paired_within_host_did: validating frozen DiD table + RA recompute')
    d = pd.read_csv(DATA / 'paired_did_frozen.csv')
    expected = {'Casey', 'P248613', 'Galimanas', 'Galimanas_supra', 'HIV',
                'RA-China'}
    check('six paired cohort contrasts present',
          set(d['cohort']) == expected, f'({sorted(d["cohort"])})')
    check('every cohort has both metrics',
          d.groupby('cohort')['metric'].apply(
              lambda s: sorted(s) == ['aitchison', 'braycurtis']).all())
    inside = (d['beta'] >= d['low'] - 1e-12) & (d['beta'] <= d['high'] + 1e-12)
    check('beta inside CI for all rows', inside.all())
    se_ci = (d['high'] - d['low']) / (2 * 1.959964)
    dmax = float((se_ci - d['SE']).abs().max())
    check('SE consistent with CI (max diff < 1e-3)', dmax < 1e-3,
          f'(max diff {dmax:.2e})')
    check('n_paired == n_case + n_ctrl',
          (d['n_paired'] == d['n_case'] + d['n_ctrl']).all())

    # ---- RA-China Bray-Curtis DiD recomputed from per-person distances
    ra = pd.read_csv(DATA / 'ra_paired_plot_data.csv')
    wide = ra.pivot_table(index=['person_key', 'group'], columns='habitat_name',
                          values='distance').reset_index()
    check('RA paired panel: 84 persons x 2 habitats',
          len(wide) == 84 and {'Saliva', 'Dental surface'} <= set(wide.columns),
          f'(n={len(wide)})')
    # DiD = mean(within-person habitat difference | case)
    #       - mean(within-person habitat difference | control)
    diff = (wide['Dental surface'] - wide['Saliva']).to_numpy()
    g = (wide['group'] == 'case').to_numpy()
    dc, dh = diff[g], diff[~g]
    beta = float(dc.mean() - dh.mean())
    # frozen SE: per-group (n-1) denominators
    se = float(np.sqrt(dc.var(ddof=1) / (len(dc) - 1)
                       + dh.var(ddof=1) / (len(dh) - 1)))
    lo, hi = beta - 1.959964 * se, beta + 1.959964 * se
    tstat = beta / np.sqrt(dc.var(ddof=1) / len(dc) + dh.var(ddof=1) / len(dh))
    t_p = float(2 * stats.t.sf(abs(tstat), len(diff) - 2))
    rng = np.random.default_rng(SEED)
    exceed = 0
    for _ in range(NPERM):
        gp = rng.permutation(g)
        dp = diff[gp].mean() - diff[~gp].mean()
        exceed += abs(dp) >= abs(beta) - 1e-15
    p_perm = (exceed + 1) / (NPERM + 1)
    fr = d[(d['cohort'] == 'RA-China') & (d['metric'] == 'braycurtis')].iloc[0]
    check('RA BC DiD beta matches frozen anchor (+0.06872)',
          abs(beta - fr['beta']) < 5e-6, f'({beta:.5f} vs {fr["beta"]:.5f})')
    check('RA BC DiD 95% CI matches frozen (0.0327-0.1047)',
          abs(lo - fr['low']) < 5e-6 and abs(hi - fr['high']) < 5e-6,
          f'([{lo:.4f}, {hi:.4f}])')
    check('RA BC DiD permutation P within Monte Carlo error of frozen',
          abs(p_perm - fr['p_perm']) < 3e-4,
          f'(recomputed {p_perm:.2e} vs frozen {fr["p_perm"]:.2e})')

    out = d.copy()
    out.attrs.clear()
    out.to_csv(OUT / '03_paired_did.csv', index=False)
    show = d[['cohort', 'pair', 'metric', 'n_paired', 'beta', 'low', 'high',
              'p_perm']]
    print('\n' + show.round(4).to_string(index=False))
    print(f'\nRA recompute: beta={beta:+.5f} CI=[{lo:.5f}, {hi:.5f}] '
          f'p_t={t_p:.2e} p_perm={p_perm:.2e}')
    print(f'saved {Path("outputs/03_paired_did.csv")}')
    if not all(PASS):
        raise SystemExit('validation FAILED')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
