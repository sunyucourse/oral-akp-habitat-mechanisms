#!/usr/bin/env python3
"""01_permanova_permdisp.py - assemble and validate the frozen per-cell
PERMANOVA / PERMDISP table (dual metric: Bray-Curtis Lingoes + Aitchison CLR).

The per-cell values were computed from the public per-sample abundance tables
(see data/DATA_SOURCES.md) with the frozen pipeline settings:
  PERMDISP: Lingoes-corrected metric PCoA, distance-to-spatial-median ratio
            R (case/control), sqrt(n/(n-1)) bias correction, nboot=2000
            bootstrap SE, nperm=9999 permutation P, seed = 20261204.
  PERMANOVA: pseudo-F and R2 on the same Lingoes-corrected distances,
            nperm=9999, seed = 20261204.
Those Monte Carlo results are frozen inputs (data/frozen_stats); this script
does not re-run them - it validates the frozen table's internal consistency
and emits the canonical per-cell table that downstream scripts consume.

Input : data/frozen_stats/cells_35_dual_metric.csv
Output: outputs/01_cells_35_validated.csv + console validation report
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261204  # frozen pipeline seed (documented; this script uses no RNG)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'frozen_stats'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

STRATA = [('local', 'fluid'), ('local', 'tissue'), ('local', 'biofilm'),
          ('systemic', 'fluid'), ('systemic', 'biofilm')]


def main():
    d = pd.read_csv(DATA / 'cells_35_dual_metric.csv')
    ok = []

    def check(name, cond, detail=''):
        ok.append(bool(cond))
        print(f'  [{"PASS" if cond else "FAIL"}] {name} {detail}')

    print('01_permanova_permdisp: validating frozen per-cell table')
    ids16 = sorted(d.loc[d['tech'] == '16S', 'id'].unique())
    idssg = sorted(d.loc[d['tech'] == 'shotgun', 'id'].unique())
    check('35 unique cells (27 16S + 8 shotgun)',
          len(ids16) == 27 and len(idssg) == 8,
          f'(16S={len(ids16)}, shotgun={len(idssg)})')
    check('70 rows = 35 cells x 2 metrics', len(d) == 70)
    per_cell = d.groupby(['tech', 'id'])['metric'].apply(
        lambda s: sorted(s) == ['aitchison', 'braycurtis']).all()
    check('every cell has both braycurtis and aitchison', per_cell)

    # R / logR / Wald CI consistency
    check('logR == log(R)', np.allclose(d['logR'], np.log(d['R']), atol=1e-12))
    inside = (d['R'] >= d['low'] - 1e-12) & (d['R'] <= d['high'] + 1e-12)
    check('R inside Wald CI for all rows', inside.all())
    se_ci = (np.log(d['high']) - np.log(d['low'])) / (2 * 1.959964)
    dmax = float((se_ci - d['SE']).abs().max())
    check('stored SE consistent with CI-derived SE (max diff < 5e-6)',
          dmax < 5e-6, f'(max diff {dmax:.2e})')

    # Lingoes correction non-negative; Aitchison needs ~none
    check('Lingoes correction >= 0 everywhere', (d['lingoes'] >= -1e-15).all())
    ai = d[(d['metric'] == 'aitchison') & (d['tech'] == 'shotgun')]
    check('Aitchison Lingoes correction ~ 0 (Euclidean CLR)',
          (ai['lingoes'] < 1e-9).all())

    # PERMANOVA fields complete and valid
    check('PERMANOVA fields complete (perm_F, perm_R2, perm_p)',
          d[['perm_F', 'perm_R2', 'perm_p']].notna().all().all())
    check('perm_R2 within [0, 1]', d['perm_R2'].between(0, 1).all())

    # Strata assignment covers all 35 cells
    bc = d[d['metric'] == 'braycurtis']
    assigned = bc.apply(lambda r: (r['disease_class'], r['habitat3']) in STRATA,
                        axis=1)
    check('all 35 cells map to the five disease-class x habitat strata',
          assigned.all())

    # Headline frozen counts
    n_r_gt1 = int((bc['R'] > 1).sum())
    check('Bray-Curtis R > 1 in 26/35 cells (S11b anchor)', n_r_gt1 == 26,
          f'(n={n_r_gt1})')

    bc16 = bc[bc['tech'] == '16S']
    n_perm = int((bc16['perm_p'] < 0.05).sum())
    n_disp = int((bc16['p'] < 0.05).sum())
    print(f'\n16S Bray-Curtis headline counts (Figure 1B): '
          f'PERMANOVA P<0.05: {n_perm}/27, PERMDISP P<0.05: {n_disp}/27')
    by_stratum = bc.groupby(['disease_class', 'habitat3']).size()
    print('cells per stratum:', dict(by_stratum))

    out = OUT / '01_cells_35_validated.csv'
    d.to_csv(out, index=False)
    print(f'\nsaved {out.relative_to(ROOT)}')
    if not all(ok):
        raise SystemExit('validation FAILED')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
