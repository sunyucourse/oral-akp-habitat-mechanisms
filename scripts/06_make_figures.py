#!/usr/bin/env python3
"""06_make_figures.py - reproduce the four main figures (PDF + 300 DPI PNG).

  Figure 1  dual-layer landscape (design + PERMANOVA/PERMDISP decoupling)
  Figure 2  joint 35-contrast forest + habitat moderation + caries diagnostic
  Figure 3  metric divergence (Bray-Curtis vs Aitchison)
  Figure 4  mechanism synthesis (disassembly / turnover regression /
            Shapley engine shares / biofilm resistance)

All values come from data/frozen_stats (validated by scripts 01-05).
Visual encoding: colour = oral habitat (Fluid #0072CE, Tissue #C0428A,
Biofilm #ED8B00); fill = per-cell PERMDISP significance (P<0.05 solid,
n.s. white face); extension tier marked by a dagger on cohort names.
Segment counts in Figure 1A and the caries diagnostic annotation in
Figure 2C are design constants taken from Table 1 / the frozen caries
diagnostic (S08/S09).

Input : data/frozen_stats/*.csv
Output: outputs/figures/Figure_1..4 .pdf/.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from akp_style import (apply_style, PALETTE, BLUE, ORANGE, OLIVE, GRAY, LIGHT,
                       PINK, HAB_COL, CLS_COL, TECH_M, PUB_W, STRAT_ORDER,
                       STRAT_NAME, panel, tidy, save)  # noqa: E402

SEED = 20261204  # frozen pipeline seed (documented; figures use no RNG)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'frozen_stats'
FIGOUT = ROOT / 'outputs' / 'figures'

# ------------------------------------------------------------- clean labels
L16 = {
    'Guo_saliva_perio': 'Guo 2026 · saliva (PD)',
    'Guo_saliva_HTN': 'Guo 2026 · saliva (HTN)',
    'Guo_saliva_perioInHTN': 'Guo 2026 · saliva (PD in HTN)',
    'Wang_Bios_Perera2018XXXXX_OSCC': 'Perera 2018 · tissue (OSCC)',
    'Wang_Bios_Sarkar2021XXXXX_OSCC': 'Sarkar 2021 · tissue (OSCC)',
    'Wang_Bios_Yang2021XXXXXXX_OSCC': 'Yang 2021 · tissue (OSCC)',
    'Wang_Swab_Schmidt2014XXXX_OSCC': 'Schmidt 2014 · swab (OSCC)',
    'Wang_Swab_Schmidt2014XXXX_OPMD': 'Schmidt 2014 · swab (OPMD)',
    'Wang_Swab_Zhang2019XXXXXX_OSCC': 'Zhang 2019 · swab (OSCC)',
    'Wang_Swab_Zhao2017XXXXXXX_OSCC': 'Zhao 2017 · swab (OSCC)',
    'HIV_fluid': 'SRP058922 · saliva (HIV)',
    'HIV_biofilm': 'SRP058922 · plaque (HIV)',
    'OLP_saliva': 'SRP067603 · saliva (OLP)',
    'Casey_saliva': 'Casey 2019 · saliva (PD)',
    'Casey_plaque': 'Casey 2019 · plaque (PD)',
    'Galimanas_subg': 'Galimanas 2014 · subgingival (PD)',
    'Galimanas_supra': 'Galimanas 2014 · supragingival (PD)',
    'Galimanas_tongue': 'Galimanas 2014 · tongue (PD)',
    'P248613_saliva': 'PRJNA248613 · saliva (PD)',
    'P248613_supra': 'PRJNA248613 · supragingival (PD)',
    'P269205_subg': 'PRJNA269205 · subgingival (PD)',
    'Kirst_subg': 'Kirst 2015 · subgingival (PD)',
    'Caries_dentition': 'SRP104798 · dentition (caries)',
    'Liyan_plaque_caries': 'PRJNA330533 · plaque (caries)',
    'Leukemia_oral': 'PRJNA232543 · oral rinse (ALL)',
    'Mucositis_saliva_base': 'PRJNA399163 · saliva (cancer)',
    'Leukoplakia_swab': 'Amer 2017 · swab (leukoplakia)',
}
LSG = {'PRJNA396840': 'PD · Denmark 2015', 'PRJNA678453': 'PD · Denmark 2018',
       'PRJNA717815': 'PD · Brazil', 'PRJNA1090491': 'RRMS · USA',
       'RA_saliva': 'RA · saliva', 'RA_dental_unspecified': 'RA · dental',
       'Peri_implantitis': 'Peri-implantitis · Italy', 'CRC_France': 'CRC · France'}


def load_all():
    cells = pd.read_csv(DATA / 'cells_35_dual_metric.csv')
    df = cells[cells['tech'] == '16S'].copy()
    sg = cells[(cells['tech'] == 'shotgun')
               & (cells['metric'] == 'braycurtis')].copy()
    return dict(cells=cells, df=df, sg=sg,
                joint35=pd.read_csv(DATA / 'joint35_pools.csv'),
                omnibus=pd.read_csv(DATA / 'metareg_omnibus_habitat.csv'),
                caries=pd.read_csv(DATA / 'caries_loo.csv'),
                pools16=pd.read_csv(DATA / 'meta16s_pools.csv'),
                regs=pd.read_csv(DATA / 'meta16s_regs.csv'),
                mpools=pd.read_csv(DATA / 'mechanism_meta_pools.csv'),
                s48=pd.read_csv(DATA / 'S48_Shapley_Mediation.csv'))


# ------------------------------------------------------------------- Figure 1
def figure1(D):
    fig = plt.figure(figsize=(PUB_W, 6.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.28], wspace=0.34,
                          left=0.075, right=0.985, top=0.90, bottom=0.16)

    # Panel A: two-layer architecture, unique persons by habitat allocation
    # (segment counts are design constants from Table 1)
    ax = fig.add_subplot(gs[0, 0])
    seg_col = {'Fluid only': HAB_COL['fluid'], 'Tissue only': HAB_COL['tissue'],
               'Biofilm only': HAB_COL['biofilm'], 'Multi-habitat (paired)': GRAY}
    layers = [('Layer 2 · Shotgun\n13 cohorts · 8 clinical contrasts',
               [('Fluid only', 1191), ('Biofilm only', 94),
                ('Multi-habitat (paired)', 133)], 1418),
              ('Layer 1 · 16S\n19 cohorts · 27 contrasts',
               [('Fluid only', 477), ('Tissue only', 199), ('Biofilm only', 544),
                ('Multi-habitat (paired)', 227)], 1447)]
    for yi, (name, segs, total) in enumerate(layers):
        left = 0
        small_above = True
        for seg, n in segs:
            ax.barh(yi, n, left=left, height=0.52, color=seg_col[seg],
                    edgecolor='white', linewidth=0.8)
            if n >= 150:
                ax.text(left + n / 2, yi, f'{n:,}', ha='center', va='center',
                        fontsize=8.6, color='white', fontweight='semibold')
            else:
                dy = -0.36 if small_above else 0.36
                ax.text(left + n / 2, yi + dy, f'{n:,}', ha='center',
                        va='bottom' if small_above else 'top',
                        fontsize=8.0, color=seg_col[seg])
                small_above = not small_above
            left += n
        ax.text(left + 24, yi, f'{total:,}', va='center', fontsize=9,
                fontweight='semibold')
        ax.text(-28, yi, name, va='center', ha='right', fontsize=9,
                linespacing=1.3)
    ax.set_xlim(0, 1700)
    ax.set_ylim(1.45, -0.62)
    ax.set_yticks([])
    ax.set_xlabel('Strictly de-duplicated unique persons')
    ax.set_xticks([0, 500, 1000, 1500], ['0', '500', '1,000', '1,500'])
    handles = [Patch(facecolor=seg_col[s], label=s) for s in
               ['Fluid only', 'Tissue only', 'Biofilm only',
                'Multi-habitat (paired)']]
    ax.legend(handles=handles, frameon=False, fontsize=8.3, loc='upper center',
              bbox_to_anchor=(0.44, -0.135), ncol=2, columnspacing=1.1,
              handlelength=1.2)
    panel(ax, 'A', 'Dual-layer design\n2,865 subjects · 32 cohorts\n'
          '35 clinical contrasts', dx=-0.62)
    tidy(ax)

    # Panel B: PERMANOVA R2 vs PERMDISP R decoupling (16S, BC)
    ax = fig.add_subplot(gs[0, 1])
    bc = D['df'][D['df']['metric'] == 'braycurtis']
    for hab, col in HAB_COL.items():
        s = bc[bc['habitat'] == hab]
        sig = s['p'] < 0.05
        ax.scatter(s.loc[~sig, 'perm_R2'], s.loc[~sig, 'R'], s=30,
                   facecolor='white', edgecolor=col, linewidth=1.0, zorder=3)
        ax.scatter(s.loc[sig, 'perm_R2'], s.loc[sig, 'R'], s=34, facecolor=col,
                   edgecolor='white', linewidth=0.5, zorder=4,
                   label={'fluid': 'Fluid', 'tissue': 'Tissue',
                          'biofilm': 'Biofilm'}[hab])
    ax.axhline(1, color=GRAY, ls='--', lw=0.8)
    n_perm = int((bc['perm_p'] < 0.05).sum())
    n_disp = int((bc['p'] < 0.05).sum())
    ax.set_yscale('log')
    ax.set_yticks([0.9, 1.0, 1.1, 1.25], ['0.9', '1.0', '1.1', '1.25'])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel('PERMANOVA $R^2$ (Bray–Curtis)')
    ax.set_ylabel('PERMDISP dispersion ratio $R$')
    leg1 = ax.legend(frameon=False, fontsize=8.6, loc='upper left',
                     borderaxespad=0.3, handletextpad=0.25, title='Habitat',
                     title_fontsize=8.8)
    ax.add_artist(leg1)
    handles = [Line2D([], [], marker='o', mec=GRAY, mfc='white', lw=0,
                      label='PERMDISP n.s.'),
               Line2D([], [], marker='o', mec='white', mfc=GRAY, lw=0,
                      label='PERMDISP $P$<0.05')]
    ax.legend(handles=handles, frameon=False, fontsize=8.6, loc='upper center',
              bbox_to_anchor=(0.5, -0.135), ncol=2, handletextpad=0.25,
              columnspacing=1.0)
    ax.text(0.5, -0.250,
            f'PERMANOVA $P$<0.05: {n_perm}/27  ·  PERMDISP $P$<0.05: {n_disp}/27',
            transform=ax.transAxes, ha='center', va='top', fontsize=8.2,
            color='#4A4A4A')
    panel(ax, 'B', 'Centroid drift vs dispersion shift\n'
          '(27 16S contrasts, Bray–Curtis)', dx=-0.30)
    tidy(ax)
    save(fig, 'Figure_1_dual_layer_landscape', FIGOUT)


# ------------------------------------------------------------------- Figure 2
def joint_forest_rows(D):
    bc = D['df'][D['df']['metric'] == 'braycurtis']
    sg = D['sg']
    j = D['joint35']
    j = j[j['scope'] == 'main_ext'].set_index(['disease_class', 'habitat'])
    rows_by_strat = {}
    for dc, hab in STRAT_ORDER:
        rows = []
        q16 = bc[(bc['disease_class'] == dc) & (bc['habitat'] == hab)]
        for _, r in q16.iterrows():
            sig = bool(r['p'] < 0.05)
            rows.append(dict(
                label=L16[r['id']] + (' †' if r['layer'] == 'extension' else ''),
                beta=r['R'], low=r['low'], high=r['high'], color=HAB_COL[hab],
                mfc=HAB_COL[hab] if sig else 'white', marker='o',
                eligible=True))
        qsg = sg[(sg['disease_class'] == dc) & (sg['habitat'] == hab)]
        for _, r in qsg.iterrows():
            sig = bool(r['p'] < 0.05)
            rows.append(dict(
                label=LSG[r['id']] + ('' if r['main'] else ' †'),
                beta=r['R'], low=r['low'], high=r['high'], color=HAB_COL[hab],
                mfc=HAB_COL[hab] if sig else 'white', marker='s',
                eligible=True))
        rows.sort(key=lambda r: -r['beta'])
        rj = j.loc[(dc, hab)]
        rows.append(dict(
            label=f"Joint REML · R={rj['R_joint']:.3f} · "
                  f"K={int(rj['K_cohorts_joint'])} ({int(rj['K_16S_cells'])}+"
                  f"{int(rj['K_shotgun_cells'])}) · I²={rj['I2_pct']:.0f}%",
            beta=rj['R_joint'], low=rj['wald_low'], high=rj['wald_high'],
            hk=(rj['hk_low'], rj['hk_high']), summary=True,
            color=HAB_COL[hab], mfc=HAB_COL[hab]))
        rows_by_strat[(dc, hab)] = rows
    return rows_by_strat


def figure2(D):
    rows_by_strat = joint_forest_rows(D)
    fig = plt.figure(figsize=(PUB_W, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.85, 1.0],
                          width_ratios=[1.25, 1.0], hspace=0.42, wspace=0.42,
                          left=0.035, right=0.99, top=0.965, bottom=0.145)

    # Panel A: grouped 35-contrast forest
    sub = gs[0, :].subgridspec(1, 2, width_ratios=[1.06, 1.30], wspace=.06)
    lab = fig.add_subplot(sub[0, 0])
    ax = fig.add_subplot(sub[0, 1])
    lab.axis('off')
    nrows = sum(len(v) for v in rows_by_strat.values()) + len(rows_by_strat)
    yy = np.arange(nrows)[::-1]
    for a in [lab, ax]:
        a.set_ylim(-.7, nrows - .2)
    y = 0
    jy_fluid = None
    for key in STRAT_ORDER:
        rows = rows_by_strat[key]
        head_y = yy[y]
        lab.text(0, head_y, STRAT_NAME[key], fontsize=9.6, fontweight='bold',
                 color=HAB_COL[key[1]], va='center')
        ax.axhline(head_y, color=LIGHT, lw=0.6, zorder=0)
        y += 1
        for r in rows:
            ry = yy[y]
            col = r.get('color', ORANGE)
            summ = r.get('summary', False)
            lab.text(0.02, ry, r['label'], va='center', fontsize=8.2,
                     fontweight='semibold' if summ else 'normal',
                     linespacing=1.18)
            if r.get('hk') is not None and np.all(np.isfinite(r['hk'])):
                hlo, hhi = r['hk']
                ax.plot([hlo, hhi], [ry, ry], color='#9A9A9A', lw=1.2, zorder=1)
                ax.plot([hlo, hlo], [ry - .07, ry + .07], color='#9A9A9A', lw=.8)
                ax.plot([hhi, hhi], [ry - .07, ry + .07], color='#9A9A9A', lw=.8)
            ax.plot([r['low'], r['high']], [ry, ry], color=col,
                    lw=2.6 if summ else 1.1, zorder=2)
            ax.plot(r['beta'], ry, marker='D' if summ else r.get('marker', 'o'),
                    ms=5.6 if summ else 4.0, mec=col,
                    mfc=r.get('mfc', col), mew=.9, zorder=3)
            if key == ('local', 'fluid') and summ:
                jy_fluid = ry
            y += 1
    ax.axvline(1, color=GRAY, ls='--', lw=.8, zorder=0)
    ax.set_xscale('log')
    ax.set_xlim(0.72, 1.62)
    ax.set_xticks([0.75, 1, 1.25, 1.5], ['0.75', '1.00', '1.25', '1.50'])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks([])
    ax.set_xlabel('Dispersion ratio $R$ (Bray–Curtis, case / control)',
                  fontsize=9)
    tidy(ax)
    ax.spines['left'].set_visible(False)
    j = D['joint35']
    rj = j[(j['scope'] == 'main_ext') & (j['disease_class'] == 'local')
           & (j['habitat'] == 'fluid')].iloc[0]
    pos = lab.get_position()
    fig.text(pos.x0, pos.y1 + .018, 'A', fontsize=13, fontweight='bold')
    fig.text(pos.x0 + .048, pos.y1 + .019,
             '35 clinical contrasts by stratum (Bray–Curtis)',
             fontsize=10.5, fontweight='semibold')
    ax.text(1.125, jy_fluid,
            f"HK [{rj['hk_low']:.3f}–{rj['hk_high']:.3f}] excludes 1",
            fontsize=8.2, fontweight='semibold', color=HAB_COL['fluid'],
            va='center', ha='left')
    h1 = [
        Line2D([], [], marker='o', lw=0, mfc=HAB_COL['fluid'],
               mec=HAB_COL['fluid'], label='Fluid'),
        Line2D([], [], marker='o', lw=0, mfc=HAB_COL['tissue'],
               mec=HAB_COL['tissue'], label='Tissue'),
        Line2D([], [], marker='o', lw=0, mfc=HAB_COL['biofilm'],
               mec=HAB_COL['biofilm'], label='Biofilm'),
        Line2D([], [], marker='o', lw=0, mfc=GRAY, mec='white', mew=.5,
               label='$P$<0.05, filled'),
        Line2D([], [], marker='o', lw=0, mfc='white', mec=GRAY,
               label='n.s., open'),
        Line2D([], [], marker='o', color='black', lw=0, label='16S'),
        Line2D([], [], marker='s', color='black', lw=0, label='Shotgun')]
    fig.legend(handles=h1, loc='lower left', bbox_to_anchor=(0.035, 0.062),
               ncol=7, frameon=False, fontsize=7.8, columnspacing=0.9,
               handletextpad=0.25)
    h2 = [Line2D([], [], color='black', lw=2.6,
                 label='Joint REML · Wald 95% CI'),
          Line2D([], [], color='#9A9A9A', lw=1.2, label='Modified HK 95% CI')]
    fig.legend(handles=h2, loc='lower left', bbox_to_anchor=(0.035, 0.028),
               ncol=2, frameon=False, fontsize=7.8, columnspacing=1.0,
               handletextpad=0.3)
    fig.text(0.335, 0.044, 'Colour = oral habitat · fill = per-cell PERMDISP '
                           'significance\n† extension tier (10–14 subjects/arm)',
             fontsize=7.8, color='#4A4A4A', va='center', linespacing=1.5)

    # Panel B: habitat meta-regression (BC)
    axb = fig.add_subplot(gs[1, 0])
    om = D['omnibus']
    ob = om[(om['metric'] == 'braycurtis')
            & om['term'].str.contains('vs')].copy()
    yy2 = np.arange(len(ob))[::-1]
    row_col = [HAB_COL['fluid'], HAB_COL['tissue']]
    for yv, (_, r), rc in zip(yy2, ob.iterrows(), row_col):
        axb.plot([r['wald_low'], r['wald_high']], [yv, yv], color=rc, lw=2.2)
        axb.plot(r['coef'], yv, marker='o', ms=5.5, color=rc)
        axb.text(r['wald_high'] + 0.008, yv,
                 f"$\\beta$={r['coef']:.4f}, $P$={r['p']:.4f}",
                 va='center', fontsize=8.6)
    axb.axvline(0, color=GRAY, ls='--', lw=.8)
    axb.set_yticks(yy2, ['Fluid vs biofilm', 'Tissue vs biofilm'])
    axb.set_ylim(-0.85, 1.6)
    axb.set_xlim(-0.06, 0.185)
    axb.set_xlabel('log $R$ coefficient (biofilm reference)')
    qm = om[(om['metric'] == 'braycurtis')
            & om['term'].str.contains('OMNIBUS')].iloc[0]
    dc = D['regs'][(D['regs']['metric'] == 'braycurtis')
                   & (D['regs']['model'] == 'disease_class')].iloc[0]
    axb.text(0.03, -0.62,
             f"Omnibus $Q_M$={qm['coef']:.2f} (df=2), $P$={qm['p']:.3f}\n"
             f"$R^2_{{meta}}$=65.2% · disease class $P$={dc['p']:.2f}",
             fontsize=8.6, va='center', linespacing=1.5)
    panel(axb, 'B', 'Habitat moderation\n(meta-regression, main cells)',
          dx=-0.46)
    tidy(axb)

    # Panel C: caries diagnostics (annotation constants from frozen S08/S09)
    axc = fig.add_subplot(gs[1, 1])
    loo = D['caries']
    sel = loo[((loo['metric'] == 'braycurtis') & (loo['scope'] == 'main'))
              | ((loo['metric'] == 'aitchison') & (loo['scope'] == 'main_ext'))]
    ypos = [0.85, 0.55, -0.05, -0.35]
    for i, (_, r) in enumerate(sel.iterrows()):
        y0, y1 = ypos[2 * i], ypos[2 * i + 1]
        axc.plot([r['full_wald_low'], r['full_wald_high']], [y0, y0],
                 color=GRAY, lw=2.0)
        axc.plot(r['full_R'], y0, marker='o', ms=5, color=GRAY)
        axc.plot([r['loo_wald_low'], r['loo_wald_high']], [y1, y1],
                 color=BLUE, lw=2.2)
        axc.plot(r['loo_R'], y1, marker='o', ms=5.4, color=BLUE)
        ty = (y1 - 0.16) if i == 0 else (y0 + 0.15)
        axc.text(1.10, ty, f"$R$ {r['full_R']:.3f} → {r['loo_R']:.3f}",
                 va='center', ha='center', fontsize=8.4)
    axc.axvline(1, color=GRAY, ls='--', lw=.8)
    axc.set_yticks([0.70, -0.20], ['Bray–Curtis\nmain tier', 'Aitchison\nmain+ext'],
                   fontsize=8.4)
    axc.set_ylim(-0.80, 1.62)
    axc.set_xlim(0.90, 1.145)
    axc.set_xlabel('Local × biofilm pooled $R$')
    axc.text(0.035, 0.98,
             'Caries dentition: distance CV = 0.026\n'
             '(other biofilm cells 0.13–0.17) · pool weight\n'
             '60.8% (main) / 97.9% (main+ext) → leave-one-out',
             transform=axc.transAxes, fontsize=8.4, va='top', linespacing=1.45)
    axc.legend(handles=[Line2D([], [], color=GRAY, marker='o', lw=1.6,
                               label='Full pool'),
                        Line2D([], [], color=BLUE, marker='o', lw=1.6,
                               label='Without caries cohort')],
               frameon=False, fontsize=8.2, loc='lower left',
               borderaxespad=0.25)
    panel(axc, 'C', 'Caries weight sensitivity', dx=-0.30)
    tidy(axc)
    save(fig, 'Figure_2_joint_forest_moderation_caries', FIGOUT)


# ------------------------------------------------------------------- Figure 3
BC_COL, AI_COL = '#3D3D3D', OLIVE


def figure3(D):
    df = D['df']
    bc = df[df['metric'] == 'braycurtis'].set_index('id')
    ai = df[df['metric'] == 'aitchison'].set_index('id')
    both = bc.join(ai, suffixes=('_bc', '_ai'), how='inner')

    def _pool(metric, stratum, disease_class=None, habitat=None, disease=None,
              scope='main'):
        p = D['pools16']
        q = p[(p['metric'] == metric) & (p['stratum'] == stratum)
              & (p['scope'] == scope)]
        if disease_class is not None:
            q = q[q['disease_class'] == disease_class]
        if habitat is not None:
            q = q[q['habitat'] == habitat]
        if disease is not None:
            q = q[q['disease'] == disease]
        return q.iloc[0]

    fig = plt.figure(figsize=(PUB_W, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.30,
                          left=0.085, right=0.985, top=0.875, bottom=0.155)

    # Panel A: BC R vs Aitchison R quadrant scatter (27 cells)
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Rectangle((0.86, 1.0), 0.14, 0.50, facecolor='#F3F1EA',
                           edgecolor='none', zorder=0))
    for hab, col in HAB_COL.items():
        s = both[both['habitat_bc'] == hab]
        main = s['layer_bc'] == 'main'
        ax.scatter(s.loc[main, 'R_bc'], s.loc[main, 'R_ai'], s=34,
                   facecolor=col, edgecolor='white', linewidth=0.5, zorder=3,
                   label={'fluid': 'Fluid', 'tissue': 'Tissue',
                          'biofilm': 'Biofilm'}[hab])
        ax.scatter(s.loc[~main, 'R_bc'], s.loc[~main, 'R_ai'], s=30,
                   facecolor='white', edgecolor=col, linewidth=1.1, zorder=3)
    pb = both[(both['disease_bc'] == 'periodontitis')
              & (both['habitat_bc'] == 'biofilm')]
    ax.scatter(pb['R_bc'], pb['R_ai'], s=110, facecolor='none',
               edgecolor='black', linewidth=1.1, zorder=4)
    rp_bc = _pool('braycurtis', 'disease_x_habitat', habitat='biofilm',
                  disease='periodontitis')
    rp_ai = _pool('aitchison', 'disease_x_habitat', habitat='biofilm',
                  disease='periodontitis')
    ax.scatter([rp_bc['R_beta']], [rp_ai['R_beta']], marker='D', s=52,
               facecolor='black', edgecolor='white', linewidth=0.6, zorder=5)
    n_quad = int(((pb['R_bc'] < 1) & (pb['R_ai'] > 1)).sum())
    ax.axhline(1, color=GRAY, ls='--', lw=0.8, zorder=1)
    ax.axvline(1, color=GRAY, ls='--', lw=0.8, zorder=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.86, 1.28)
    ax.set_ylim(0.77, 1.50)
    ax.set_xticks([0.9, 1.0, 1.1, 1.25], ['0.9', '1.0', '1.1', '1.25'])
    ax.set_yticks([0.8, 1.0, 1.25, 1.5], ['0.8', '1.0', '1.25', '1.5'])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.text(0.864, 1.478, 'BC contracts,\nAitchison expands', fontsize=7.2,
            color=GRAY, va='top', ha='left', linespacing=1.45)
    ax.text(1.268, 0.786, 'both contract', fontsize=7.8, color=GRAY,
            va='bottom', ha='right')
    ax.set_xlabel('Bray–Curtis dispersion ratio $R$ (dominant community)')
    ax.set_ylabel('Aitchison dispersion ratio $R$\n(rare biosphere)')
    h1 = ax.legend(frameon=False, fontsize=8.2, loc='upper left',
                   bbox_to_anchor=(0.02, 0.85), borderaxespad=0.0,
                   handletextpad=0.25, title='Habitat', title_fontsize=8.4)
    ax.add_artist(h1)
    handles = [Line2D([], [], marker='o', mec=GRAY, mfc=GRAY, lw=0,
                      label='Main tier'),
               Line2D([], [], marker='o', mec=GRAY, mfc='white', lw=0,
                      label='Extension tier'),
               Line2D([], [], marker='o', mec='black', mfc='none', lw=0,
                      label=f'Perio biofilm (ring) + pool (diamond): '
                            f'{n_quad}/6 in quadrant')]
    fig.legend(handles=handles, frameon=False, fontsize=7.9,
               loc='lower center', bbox_to_anchor=(0.265, 0.008), ncol=3,
               columnspacing=0.9, handletextpad=0.25)
    panel(ax, 'A', 'Metric divergence across 27 cells', dx=-0.38)
    tidy(ax)

    # Panel B: BC vs Aitchison dumbbell, 5 strata + 5 diseases
    sub = gs[0, 1].subgridspec(1, 2, width_ratios=[1.02, 1.28], wspace=0.04)
    lab = fig.add_subplot(sub[0, 0])
    lab.axis('off')
    ax = fig.add_subplot(sub[0, 1])
    rows = []
    for dc, hab in STRAT_ORDER:
        rb = _pool('braycurtis', 'class_x_habitat', dc, hab)
        ra = _pool('aitchison', 'class_x_habitat', dc, hab)
        rows.append((f"{STRAT_NAME[(dc, hab)]} (K={int(rb['K_cells'])})",
                     rb, ra, False))
    for dis, hab, tag in [('periodontitis', 'biofilm',
                           'Periodontitis · biofilm'),
                          ('periodontitis', 'fluid', 'Periodontitis · fluid'),
                          ('OSCC', 'tissue', 'OSCC · tissue'),
                          ('OSCC', 'fluid', 'OSCC · fluid')]:
        rb = _pool('braycurtis', 'disease_x_habitat', habitat=hab, disease=dis)
        ra = _pool('aitchison', 'disease_x_habitat', habitat=hab, disease=dis)
        rows.append((f"{tag} (K={int(rb['K_cells'])})", rb, ra, True))
    cb = df[(df['id'] == 'Caries_dentition')]
    rb = cb[cb['metric'] == 'braycurtis'].iloc[0]
    ra = cb[cb['metric'] == 'aitchison'].iloc[0]
    rows.append(('Caries · dentition (K=1)',
                 dict(R_beta=rb['R'], R_wald_low=rb['low'],
                      R_wald_high=rb['high']),
                 dict(R_beta=ra['R'], R_wald_low=ra['low'],
                      R_wald_high=ra['high']), True))
    yy = np.arange(len(rows))[::-1]
    for yv, (rlab, rb, ra, it) in zip(yy, rows):
        lo = min(rb['R_beta'], ra['R_beta'])
        hi = max(rb['R_beta'], ra['R_beta'])
        ax.plot([lo, hi], [yv, yv], color='#C9C9C9', lw=1.0, zorder=1)
        for rr, col, mkr in [(rb, BC_COL, 'o'), (ra, AI_COL, 'D')]:
            ax.plot([rr['R_wald_low'], rr['R_wald_high']], [yv, yv],
                    color=col, lw=1.4, zorder=2)
            ax.plot(rr['R_beta'], yv, marker=mkr,
                    ms=5.0 if mkr == 'o' else 4.8, mec=col, mfc=col,
                    mew=0.8, zorder=3)
        lab.text(1.0, yv, rlab, va='center', ha='right', fontsize=8.4,
                 style='italic' if it else 'normal',
                 fontweight='semibold' if not it else 'normal')
    ax.axvline(1, color=GRAY, ls='--', lw=0.8, zorder=0)
    ax.set_xscale('log')
    ax.set_xlim(0.845, 1.32)
    ax.set_xticks([0.9, 1.0, 1.1, 1.2, 1.3], ['0.9', '1.0', '1.1', '1.2', '1.3'])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    for a in [lab, ax]:
        a.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xlabel('Pooled dispersion ratio $R$ (main tier, Wald 95% CI)')
    handles = [Line2D([], [], marker='o', color=BC_COL, lw=1.2,
                      label='Bray–Curtis'),
               Line2D([], [], marker='D', color=AI_COL, lw=1.2,
                      label='Aitchison (CLR)')]
    ax.legend(handles=handles, frameon=False, fontsize=8.4, loc='upper center',
              bbox_to_anchor=(0.5, -0.185), ncol=2, columnspacing=1.0,
              handletextpad=0.3)
    pos = lab.get_position()
    fig.text(pos.x0 + .005, pos.y1 + .020, 'B', fontsize=13, fontweight='bold')
    fig.text(pos.x0 + .036, pos.y1 + .021,
             'Pooled effects: strata and key diseases', fontsize=10.5,
             fontweight='semibold')
    tidy(ax)
    ax.spines['left'].set_visible(False)
    save(fig, 'Figure_3_metric_divergence', FIGOUT)


# ------------------------------------------------------------------- Figure 4
TEAL, PURPLE, DGRAY = '#2A9D8F', '#7B5EA7', '#8C8C8C'
ENG_COL = {'turnover': TEAL, 'selection': PURPLE, 'dominance': DGRAY}


def cell_frame(D):
    bc = D['cells'][D['cells']['metric'] == 'braycurtis'].copy()
    se = bc['SE'].to_numpy().copy()
    m16 = (bc['tech'] == '16S').to_numpy()
    se[m16] = ((np.log(bc.loc[m16, 'high']) - np.log(bc.loc[m16, 'low']))
               / (2 * 1.959964)).to_numpy()
    q = bc[['id', 'disease_class', 'habitat3', 'logR']].copy()
    q['SE'] = se
    m1 = pd.read_csv(DATA / 'M1_null_model_cells.csv')[['id', 'delta_SES_BC']]
    m2 = pd.read_csv(DATA / 'M2_baselga_cells.csv')
    m2 = m2[m2['incidence_rule'] == 'gt0'][['id', 'logR_pair_turn']]
    m3 = pd.read_csv(DATA / 'M3_dominance_cells.csv')
    m3 = m3[m3['metric'] == 'Top3_sum'][['id', 'hedges_g']]
    m3 = m3.rename(columns={'hedges_g': 'g_Top3_sum'})
    d = q.merge(m1, on='id').merge(m2, on='id').merge(m3, on='id')
    return d


def figure4(D):
    pools = D['mpools']
    s48 = D['s48']

    def pooled(metric, stratum):
        r = pools[(pools['metric'] == metric) & (pools['pool'] == 'joint')
                  & (pools['stratum'] == stratum)]
        return r.iloc[0]

    def s48v(block, scope=None, stat=None, engine=None):
        q = s48[s48['block'] == block]
        if scope is not None:
            q = q[q['scope'] == scope]
        if stat is not None:
            q = q[q['stat'] == stat]
        if engine is not None:
            q = q[q['engine'] == engine]
        return q['value'].iloc[0]

    fig = plt.figure(figsize=(PUB_W, 6.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0],
                          width_ratios=[1.12, 1.0], hspace=0.66, wspace=0.42,
                          left=0.115, right=0.985, top=0.90, bottom=0.10)

    # ---------------------------------------------------------- Panel a
    sub = gs[0, 0].subgridspec(2, 1, height_ratios=[1.12, 0.88], hspace=1.05)
    ax1 = fig.add_subplot(sub[0, 0])
    top = [('Top-3 share', 'g_Top3_sum'), ('Berger–Parker', 'g_BergerParker'),
           ('Observed S', 'g_Observed_S'), ('Shannon H', 'g_Shannon_H')]
    yy = np.arange(len(top))[::-1]
    for yv, (lab, met) in zip(yy, top):
        r = pooled(met, 'local x fluid')
        col = PURPLE if r['beta'] < 0 else TEAL
        ax1.barh(yv, r['beta'], height=0.62, color=col, alpha=0.92)
        if np.isfinite(r['hk_low']):
            ax1.plot([r['hk_low'], r['hk_high']], [yv, yv], color='#3A3A3A',
                     lw=1.0)
        side = r['beta'] + (0.022 if r['beta'] >= 0 else -0.022)
        ax1.text(side, yv, f"{r['beta']:+.2f}", va='center',
                 ha='left' if r['beta'] >= 0 else 'right', fontsize=8.2)
    ax1.axvline(0, color=GRAY, lw=0.8, ls='--')
    ax1.set_yticks(yy, [t[0] for t in top], fontsize=8.6)
    ax1.set_xlim(-0.62, 0.78)
    ax1.set_xlabel("Hedges' $g$ (case vs control)", fontsize=8.6)
    ax1.set_title('Dominance collapse · richness/diversity rise', fontsize=9.2,
                  loc='left', pad=3)
    tidy(ax1)

    ax2 = fig.add_subplot(sub[1, 0])
    bot = [('Nestedness (SIM-part)', 'logR_pair_nest'),
           ('Overall Sørensen', 'logR_pair_SOR'),
           ('Pure turnover', 'logR_pair_turn')]
    yy2 = np.arange(len(bot))[::-1]
    for yv, (lab, met) in zip(yy2, bot):
        r = pooled(met, 'local x fluid')
        col = {'logR_pair_turn': TEAL, 'logR_pair_nest': PURPLE,
               'logR_pair_SOR': DGRAY}[met]
        ax2.barh(yv, r['beta'], height=0.60, color=col, alpha=0.92)
        if np.isfinite(r['hk_low']):
            ax2.plot([r['hk_low'], r['hk_high']], [yv, yv], color='#3A3A3A',
                     lw=1.0)
        side = r['beta'] + (0.008 if r['beta'] >= 0 else -0.008)
        ax2.text(side, yv, f"{r['beta']:+.3f}", va='center',
                 ha='left' if r['beta'] >= 0 else 'right', fontsize=8.2)
    ax2.axvline(0, color=GRAY, lw=0.8, ls='--')
    ax2.set_yticks(yy2, [t[0] for t in bot], fontsize=8.6)
    ax2.set_xlim(-0.26, 0.26)
    ax2.set_xlabel('Pooled log $R_{pair}$ (Baselga partition)', fontsize=8.6)
    ax2.set_title('Turnover vs nestedness cancellation', fontsize=9.2,
                  loc='left', pad=3)
    tidy(ax2)
    pos = ax1.get_position()
    fig.text(pos.x0 - 0.062, pos.y1 + 0.028, 'a', fontsize=13,
             fontweight='bold')
    fig.text(pos.x0 - 0.030, pos.y1 + 0.030, 'Local × fluid disassembly',
             fontsize=10.5, fontweight='semibold')

    # ---------------------------------------------------------- Panel b
    axb = fig.add_subplot(gs[0, 1])
    d = cell_frame(D)
    local = (d['disease_class'] == 'local') & (d['habitat3'] != 'tissue')
    dl = d[local]
    axb.scatter(d.loc[~local, 'logR_pair_turn'], d.loc[~local, 'logR'], s=22,
                facecolor='#D9D9D9', edgecolor='#B9B9B9', linewidth=0.6,
                label='Other cells (n=12)', zorder=2)
    for hab, lab in [('fluid', 'Local fluid (n=14)'),
                     ('biofilm', 'Local biofilm (n=9)')]:
        q = dl[dl['habitat3'] == hab]
        axb.scatter(q['logR_pair_turn'], q['logR'], s=30,
                    facecolor=HAB_COL[hab], edgecolor='white', linewidth=0.5,
                    label=lab, zorder=3)
    xs = np.linspace(d['logR_pair_turn'].min() - 0.05,
                     d['logR_pair_turn'].max() + 0.05, 50)
    kl, bl = np.polyfit(dl['logR_pair_turn'], dl['logR'], 1)
    ka, ba = np.polyfit(d['logR_pair_turn'], d['logR'], 1)
    axb.plot(xs, kl * xs + bl, color='#3A3A3A', lw=1.6, zorder=4)
    axb.plot(xs, ka * xs + ba, color='#9A9A9A', lw=1.2, ls='--', zorder=4)
    r_l = s48v('PANEL_B', 'local_n23', 'pearson_r')
    p_l = s48v('PANEL_B', 'local_n23', 'P')
    r_a = s48v('PANEL_B', 'all_35', 'pearson_r')
    p_a = s48v('PANEL_B', 'all_35', 'P')
    axb.text(0.03, 0.97,
             f'local n=23: $r$={r_l:+.2f}, $R^2$={r_l**2*100:.1f}%\n'
             f'$P$={p_l:.1e} · all 35: $r$={r_a:+.2f}\n$P$={p_a:.1e}',
             transform=axb.transAxes, fontsize=8.0, va='top', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                       edgecolor='none', alpha=0.88), zorder=6)
    axb.axhline(0, color=LIGHT, lw=0.7, zorder=0)
    axb.axvline(0, color=LIGHT, lw=0.7, zorder=0)
    axb.set_xlabel('Pure turnover, log $R_{pair}$ (SIM)', fontsize=9)
    axb.set_ylabel('AKP dispersion, log $R$ (Bray–Curtis)', fontsize=9)
    axb.legend(frameon=True, fontsize=8.0, loc='lower right',
               handletextpad=0.25, borderaxespad=0.2, framealpha=0.88,
               edgecolor='none').set_zorder(6)
    panel(axb, 'b', 'Pure turnover tracks AKP dispersion', dx=-0.30)
    tidy(axb)

    # ---------------------------------------------------------- Panel c
    axc = fig.add_subplot(gs[1, 0])
    engines = [('Pure\nturnover', 'turnover'),
               ('Variable\nselection', 'selection'),
               ('Dominance\nrelease', 'dominance')]
    loc = [s48v('SHAPLEY', 'local_n23', engine=e) for e in
           ['turnover', 'variable_selection', 'dominance_release']]
    allv = [s48v('SHAPLEY', 'all_35', engine=e) for e in
            ['turnover', 'variable_selection', 'dominance_release']]
    x = np.arange(3)
    w = 0.37
    for xi, (v, (lab, key)) in enumerate(zip(loc, engines)):
        axc.bar(xi - w / 2, v, w, color=ENG_COL[key], label=None)
    for xi, (v, (lab, key)) in enumerate(zip(allv, engines)):
        axc.bar(xi + w / 2, v, w, color=ENG_COL[key], alpha=0.42, hatch='//',
                edgecolor='white', linewidth=0)
    for xi, v in zip(x - w / 2, loc):
        axc.text(xi, v + 1.6, f'{v:.1f}', ha='center', fontsize=8.2)
    for xi, v in zip(x + w / 2, allv):
        axc.text(xi, v + 1.6, f'{v:.1f}', ha='center', fontsize=8.2,
                 color='#5A5A5A')
    axc.set_xticks(x, [e[0] for e in engines], fontsize=8.8)
    axc.set_ylim(0, 88)
    axc.set_ylabel('Shapley share of $R^2$ (%)', fontsize=9)
    axc.set_xlabel('solid = local fluid+biofilm (n=23)  ·  hatched = all 35',
                   fontsize=8.2, color='#5A5A5A')
    posc = axc.get_position()
    fig.text(posc.x0 - 0.062, posc.y1 + 0.088, 'c', fontsize=13,
             fontweight='bold')
    fig.text(posc.x0 - 0.030, posc.y1 + 0.090, 'Shapley $R^2$ engine shares',
             fontsize=10.5, fontweight='semibold')
    cx = (posc.x0 + posc.x1) / 2 + 0.02
    fig.text(cx, posc.y1 + 0.052,
             'Two primary engines (turnover + variable selection)',
             fontsize=7.8, color='#5A5A5A', ha='center')
    fig.text(cx, posc.y1 + 0.020,
             'jointly mediate 75.0% of the local fluid–biofilm AKP gap',
             fontsize=7.8, color='#5A5A5A', ha='center')
    tidy(axc)

    # ---------------------------------------------------------- Panel d
    axd = fig.add_subplot(gs[1, 1])
    spec = [('Paired Bray–Curtis', 'Paired Bray-Curtis'),
            ('Variable selection (SES)', 'Variable selection (SES)'),
            ('Core-lock release (RC)', 'Core-lock release (RC stochastic)'),
            ('Richness (observed S)', 'Richness (observed S)'),
            ('Pure turnover', 'Pure turnover'),
            ('Dominance release (Top-3)', 'Dominance release (Top3)')]
    vals = [s48v('PANEL_D', 'joint', engine=e) for _, e in spec]
    labs = [s[0] for s in spec]
    order = np.argsort(vals)
    yy = np.arange(len(spec))
    for yv, i in zip(yy, order):
        axd.barh(yv, vals[i], height=0.62, color=HAB_COL['biofilm'], alpha=0.90)
        axd.text(vals[i] + 2.2, yv, f'{vals[i]:.1f}%', va='center',
                 fontsize=8.4)
    axd.set_yticks(yy, [labs[i] for i in order], fontsize=8.6)
    axd.axvline(100, color=GRAY, lw=0.8, ls='--')
    axd.set_xlim(0, 152)
    axd.set_xlabel('Resistance of local biofilm vs local fluid (%)', fontsize=9)
    panel(axd, 'd', 'Biofilm resistance by mechanism (dashed = 100%)',
          dx=-0.30)
    tidy(axd)

    save(fig, 'Figure_4_mechanism_synthesis', FIGOUT)


def main():
    apply_style()
    D = load_all()
    figure1(D)
    figure2(D)
    figure3(D)
    figure4(D)
    print('all four main figures saved to outputs/figures/')


if __name__ == '__main__':
    main()
