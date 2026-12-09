"""Shared figure style, habitat palette, and width-enforced vector export.

Publication rules: English labels only, A4 width <=180 mm, 300 DPI PDF+PNG,
no raster images inside the PDF. The rcParams below reproduce the exact style
used for the manuscript figures (serif text, stix mathtext, outward ticks,
spineless top/right). Tinos is used when installed; otherwise matplotlib
falls back to the listed serif fonts and the export still enforces the
180 mm width budget by shrinking the canvas.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SEED = 20261204  # project-wide frozen seed (documented; figures use no RNG)

STYLE = {
    'font.family': 'serif',
    'font.serif': ['Tinos', 'Liberation Serif', 'Nimbus Roman',
                   'DejaVu Serif', 'Times New Roman', 'serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.titlesize': 12, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'legend.frameon': False, 'figure.dpi': 100, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'lines.linewidth': 1.5, 'patch.linewidth': 0.5, 'axes.grid': False,
    'text.color': '#000000', 'axes.labelcolor': '#000000',
    'xtick.color': '#000000', 'ytick.color': '#000000',
}

# Project palette (colourblind-friendly); habitat colours are manuscript-final.
PALETTE = ['#0279EE', '#D4A04A', '#FD9BED', '#8A8378',
           '#FF9400', '#75A025', '#01498F', '#7F602C']
BLUE, ORANGE, OLIVE = PALETTE[0], PALETTE[4], PALETTE[5]
PINK = PALETTE[6]
GRAY, LIGHT = '#777777', '#E5E5E5'
HAB_COL = {'fluid': '#0072CE', 'tissue': '#C0428A', 'biofilm': '#ED8B00'}
HAB_NAME = {'fluid': 'Fluid (saliva/swab)', 'tissue': 'Tissue (biopsy)',
            'biofilm': 'Biofilm (plaque)'}
CLS_COL = {'local': ORANGE, 'systemic': BLUE}
TECH_M = {'16S': 'o', 'shotgun': 's'}
PUB_W = 174 / 25.4  # inches
STRAT_ORDER = [('local', 'fluid'), ('local', 'tissue'), ('local', 'biofilm'),
               ('systemic', 'fluid'), ('systemic', 'biofilm')]
STRAT_NAME = {('local', 'fluid'): 'Local × fluid',
              ('local', 'tissue'): 'Local × tissue',
              ('local', 'biofilm'): 'Local × biofilm',
              ('systemic', 'fluid'): 'Systemic × fluid',
              ('systemic', 'biofilm'): 'Systemic × biofilm'}

FIGS = []


def apply_style():
    mpl.rcParams.update(STYLE)


def panel(ax, letter, title, dx=-0.12):
    ax.set_title(title, loc='left', pad=12, fontweight='bold')
    ax.text(dx, 1.075, letter, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='bottom')


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3, pad=3)


def save(fig, name, outdir, pad=0.06):
    """Width-enforced vector export; PNG rendered from the final PDF at 300 DPI."""
    import fitz  # PyMuPDF

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for coll in ax.collections:
            coll.set_rasterized(False)
    expected_width = None
    for _ in range(10):
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        expected_width = (box.width + 2 * pad) * 25.4
        if expected_width <= 179.5:
            break
        fig.set_size_inches(fig.get_figwidth() * 178.5 / expected_width,
                            fig.get_figheight())
    if expected_width > 179.8:
        raise RuntimeError(f'{name}: tight export width {expected_width:.2f} mm >180')
    pdf = outdir / f'{name}.pdf'
    fig.savefig(pdf, bbox_inches='tight', pad_inches=pad, transparent=False,
                dpi=300)
    doc = fitz.open(pdf)
    if doc[0].rect.width / 72 * 25.4 > 180:
        rect = doc[0].rect
        factor = 179 / 25.4 * 72 / rect.width
        normalized = fitz.open()
        page = normalized.new_page(width=rect.width * factor,
                                   height=rect.height * factor)
        page.show_pdf_page(page.rect, doc, 0)
        temp = outdir / f'{name}_normalized.pdf'
        normalized.save(temp, garbage=4, deflate=True)
        normalized.close()
        doc.close()
        temp.replace(pdf)
        doc = fitz.open(pdf)
    doc[0].get_pixmap(dpi=300, alpha=False).save(str(outdir / f'{name}.png'))
    width = doc[0].rect.width / 72 * 25.4
    images = len(doc[0].get_images(full=True))
    assert width <= 180 and images == 0, (name, width, images)
    FIGS.append(dict(figure=name, width_mm=round(width, 1),
                     height_mm=round(doc[0].rect.height / 72 * 25.4, 1),
                     raster_images_in_pdf=images))
    doc.close()
    plt.close(fig)
    print(f'{name}: {width:.1f} mm, no raster, PDF+PNG saved')
