"""Draw Figures 2-5 and Supplementary Figures S1-S4 of the paper.

Every figure is drawn at the journal's full page width (190 mm) with
lettering of 8.5 pt or more, so that nothing has to be enlarged and no
lettering is smaller than about 6 pt when the page is reduced.
Data.  Every engine value drawn is read from a result file in results/dp/
(INPUTS lists the files of each figure); all engine arms there are run on
the evaluation persons (dp/engine_runner.py BASE_SEED), which are disjoint
from the cohorts the MOMDP was estimated from.  A figure whose input file
does not exist yet stops with an error naming the file; nothing falls back
to earlier numbers.  No engine number is typed in here: the model-free
learners of Figure 4A are simulated on the same evaluation persons
(dp/learner_comparison.py), and the learning curves of Figure 4B are read
from the result files of the learners' training runs (see figure_4).  Figure 5
draws the policy's recommendations on canonical observation paths, an
in-model quantity that does not depend on the engine's persons; its ages are
typed in.  Figure 1 is a schematic and is not drawn here.

Colours follow one rule in all figures (Figure 5 excepted, see there):
the adaptive MOMDP policy is blue, fixed and guideline comparators are
black or grey, and a further hue is used only where a figure has a second
or third family of policies.  The palettes were checked for separation
under normal and colour-deficient vision:
    blue, orange, aqua                 every pair, Figures 2, 3, S1
    blue, orange, red, purple          every pair, Figure 4
    orange, blue                       Figure 5

Run (from anywhere):
    python figures/make_figures.py [preview_dir] [figure ...]
    python figures/make_figures.py --only 3 S1 [--preview DIR]
The PDFs go to figures/output/.  With a
preview directory, a PNG of each figure is written there as well.  Figures
are named 2, 3, 4, 5, S1, S2, S3, S4; with no names, all are drawn.  A figure
that cannot be drawn (missing input) is reported and the others are still
drawn; the exit code is then 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / 'results' / 'dp'
OUT = HERE / 'output'
sys.path.insert(0, str(ROOT))

TAG, N_HEAD, N_GRID = 'c6b', 1_000_000, 200_000

WIDTH = 190 / 25.4          # inches; full page width of the journal
PT_MIN = 8.5                # smallest lettering in any figure
PT_LABEL = 9.0
PT_TITLE = 10.0

INK = '#191919'             # text
INK2 = '#555555'            # secondary text, reference lines
AXIS = '#8c8c8c'
GRID = '#e7e7e7'
GREY = '#6e6e6e'            # fixed and guideline comparators
GREY_BAR = '#8a8a8a'

BLUE = '#257de0'            # adaptive MOMDP policy
BLUE_LIGHT = '#84b9f3'
ORANGE = '#f47230'
AQUA = '#00b894'
RED = '#b3261e'
PURPLE = '#5b21b6'

DASH = (0, (4, 2))
DOT = (0, (1, 1.7))
DASHDOT = (0, (5, 1.6, 1, 1.6))

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': PT_MIN,
    'axes.titlesize': PT_TITLE,
    'axes.titleweight': 'bold',
    'axes.titlelocation': 'left',
    'axes.titlepad': 7,
    'axes.labelsize': PT_LABEL,
    'xtick.labelsize': PT_MIN,
    'ytick.labelsize': PT_MIN,
    'legend.fontsize': PT_MIN,
    'legend.title_fontsize': PT_MIN,
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.titlecolor': INK,
    'xtick.color': AXIS,
    'ytick.color': AXIS,
    'xtick.labelcolor': INK,
    'ytick.labelcolor': INK,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.5,
    'grid.linestyle': '-',
    'axes.axisbelow': True,
    'lines.linewidth': 1.5,
    'lines.solid_capstyle': 'round',
    'lines.solid_joinstyle': 'round',
    'legend.frameon': False,
    'legend.handlelength': 2.4,
    'legend.handletextpad': 0.6,
    'legend.labelspacing': 0.5,
    'legend.columnspacing': 1.8,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

PREVIEW: Path | None = None


class MissingInput(RuntimeError):
    """A result file a figure needs does not exist (yet), or lacks a block."""


# result files (in results/dp/) read by each figure
INPUTS = {
    '2': ['validation.json'],
    '3': [f'eval_headline_{TAG}_n{N_HEAD}.json', f'eval_surveillance_n{N_HEAD}.json',
          f'eval_surveillance_us_n{N_HEAD}.json', f'fixed_search_{TAG}.json'] +
         [f'eval_grid_{TAG}_{o}_n{N_GRID}.json' for o in ('death', 'inc', 'ly')],
    '4': ['learner_comparison.json', f'eval_headline_{TAG}_n{N_HEAD}.json'],
    '5': [],
    'S1': ['score_frontier.json', f'eval_riskscore_n{N_HEAD}.json', f'eval_scorefixed_0.60_n{N_HEAD}.json'],
    'S2': [f'eval_adherence_{TAG}_n{N_GRID}.json'],
    'S3': [f'eval_headline_{TAG}_n{N_HEAD}.json', f'eval_surveillance_n{N_HEAD}.json',
           f'eval_surveillance_us_n{N_HEAD}.json'],
    'S4': [f'eval_ablation_closed_loop_n{N_HEAD}.json'],
}


def load(name):
    path = RES / name
    if not path.exists():
        raise MissingInput(f'{path} does not exist yet; it is written by the re-evaluation on the '
                           f'evaluation persons (see README.md)')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def block(data, key, name, producer):
    """data[key], or a MissingInput naming the file and the script that writes the block."""
    if key not in data:
        raise MissingInput(f'{RES / name} has no {key!r} block (an older file?); rerun {producer}')
    return data[key]


def title(ax, letter, text):
    ax.set_title(f'{letter}   {text}')


def line_h(color, ls='-', lw=1.5, **kw):
    return Line2D([], [], color=color, ls=ls, lw=lw, **kw)


def mark_h(marker, color, ms, **kw):
    kw.setdefault('mec', 'white')
    kw.setdefault('mew', 0.6)
    return Line2D([], [], ls='none', marker=marker, color=color, ms=ms, **kw)


def legend_under(fig, ax, handles, labels, gap_pt=7.0, **kw):
    """A legend below an axes, starting at its left edge under the axis label.

    The offset is in points, so it does not move when the constrained layout
    shrinks the axes to make room for the legend.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = ax.get_tightbbox(renderer)
    drop_pt = (ax.bbox.y0 - tight.y0) * 72 / fig.dpi + gap_pt
    anchor = mtransforms.offset_copy(ax.transAxes, fig=fig, x=0, y=-drop_pt, units='points')
    leg = ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 0.0),
                    bbox_transform=anchor, borderaxespad=0, borderpad=0, alignment='left', **kw)
    if leg.get_title().get_text():
        leg.get_title().set_fontweight('bold')
    return leg


def check_layout(fig, name):
    """Lettering size, lettering outside the page and overlapping lettering."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    boxes, problems, sizes = [], [], []
    undrawn = set()                                    # labels of ticks outside the axis limits
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            pad = 1e-9 * max(abs(lo), abs(hi), 1.0)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - pad <= tick.get_loc() <= hi + pad:
                    undrawn.update((id(tick.label1), id(tick.label2)))
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in undrawn:
            continue
        bb = mtext.Text.get_window_extent(t, renderer)   # the text alone, without a leader line
        if bb.width <= 0 or bb.height <= 0:
            continue
        label = t.get_text().replace('\n', ' / ')
        sizes.append(t.get_fontsize())
        if t.get_fontsize() < PT_MIN - 1e-6:
            problems.append(f'small lettering {t.get_fontsize():.1f} pt: {label!r}')
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > width + 0.5 or bb.y1 > height + 0.5:
            problems.append(f'outside the page: {label!r}')
        boxes.append((label, bb))
    for i, (la, a) in enumerate(boxes):
        for lb, b in boxes[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 1.0 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1.0:
                problems.append(f'overlap: {la!r} and {lb!r}')
    # a single plotted point (comparator, headline marker) must lie inside its axes:
    # the data are read from files, so a point can move out of fixed axis limits
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        for line in ax.lines:
            if line.get_transform() != ax.transData or line.get_marker() in ('_', '|'):
                continue
            xs, ys = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
            if len(xs) == 1 and not (x0 <= xs[0] <= x1 and y0 <= ys[0] <= y1):
                problems.append(f'point outside its axes: ({xs[0]:.4g}, {ys[0]:.4g}) in '
                                f'{ax.get_title()[:30]!r}, limits x {x0:g}-{x1:g}, y {y0:g}-{y1:g}')
    w_mm, h_mm = (v * 25.4 for v in fig.get_size_inches())
    print(f'{name}: {w_mm:.0f} x {h_mm:.0f} mm, lettering {min(sizes):.1f}-{max(sizes):.1f} pt, '
          f'{len(problems)} layout problem(s)')
    for p in problems:
        print('   ', p.encode('ascii', 'replace').decode())
    return problems


def finish(fig, name):
    problems = check_layout(fig, name)
    OUT.mkdir(exist_ok=True)
    out = OUT / f'{name}.pdf'
    fig.savefig(out)                    # no tight bounding box: the page is 190 mm wide
    if PREVIEW is not None:
        fig.savefig(PREVIEW / f'{name}.png', dpi=200)
    plt.close(fig)
    return problems


# --------------------------------------------------------------------------
# Figure 2: model versus engine decision-time prevalence
# --------------------------------------------------------------------------
def figure_2():
    # Both panels, engine and model curves, from the 'figure2' block that
    # dp/validate.py writes: engine = quarterly-recorded evaluation-person arms
    # (none_qr, q10y_qr), model = MOMDP cohort propagation.
    f2 = block(load('validation.json'), 'figure2', 'validation.json',
               'python -m dp.validate --kernels results/dp/kernels_c6b.npz --runs-none none_qr '
               '--runs-q10y q10y_qr --runs-q5y q5y_qr')
    ages = np.asarray(f2['ages'])
    assert list(ages) == list(range(40, 100)), 'figure2 block: ages 40-99 expected'
    states = (
        ('early_adenoma', 'Early adenoma', 'stages 1–4', BLUE, 62),
        ('advanced_adenoma', 'Advanced adenoma', 'stages 5–6', ORANGE, 66),
        ('undetected_crc', 'Undetected CRC', 'stages I–IV', AQUA, 76),
    )
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.75), sharey=True, layout='constrained')
    panels = (
        (axes[0], 'A', ('q10y', 1), '10-yearly screening (50/60/70), men'),
        (axes[1], 'B', ('none', 1), 'No screening, men'),
    )
    for ax, letter, (arm, sex), text in panels:
        panel = block(f2, letter, 'validation.json', 'dp.validate (quarterly arms none_qr / q10y_qr)')
        assert (panel['arm'], panel['sex']) == (arm, sex), f'figure2 panel {letter}: {panel["arm"]}, sex {panel["sex"]}'
        for key, name, _, col, x_lab in states:
            y_engine = np.asarray(panel['engine'][key], float)
            y_model = np.asarray(panel['model'][key], float)
            assert len(y_engine) == len(ages) and len(y_model) == len(ages)
            ax.plot(ages, y_engine, '-', lw=2.4, color=col, zorder=3)
            ax.plot(ages, y_model, ls=(0, (3, 2)), lw=1.0, color=INK, zorder=4)
            if letter == 'B':                       # name each curve once, under it
                span = (ages >= x_lab - 10) & (ages <= x_lab + 10)
                ax.text(x_lab, 0.80 * y_engine[span].min(), name, ha='center', va='top',
                        fontsize=PT_MIN, color=INK, zorder=5)
        ax.set_yscale('log')
        ax.set_xlim(39, 100)
        lo = min(min(np.asarray(panel[s][k], float)[np.asarray(panel[s][k], float) > 0].min()
                     for k, *_ in states) for s in ('engine', 'model') for panel in (f2['A'], f2['B']))
        hi = max(max(max(panel[s][k]) for k, *_ in states) for s in ('engine', 'model')
                 for panel in (f2['A'], f2['B']))
        ax.set_ylim(min(0.004, lo / 1.3), max(40, hi * 1.3))   # 0.004-40 unless a curve leaves it
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{val:g}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('Age (years)')
        title(ax, letter, text)
    axes[0].set_ylabel('Prevalence (% of age-40 cohort\nat decision epoch)')

    s1, s2, s3 = (line_h(s[3], lw=2.4) for s in states)  # colours
    engine_h = line_h(GREY, lw=2.4)
    model_h = line_h(INK, ls=(0, (3, 2)), lw=1.0)
    names = [f'{s[1]} ({s[2]})' for s in states]
    # column-major order: first row the three states, second row the two sources
    fig.legend([s1, engine_h, s2, model_h, s3],
               [names[0], 'Solid, coloured: CMOST engine', names[1],
                'Dashed, black: MOMDP model', names[2]],
               loc='outside lower center', ncol=3)
    return finish(fig, 'Figure_2_model_validation')


# --------------------------------------------------------------------------
# Figure 3: efficiency frontiers in the engine
# --------------------------------------------------------------------------
def figure_3():
    from dp.fixed_search import frontier

    head = load(f'eval_headline_{TAG}_n{N_HEAD}.json')
    surv = load(f'eval_surveillance_n{N_HEAD}.json')['aggregate']
    us = load(f'eval_surveillance_us_n{N_HEAD}.json')['aggregate']
    fixed = load(f'fixed_search_{TAG}.json')

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 6.15), layout='constrained')
    measures = ((axes[0], 'crc_death_per_100k', 'crc_death_se'),
                (axes[1], 'incidence_per_100k', 'incidence_se'))

    def both(r, **kw):
        kw.setdefault('elinewidth', 0.9)
        for ax, y, se in measures:
            ax.errorbar([r['colos_per_person']], [r[y]], yerr=[r[se]], **kw)

    # adaptive policy families on the lambda grid (n = 200,000 per arm)
    families = (('death', BLUE, 'Mortality objective'),
                ('inc', ORANGE, 'Incidence objective'),
                ('ly', AQUA, 'Life-year objective'))
    for obj, col, _ in families:
        grid = load(f'eval_grid_{TAG}_{obj}_n{N_GRID}.json')
        pts = sorted((r['colos_per_person'], r['crc_death_per_100k'], r['incidence_per_100k'],
                      r.get('crc_death_se', 0), r.get('incidence_se', 0))
                     for k, r in grid.items() if k.startswith(f'{TAG}_{obj}_lam'))
        x = [p[0] for p in pts]
        for ax, iy, ie in ((axes[0], 1, 3), (axes[1], 2, 4)):
            ax.errorbar(x, [p[iy] for p in pts], yerr=[p[ie] for p in pts], fmt='o-', ms=3.8,
                        lw=1.5, color=col, mec='white', mew=0.5, elinewidth=0.9, zorder=3)

    # in-model best fixed schedules (all volumes)
    for ax, key in ((axes[0], 'death'), (axes[1], 'inc')):
        fr = frontier(fixed['rows'], key)
        ax.plot([r['colos'] for r in fr], [r[key] * 1e5 for r in fr], ls=DOT, lw=1.3,
                color=GREY, zorder=2)

    # fixed and guideline comparators (n = 1,000,000)
    comparators = (
        (head['q10y'], 'Fixed 10-yearly (50/60/70)', dict(fmt='s', ms=5.6, color=INK, mec='white', mew=0.6)),
        (head['q5y'], 'Fixed 5-yearly (50–75)', dict(fmt='D', ms=5.2, color=INK, mec='white', mew=0.6)),
        (head['bestfixed_q10y_54_64_74'], 'Best fixed schedule (in-model search,\nengine-verified)',
         dict(fmt='^', ms=6.6, color=GREY, mec='white', mew=0.6)),
        (head['bestfixed_q5y_48_54_60_66_72_78'], None, dict(fmt='^', ms=6.6, color=GREY, mec='white', mew=0.6)),
        (surv['q10y_surv'], '10-yearly + CMOST surveillance (50–70, rolling)',
         dict(fmt='P', ms=6.8, color=INK, mec='white', mew=0.5)),
        (surv['q5y_surv'], '5-yearly + CMOST surveillance (50–75, rolling)',
         dict(fmt='X', ms=6.8, color=INK, mec='white', mew=0.5)),
        (us['us_q10y'], 'Current US screening only: 10-yearly\n(45–75, rolling)',
         dict(fmt='v', ms=6.2, color=INK, mfc='white', mec=INK, mew=1.1)),
        (us['us_q10y_surv'], 'Current US programme: 10-yearly (45–75)\n+ USMSTF-2020 surveillance',
         dict(fmt='h', ms=6.8, color=INK, mfc='white', mec=INK, mew=1.1)),
    )
    comp_handles, comp_labels = [], []
    for r, lab, style in comparators:
        both(r, zorder=6, **style)
        if lab:
            proxy = dict(style)
            comp_handles.append(Line2D([], [], ls='none', marker=proxy.pop('fmt'), **proxy))
            comp_labels.append(lab)
    comp_handles.append(line_h(GREY, ls=DOT, lw=1.3))
    comp_labels.append('Best fixed schedules, in-model (all volumes)')

    # adaptive policies evaluated on 1,000,000 persons
    star = dict(fmt='*', ms=11.5, zorder=8)
    filled = dict(color=BLUE, mec=INK, mew=0.6, ecolor=INK)
    hollow = dict(color=BLUE, mfc='white', mec=BLUE, mew=1.2, ecolor=BLUE)
    for k in ('dp_death_lam0.001561_q10y', 'dp_death_lam0.00069_q5y'):
        both(head[k], **star, **filled)
    matched = [surv['dp_death_lam0.001189_surv'], us['dp_death_lam0.00107_us'], us['dp_death_lam0.00101_us']]
    for r in matched:
        both(r, **star, **hollow)
    vol = sorted(r['colos_per_person'] for r in matched)

    none = head['none']
    for ax, letter, text, ylab, ylim, y0 in (
        (axes[0], 'A', 'Mortality efficiency frontier', 'CRC deaths per 100,000', (590, 1060),
         none['crc_death_per_100k']),
        (axes[1], 'B', 'Incidence efficiency frontier', 'CRC diagnoses per 100,000', (1850, 2750),
         none['incidence_per_100k']),
    ):
        ax.set_xlim(1.5, 6.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel('Colonoscopies per person (ages 40–80)')
        ax.set_ylabel(ylab)
        title(ax, letter, text)
        ax.text(0.985, 0.975, f'No screening (off scale): {y0:,.0f}', transform=ax.transAxes,
                ha='right', va='top', color=INK2)

    n_grid, n_head = f'{N_GRID:,}', f'{N_HEAD:,}'
    adaptive_handles = [Line2D([], [], color=col, lw=1.5, marker='o', ms=3.8, mec='white', mew=0.5)
                        for _, col, _ in families]
    adaptive_labels = [f'{lab}, λ grid (n = {n_grid} per arm)' for _, _, lab in families]
    adaptive_handles += [
        Line2D([], [], ls='none', marker='*', ms=11.5, color=BLUE, mec=INK, mew=0.6),
        Line2D([], [], ls='none', marker='*', ms=11.5, color=BLUE, mfc='white', mec=BLUE, mew=1.2),
    ]
    adaptive_labels += [
        f'Headline policies (n = {n_head})',
        f"At the surveillance programme's volume ({vol[0]:.2f})\nand bracketing the US programme's volume\n"
        f'({vol[1]:.2f}, {vol[2]:.2f}); n = {n_head}',
    ]
    legend_under(fig, axes[0], adaptive_handles, adaptive_labels, title='Adaptive MOMDP policies')
    legend_under(fig, axes[1], comp_handles, comp_labels,
                 title='Fixed, guideline and programme comparators')
    return finish(fig, 'Figure_3_efficiency_frontier')


# --------------------------------------------------------------------------
# Figure 4: model-based planning versus model-free learning
# --------------------------------------------------------------------------
# Model-free learners (Table 4, Figure 4).
#   Panel A: every learner policy simulated on the evaluation persons of the
#   MOMDP arms (dp/learner_comparison.py --run; learner_comparison.json
#   'policies', replicate 0), so learner and MOMDP points are the same persons.
#   Panel B: the learning curves recorded while the deaths-only learners were
#   trained (cmost_rl/results/first_reported/*learning_curves.json): engine CRC
#   deaths of the greedy policy after each 200,000-life batch, on 100,000
#   persons of the learners' in-training evaluation seeds (20260914 + 1000 i,
#   chunks of 25,000), which are neither training nor evaluation persons.
LEARNER_CURVES = ROOT / 'cmost_rl' / 'results' / 'first_reported'
CURVE_FILES = {'tabular': ('e1b_learning_curves.json', 'aiim_e1b_lam{lam:g}_deaths'),
               'neural': ('e1c_neural_learning_curves.json', 'aiim_e1c_nfq_lam{lam:g}_deaths')}
# the three exploration prices of panel B, in the order the learners ran them
LEARNING_LAMS = (0.001189, 0.001561, 0.00205)
LEARNER_GROUPS = {'fq_orig': ('Fitted-Q', 'deaths + 0.415 dx'),
                  'pi_orig': ('Paired-rollout policy iteration', 'deaths + 0.415 dx'),
                  'fq_death': ('Fitted-Q', 'deaths only'), 'nfq_death': ('Neural fitted-Q', 'deaths only')}


def learner_points():
    """{group: [(lambda, colonoscopies per person, CRC deaths per 100,000), ...] in order of volume}
    for the Table 4 policies on the evaluation persons."""
    lc = load('learner_comparison.json')
    producer = 'python -m dp.learner_comparison --run, then --analyse'
    rows = block(lc, 'policies', 'learner_comparison.json', producer)
    if lc.get('policies_not_run'):
        raise MissingInput(f"{RES / 'learner_comparison.json'}: learner policies not yet run on the evaluation "
                           f"persons {lc['policies_not_run']}; {producer}")
    if not block(lc, 'population_check', 'learner_comparison.json', producer)['population_identical']:
        raise MissingInput(f"{RES / 'learner_comparison.json'}: the learners' engine did not reproduce the "
                           f'evaluation persons (population_check)')
    if lc.get('persons') != N_HEAD or any(r['n'] != N_HEAD for r in rows):
        raise MissingInput(f"{RES / 'learner_comparison.json'}: learner policies are not on all {N_HEAD:,} "
                           f'evaluation persons; {producer}')
    out = {}
    for g, (method, objective) in LEARNER_GROUPS.items():
        out[g] = sorted(((r['lam'], r['colos'], r['deaths']) for r in rows
                         if r['replicate'] == 0 and (r['method'], r['objective']) == (method, objective)),
                        key=lambda r: r[1])
    assert [len(out[g]) for g in ('fq_orig', 'pi_orig', 'fq_death', 'nfq_death')] == [5, 1, 3, 3], out
    return out


def learning_curve(kind):
    """[(lives consumed in millions, CRC deaths per 100,000, SE), ...]: 21 points, 7 per exploration price."""
    name, key = CURVE_FILES[kind]
    path = LEARNER_CURVES / name
    if not path.exists():
        raise MissingInput(f'{path} does not exist (learning curves of the learners\' training runs)')
    with open(path, encoding='utf-8') as f:
        curves = json.load(f)['curves']
    pts = [(h['pool_persons'] / 1e6, h['crc_death_per_100k'], h['crc_death_se'])
           for lam in LEARNING_LAMS for h in curves[key.format(lam=lam)]]
    assert len(pts) == 21 and all(abs(p[0] - 0.2 * (i + 1)) < 1e-9 for i, p in enumerate(pts)), pts
    return pts


HEADLINE_LAM = 0.001561
FIXED_4 = ('q10y', 'bestfixed_q10y_54_64_74', 'q5y', 'bestfixed_q5y_48_54_60_66_72_78')


def momdp_frontier():
    """MOMDP arms on the evaluation persons, (lambda, colonoscopies, deaths) in order of volume."""
    lc = load('learner_comparison.json')
    fr = block(lc, 'frontier', 'learner_comparison.json', 'python -m dp.learner_comparison --analyse')
    if lc.get('missing_frontier_arms'):
        raise MissingInput(f"{RES / 'learner_comparison.json'}: frontier arms not yet run on the evaluation "
                           f"persons {lc['missing_frontier_arms']}; run them, then dp.learner_comparison --analyse")
    return sorted(((r['lam'], r['colos'], r['deaths']) for r in fr), key=lambda r: r[1])


def frontier_mortality_at(volume, frontier):
    """MOMDP frontier mortality at a colonoscopy volume: linear interpolation in
    volume between the two frontier arms adjacent in volume (Figure 4B)."""
    xs, ys = [r[1] for r in frontier], [r[2] for r in frontier]
    if not xs[0] <= volume <= xs[-1]:
        raise ValueError(f'volume {volume} outside the MOMDP frontier ({xs[0]:.3f}-{xs[-1]:.3f})')
    return float(np.interp(volume, xs, ys))


def figure_4():
    head = load(f'eval_headline_{TAG}_n{N_HEAD}.json')
    frontier = momdp_frontier()
    by_lam = {r[0]: r for r in frontier}
    # the headline arm of the frontier is the arm of eval_headline (same tag, same persons)
    hl = head['dp_death_lam0.001561_q10y']
    assert abs(by_lam[HEADLINE_LAM][1] - hl['colos_per_person']) < 1e-6 and \
        abs(by_lam[HEADLINE_LAM][2] - hl['crc_death_per_100k']) < 1e-6, \
        'learner_comparison.json frontier and eval_headline disagree on the headline arm (stale file?)'

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.0), layout='constrained')

    # Panel A: MOMDP arms, fixed schedules and learner policies, all on the evaluation persons
    ax = axes[0]
    momdp = [(r[1], r[2]) for r in frontier]
    learners = learner_points()
    fq_orig, pi_orig, fq_death, nfq_death = ([(c, d) for _, c, d in learners[g]]
                                             for g in ('fq_orig', 'pi_orig', 'fq_death', 'nfq_death'))

    def xy(pts):
        return [p[0] for p in pts], [p[1] for p in pts]

    ring = dict(mec='white', mew=0.6)
    s_momdp = dict(color=BLUE, ls='-', lw=1.8, marker='o', ms=5.0, **ring)
    s_fq = dict(color=ORANGE, ls=DASH, lw=1.4, marker='^', ms=6.0, **ring)
    s_pi = dict(color=ORANGE, ls='none', marker='D', ms=5.6, mec=INK, mew=0.7)
    s_fqd = dict(color=RED, ls=DOT, lw=1.6, marker='v', ms=6.0, **ring)
    s_nfq = dict(color=PURPLE, ls=DASHDOT, lw=1.4, marker='P', ms=6.6, **ring)
    s_fixed = dict(color=GREY, ls='none', marker='s', ms=5.4, **ring)
    ax.plot(*xy(momdp), zorder=6, **s_momdp)
    ax.plot(*xy(fq_orig), zorder=4, **s_fq)
    ax.plot(*xy(fq_death), zorder=5, **s_fqd)
    ax.plot(*xy(nfq_death), zorder=5, **s_nfq)
    ax.plot(*xy(pi_orig), zorder=7, **s_pi)

    # fixed schedules, each named next to its point: (x, y, name, offset in points, ha, va)
    # The two upper points sit among the learners' lines, so their names stand
    # in the free corner above and are joined to the points by thin leaders.
    leader = dict(arrowstyle='-', color=AXIS, lw=0.6, shrinkA=2, shrinkB=4)
    fixed_style = (
        ('10-yearly', dict(xytext=(3.02, 1088), arrowprops=leader)),
        ('best fixed 54/64/74',
         dict(xytext=(2.56, 1178), arrowprops=dict(leader, connectionstyle='angle,angleA=0,angleB=90,rad=0'))),
        ('5-yearly', dict(textcoords='offset points', xytext=(7, 0))),
        ('best fixed\n48–78', dict(textcoords='offset points', xytext=(7, 0))),
    )
    for key, (name, where) in zip(FIXED_4, fixed_style):
        fx, fy = head[key]['colos_per_person'], head[key]['crc_death_per_100k']
        ax.plot([fx], [fy], zorder=4, **s_fixed)
        ax.annotate(name, (fx, fy), ha='left', va='center', **where)
    # 1.2-5.9 by 640-1200 unless a MOMDP arm or a learner policy lies outside
    lines = momdp + fq_orig + pi_orig + fq_death + nfq_death
    ax.set_xlim(min(1.2, min(p[0] for p in lines) - 0.15), max(5.9, max(p[0] for p in lines) + 0.15))
    ax.set_ylim(min(640, min(p[1] for p in lines) - 15), max(1200, max(p[1] for p in lines) + 15))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel('Colonoscopies per person (ages 40–80)')
    ax.set_ylabel('CRC deaths per 100,000')
    title(ax, 'A', f'Engine, {N_HEAD:,} persons per arm')

    # Panel B: learning curves of the deaths-only learners (in-training evaluations, see learning_curve)
    axb = axes[1]
    tabular, neural = learning_curve('tabular'), learning_curve('neural')
    s_tab = dict(color=RED, ls='-', lw=1.5, marker='o', ms=4.4, **ring)
    s_neu = dict(color=PURPLE, ls=DASH, lw=1.4, marker='s', ms=4.2, **ring)
    for seg in (slice(0, 7), slice(7, 14), slice(14, 21)):
        for data, style, z in ((neural, s_neu, 3), (tabular, s_tab, 4)):
            st = dict(style)
            axb.errorbar([p[0] for p in data[seg]], [p[1] for p in data[seg]],
                         yerr=[p[2] for p in data[seg]], color=st.pop('color'), ls=st.pop('ls'),
                         elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=z, **st)
    for xv in (1.5, 2.9):
        axb.axvline(xv, color=AXIS, lw=0.6, zorder=1)
    spans = ((0.0, 1.5), (1.5, 2.9), (2.9, 4.4))
    for (x0, x1), lam in zip(spans, LEARNING_LAMS):
        axb.text((x0 + x1) / 2, 1262, f'λ = {lam:g}', ha='center', va='top', color=INK2)
    # MOMDP frontier mortality at each tabular learner's final colonoscopy volume
    # (linear interpolation in volume on the frontier of panel A)
    final_volume = {lam: c for lam, c, _ in learners['fq_death']}
    for (x0, x1), lam in zip(spans, LEARNING_LAMS):
        yref = frontier_mortality_at(final_volume[lam], frontier)
        axb.plot([x0, x1], [yref, yref], ls=DASH, color=BLUE, lw=1.6, zorder=2)
    head_colos, head_deaths = by_lam[HEADLINE_LAM][1], by_lam[HEADLINE_LAM][2]
    axb.axhline(head_deaths, color=GREY, ls=DOT, lw=1.3, zorder=2)
    axb.set_xlim(0.0, 4.4)
    axb.set_ylim(680, 1275)
    axb.set_xlabel('Simulated lives consumed across\nthe 3-λ schedule (millions)')
    axb.set_ylabel('CRC deaths per 100,000\n(n = 100,000 per point)')
    title(axb, 'B', 'Learning curve (deaths-only objective)')

    legend_under(fig, ax, [
        Line2D([], [], **s_momdp), Line2D([], [], **s_fq), Line2D([], [], **s_pi),
        Line2D([], [], **s_fqd), Line2D([], [], **s_nfq), Line2D([], [], **s_fixed),
    ], [
        'MOMDP (proposed)',
        'Tabular fitted-Q, original objective\n(deaths + 0.415 × diagnoses)',
        'Paired-rollout policy iteration, original objective',
        'Tabular fitted-Q, deaths only (4.2 M lives)',
        'Neural fitted-Q, deaths only (4.2 M lives)',
        'Fixed schedules',
    ])
    legend_under(fig, axb, [
        Line2D([], [], **s_tab), Line2D([], [], **s_neu),
        line_h(BLUE, ls=DASH, lw=1.6), line_h(GREY, ls=DOT, lw=1.3),
    ], [
        'Tabular fitted-Q (±1 SE)',
        'Neural fitted-Q (±1 SE)',
        'MOMDP at the tabular learner’s final volume\n(4.0 M lives)',
        f'MOMDP headline, λ = {HEADLINE_LAM:g}\n({head_colos:.2f} colonoscopies)',
    ])
    return finish(fig, 'Figure_4_method_comparison')


# --------------------------------------------------------------------------
# Figure 5: structure of the adaptive policy
# --------------------------------------------------------------------------
def figure_5():
    # Recommended colonoscopy ages of the headline (latent-risk) and observed-
    # class policies along canonical observation paths: read off the policy
    # (in-model), not engine output, so independent of the engine's persons.
    data = {
        1: [
            ('All findings normal', [49, 69, 78], False),
            ('1–2 adenomas at 1st, then normal', [49, 58, 67, 75], False),
            ('≥3 adenomas at 1st, then normal', [49, 50, 57, 64, 75], False),
            ('Advanced adenoma at 1st, then normal', [49, 52, 64, 75], False),
            ('1–2 adenomas twice, then normal', [49, 58, 67, 75], False),
            ('Advanced adenoma twice, then normal', [49, 52, 53, 61, 67, 75], False),
            ('Risk class 0 known (all normal)', [], True),
            ('Risk class 1 known (all normal)', [57, 67, 76], True),
            ('Risk class 2 known (all normal)', [41, 56, 66, 75, 80], True),
            ('Risk class 3 known (all normal)', [40, 48, 57, 67, 71, 79, 80], True),
            ('Risk class 4 known (all normal)', [40, 46, 53, 59, 61, 64, 75, 79], True),
            ('Risk class 5 known (all normal)', [40, 44, 52, 57, 64, 67, 71, 73, 77, 79, 80], True),
        ],
        2: [
            ('All findings normal', [58, 73], False),
            ('1–2 adenomas at 1st, then normal', [58, 63, 73, 80], False),
            ('≥3 adenomas at 1st, then normal', [58, 59, 63, 69, 74, 79], False),
            ('Advanced adenoma at 1st, then normal', [58, 63, 73, 80], False),
            ('1–2 adenomas twice, then normal', [58, 63, 69, 76, 80], False),
            ('Advanced adenoma twice, then normal', [58, 63, 67, 71, 76, 80], False),
            ('Risk class 0 known (all normal)', [], True),
            ('Risk class 1 known (all normal)', [58, 73, 80], True),
            ('Risk class 2 known (all normal)', [43, 58, 67, 73, 79], True),
            ('Risk class 3 known (all normal)', [41, 50, 59, 60, 71, 74, 79], True),
            ('Risk class 4 known (all normal)', [40, 45, 53, 59, 64, 69, 73, 78, 80], True),
            ('Risk class 5 known (all normal)', [40, 45, 49, 54, 60, 63, 67, 72, 76, 79], True),
        ],
    }
    # Same colours as in the other figures, and named in the caption of
    # Figure 5: blue, latent risk (headline policy); orange, risk class known
    # (observed-class policy).
    latent, known = BLUE, ORANGE
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.5), sharey=True, layout='constrained')
    for ax, sex, letter, text in ((axes[0], 1, 'A', 'Men (λ = 0.001561)'),
                                  (axes[1], 2, 'B', 'Women (λ = 0.001561)')):
        rows = data[sex]
        for i, (_, ages, is_known) in enumerate(rows):
            col = known if is_known else latent
            if ages:
                ax.plot(ages, [i] * len(ages), 'o-', lw=1.5, ms=5.4, color=col, mec='white',
                        mew=0.6, zorder=3)
            else:
                ax.plot([40, 80], [i, i], ls=DASH, lw=1.0, color=col, zorder=2)
                ax.text(60.0, i, 'No screening at this λ', color=INK2, style='italic',
                        ha='center', va='center', zorder=4,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none'))
        ax.axhline(5.5, color=AXIS, lw=0.6, zorder=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_xlim(38.5, 81.5)
        ax.set_ylim(len(rows) - 0.4, -0.6)          # first row at the top
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.set_xlabel('Age at recommended colonoscopy (years)')
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
        title(ax, letter, text)
    fig.legend(
        [Line2D([], [], color=latent, lw=1.5, marker='o', ms=5.4, mec='white', mew=0.6),
         Line2D([], [], color=known, lw=1.5, marker='o', ms=5.4, mec='white', mew=0.6)],
        ['Latent risk class (headline policy, canonical observation paths)',
         'Known risk class at baseline (observed-class policy, all normal findings)'],
        loc='outside lower center', ncol=1)
    return finish(fig, 'Figure_5_policy_structure')


# --------------------------------------------------------------------------
# Figure S1: value of a baseline risk score
# --------------------------------------------------------------------------
def figure_s1():
    from dp.riskscore import control_auc

    fr = load('score_frontier.json')
    ev = load(f'eval_riskscore_n{N_HEAD}.json')
    sfx = load(f'eval_scorefixed_0.60_n{N_HEAD}.json')
    score = AQUA                                   # adaptive policy with a baseline score

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.6), layout='constrained')
    ax = axes[0]
    lv = fr['levels']
    order = [k for k in ('uninformative', '0.55', '0.60', '0.65', '0.70', 'ceiling') if k in lv]
    x = [control_auc(lv[k]['auc']) if k == 'uninformative' else lv[k]['auc'] for k in order]
    y = [lv[k]['death_at_target'] * 1e5 for k in order]
    ok = [lv[k]['in_range'] for k in order]
    s_score = dict(color=score, ls='-', lw=1.8, marker='o', ms=5.4, mec='white', mew=0.6)
    ax.plot([a for a, o in zip(x, ok) if o], [b for b, o in zip(y, ok) if o], zorder=4, **s_score)
    # the two named points at the left sit on the reference line: names below, with leaders
    leader = dict(arrowstyle='-', color=AXIS, lw=0.6, shrinkA=2, shrinkB=4)
    named = {'uninformative': ('0.51 (Control)', (0, -34), 'left', 'top', leader),
             '0.55': ('0.55 (FH-like)', (-18, -52), 'left', 'top', leader),
             'ceiling': ('Ceiling (0.75)', (-8, 0), 'right', 'center', None)}
    for a_, b_, k, o in zip(x, y, order, ok):
        if o and k in named:
            txt, off, ha, va, arrow = named[k]
            ax.annotate(txt, (a_, b_), textcoords='offset points', xytext=off, ha=ha, va=va,
                        arrowprops=arrow)
    base = lv['uninformative']['death_at_target'] * 1e5
    ax.axhline(base, color=INK2, ls=DASH, lw=1.0, zorder=2)
    ax.text(0.762, base + 3, 'No baseline score (latent risk only)', color=INK2, ha='right',
            va='bottom')
    for a_, lab in ((0.60, 'CRC PRS (0.60)'), (0.65, 'PRS + lifestyle (0.65)')):
        ax.plot([a_, a_], [705, base], color=INK2, ls=DASH, lw=1.0, zorder=2,
                gid='reference')                   # up to the horizontal reference line
        ax.text(a_ - 0.004, 712, lab, rotation=90, color=INK2, va='bottom', ha='right')
    ax.set_ylim(705, 915)
    ax.set_xlim(0.495, 0.765)
    ax.set_xlabel('Baseline score discrimination\n(AUC for lifetime CRC, within sex)')
    ax.set_ylabel('CRC deaths per 100,000')
    title(ax, 'A', 'In-model value of score at matched volume')

    # Panel B: CMOST engine evaluation
    axb = axes[1]
    arms = ev['arms']
    s_fixed = dict(color=INK, marker='s', ms=6.0, mec='white', mew=0.6)
    s_noscore = dict(color=BLUE, marker='o', ms=6.8, mec='white', mew=0.6)
    s_known = dict(color=ORANGE, marker='*', ms=11.5, mec=INK, mew=0.6)
    s_strat = dict(color=GREY, marker='D', ms=5.8, mec='white', mew=0.6)

    def point(r, style, z=5):
        st = dict(style)
        axb.errorbar([r['colos_per_person']], [r['crc_death_per_100k']], yerr=[r['crc_death_se']],
                     color=st.pop('color'), ls='none', elinewidth=0.9, ecolor=INK, zorder=z, **st)

    sc = []
    for k in order:
        if f'score_{k}' in arms:
            auc = control_auc(ev['levels'][k]['auc']) if k == 'uninformative' else ev['levels'][k]['auc']
            sc.append((auc, arms[f'score_{k}']))
    sc.sort(key=lambda t: t[0])
    st = dict(s_score)
    axb.errorbar([r['colos_per_person'] for _, r in sc], [r['crc_death_per_100k'] for _, r in sc],
                 yerr=[r['crc_death_se'] for _, r in sc], color=st.pop('color'), elinewidth=0.9,
                 zorder=4, **st)
    offsets = {'0.51': (0, 8, 'center', 'bottom'), '0.55': (8, 6, 'left', 'bottom'),
               '0.60': (9, -3, 'left', 'center'), '0.65': (-8, -4, 'right', 'top'),
               '0.70': (8, 5, 'left', 'bottom'), '0.75': (0, 9, 'center', 'bottom')}
    for auc, r in sc:
        lbl = f'{auc:.2f}'
        ox, oy, ha, va = offsets.get(lbl, (6, 5, 'left', 'bottom'))
        axb.annotate(lbl, (r['colos_per_person'], r['crc_death_per_100k']),
                     textcoords='offset points', xytext=(ox, oy), ha=ha, va=va)
    point(arms['q10y'], s_fixed)
    point(arms['dp_death_lam0.001561_q10y'], s_noscore, z=6)
    point(arms['dp_death_lam0.001561_obsclass'], s_known)
    point(sfx['engine'], s_strat)
    # 1.55-2.80 by 735-1045 unless a point or its error bar lies outside
    drawn = [r for _, r in sc] + [arms['q10y'], arms['dp_death_lam0.001561_q10y'],
                                  arms['dp_death_lam0.001561_obsclass'], sfx['engine']]
    axb.set_xlim(min(1.55, min(r['colos_per_person'] for r in drawn) - 0.08),
                 max(2.80, max(r['colos_per_person'] for r in drawn) + 0.08))
    axb.set_ylim(min(735, min(r['crc_death_per_100k'] - r['crc_death_se'] for r in drawn) - 8),
                 max(1045, max(r['crc_death_per_100k'] + r['crc_death_se'] for r in drawn) + 8))
    axb.set_xlabel('Colonoscopies per person')
    axb.set_ylabel('CRC deaths per 100,000')
    title(axb, 'B', f'CMOST engine (n = {N_HEAD:,} per arm)')

    legend_under(fig, ax, [Line2D([], [], **s_score)],
                 [f"Adaptive policy + score, in the model,\nat {fr['target_volume']:.2f} colonoscopies per person"])
    legend_under(fig, axb, [
        Line2D([], [], ls='none', **s_fixed), Line2D([], [], ls='none', **s_noscore),
        Line2D([], [], **s_score), Line2D([], [], ls='none', **s_known),
        Line2D([], [], ls='none', **s_strat),
    ], [
        'Fixed 10-yearly (50/60/70)',
        'Adaptive policy, no score',
        'Adaptive policy + score (AUC 0.51–0.75, as labelled)',
        'Adaptive policy, risk class known',
        'Score-stratified fixed schedule (AUC 0.60)',
    ])
    return finish(fig, 'Figure_S1_risk_score_value')


# --------------------------------------------------------------------------
# Figure S2: imperfect adherence
# --------------------------------------------------------------------------
def figure_s2():
    # every arm, including full attendance (alpha = 1: 'q10y' and the headline
    # policy, the first four chunks of the standard arms), from the one file
    d = load(f'eval_adherence_{TAG}_n{N_GRID}.json')
    alphas = [1.0, 0.7, 0.5, 0.3]
    ring = dict(mec='white', mew=0.6)
    series = (
        ('Fixed 10-yearly\n(missed slot lost)', dict(color=INK, ls='-', lw=1.6, marker='s', ms=5.4, **ring),
         ['q10y', 'q10y_a07', 'q10y_a05', 'q10y_a03']),
        ('Fixed 10-yearly\n+ annual recall', dict(color=GREY, ls=DASH, lw=1.5, marker='D', ms=5.2, **ring),
         ['q10y', 'q10y_recall_a07', 'q10y_recall_a05', 'q10y_recall_a03']),
        ('Adaptive MOMDP policy\n(unchanged, λ = 0.001561)', dict(color=BLUE, ls='-', lw=1.8, marker='o', ms=5.6, **ring),
         ['dp_death_lam0.001561_q10y', 'dp_a07', 'dp_a05', 'dp_a03']),
    )
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), layout='constrained')
    handles, labels = [], []
    for z, (lab, style, keys) in enumerate(series):
        rows = [d[k] for k in keys]
        for ax, yk, sk in ((axes[0], 'crc_death_per_100k', 'crc_death_se'),
                           (axes[1], 'colos_per_person', 'colos_se')):
            st = dict(style)
            ax.errorbar(alphas, [r[yk] for r in rows], yerr=[r[sk] for r in rows],
                        color=st.pop('color'), ls=st.pop('ls'), elinewidth=0.9, zorder=3 + z, **st)
        handles.append(Line2D([], [], **style))
        labels.append(lab)
    no_scr = d['none']['crc_death_per_100k']
    axes[0].axhline(no_scr, color=INK2, ls=DASH, lw=1.0, zorder=2)
    axes[0].text(0.31, no_scr - 22, f'No screening: {no_scr:,.0f}', color=INK2, ha='right', va='top')
    for ax in axes:
        ax.set_xlim(1.04, 0.26)                     # attendance falls from left to right
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.set_xlabel('Per-invitation attendance probability (α)')
    axes[0].set_ylabel('CRC deaths per 100,000')
    axes[1].set_ylabel('Colonoscopies per person')
    title(axes[0], 'A', 'CRC mortality under imperfect adherence')
    title(axes[1], 'B', 'Realised colonoscopy volume')
    fig.legend(handles, labels, loc='outside lower center', ncol=3, columnspacing=2.6)
    return finish(fig, 'Figure_S2_imperfect_adherence')


# --------------------------------------------------------------------------
# Figure S3: efficiency per colonoscopy
# --------------------------------------------------------------------------
def s3_arms():
    head = load(f'eval_headline_{TAG}_n{N_HEAD}.json')
    surv = load(f'eval_surveillance_n{N_HEAD}.json')
    us = load(f'eval_surveillance_us_n{N_HEAD}.json')
    src = dict(head)
    for k in ('q10y_surv', 'q5y_surv'):
        if k in surv['aggregate']:
            src[k] = surv['aggregate'][k]
    for k, r in surv['aggregate'].items():
        if k.startswith('dp_death_lam') and k.endswith('_surv'):
            src[k] = r
    for k in ('us_q10y', 'us_q10y_surv', 'us_q10y_surv_long'):
        if k in us['aggregate']:
            src[k] = us['aggregate'][k]
    for k, r in us['aggregate'].items():
        if k.startswith('dp_death_lam') and k.endswith('_us'):
            src[k] = r
    comparator, adaptive, distilled, observed = GREY_BAR, BLUE, BLUE_LIGHT, ORANGE
    arms = [
        ('q10y', 'Fixed 10-yearly (50/60/70)', comparator),
        ('q5y', 'Fixed 5-yearly (50–75)', comparator),
        ('bestfixed_q10y_54_64_74', 'Best fixed, 10-y volume (54/64/74)', comparator),
        ('bestfixed_q5y_48_54_60_66_72_78', 'Best fixed, 5-y volume (48–78, 6-y)', comparator),
        ('q10y_surv', 'Fixed 10-y + CMOST surveillance', comparator),
        ('q5y_surv', 'Fixed 5-y + CMOST surveillance', comparator),
        ('us_q10y', 'US 10-y (45–75), screening only', comparator),
        ('us_q10y_surv', 'US 10-y + USMSTF surveillance (short)', comparator),
        ('us_q10y_surv_long', 'US 10-y + USMSTF surveillance (long)', comparator),
        ('rule_52_10_5_3_3', 'Distilled 3-tier rule (52; 10/5/3 y)', distilled),
        ('dp_death_lam0.001561_q10y', 'Adaptive (mortality, λ = 0.001561, headline)', adaptive),
        ('dp_inc_lam0.005125_q10y', 'Adaptive (incidence, λ = 0.005125)', adaptive),
        ('dp_death_lam0.001189_surv', 'Adaptive (λ = 0.001189, surv.-matched)', adaptive),
        ('dp_death_lam0.00107_us', 'Adaptive (λ = 0.00107, below US vol.)', adaptive),
        ('dp_death_lam0.00101_us', 'Adaptive (λ = 0.00101, above US vol.)', adaptive),
        ('dp_death_lam0.00069_q5y', 'Adaptive (mortality, λ = 0.00069, 5-y vol.)', adaptive),
        ('dp_death_lam0.000525_q5y', 'Adaptive (mortality, λ = 0.000525)', adaptive),
        ('dp_inc_lam0.002264_q5y', 'Adaptive (incidence, λ = 0.002264)', adaptive),
        ('dp_inc_lam0.001724_q5y', 'Adaptive (incidence, λ = 0.001724)', adaptive),
        ('dp_death_lam0.001561_obsclass', 'Adaptive + observed risk class (λ = 0.001561)', observed),
    ]
    absent = [a[0] for a in arms if a[0] not in src]
    if absent:
        raise MissingInput(f'Figure S3: arms {absent} are in none of eval_headline / eval_surveillance(_us)')
    return src, arms


def figure_s3():
    src, arms = s3_arms()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.6), sharey=True, layout='constrained')
    y_pos = np.arange(len(arms))
    for ax, key, xlab, letter, text in (
        (axes[0], 'deaths_averted_per_1000_colos', 'CRC deaths averted\nper 1,000 colonoscopies',
         'A', 'Mortality efficiency'),
        (axes[1], 'cases_averted_per_1000_colos', 'CRC diagnoses averted\nper 1,000 colonoscopies',
         'B', 'Incidence efficiency'),
    ):
        vals = [src[k][key] for k, _, _ in arms]
        ax.barh(y_pos, vals, color=[c for _, _, c in arms], height=0.64, edgecolor='none', zorder=3)
        for yy, val in zip(y_pos, vals):
            ax.annotate(f'{val:.2f}', (val, yy), textcoords='offset points', xytext=(3, 0),
                        ha='left', va='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lab for _, lab, _ in arms])
        ax.set_ylim(len(arms) - 0.4, -0.6)          # first arm at the top
        ax.set_xlim(0, max(vals) * 1.17)
        ax.set_xlabel(xlab)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
        title(ax, letter, text)
    fig.legend(
        [Patch(fc=GREY_BAR), Patch(fc=BLUE_LIGHT), Patch(fc=BLUE), Patch(fc=ORANGE)],
        ['Fixed, guideline and programme comparators', 'Rule distilled from the adaptive policy',
         'Adaptive MOMDP policy', 'Adaptive policy, risk class observed'],
        loc='outside lower center', ncol=2, handlelength=1.4, handleheight=0.9)
    return finish(fig, 'Figure_S3_per_colonoscopy_efficiency')


# --------------------------------------------------------------------------
# Figure S4: prediction error against efficiency loss and self-assessment
# --------------------------------------------------------------------------
def figure_s4():
    # Supplementary Table S16: name, prediction error, deaths minus frontier, its SE, forecast error
    name = f'eval_ablation_closed_loop_n{N_HEAD}.json'
    rows = [tuple(r) for r in block(load(name), 'figure_s4_rows', name,
                                    'python -m dp.ablation_closed_loop --analyse --n 1000000')]
    assert [r[0] for r in rows] == ['proposed', 'pooled stages', 'no memory', 'pooled + no memory',
                                    '3 classes', '1 class'], [r[0] for r in rows]
    # the axes keep the limits of the first-reported figure unless a point (with its SE) leaves them
    lo_a = min(min(r[2] - r[3] for r in rows) - 4, -42)
    hi_a = max(max(r[2] + r[3] for r in rows) + 10, 52)
    fe = [r[4] for r in rows if r[4] is not None]
    lo_b, hi_b = min(min(fe, default=0) - 22, -124), max(max(fe, default=0) + 17, 102)
    x_hi = max(max(r[1] for r in rows) + 0.9, 10.3)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.75), layout='constrained')

    def colour(name):
        return BLUE if name == 'proposed' else INK2

    def size(name):
        return 6.6 if name == 'proposed' else 5.6

    xlab = 'Intervention-prediction error\n(mean absolute, percentage points)'

    # Panel A: efficiency loss.  Offsets in points: (dx, dy, ha, va, anchor)
    ax = axes[0]
    ax.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    place_a = {
        'proposed': (8, -14, 'left', 'center', 'point'),
        'pooled stages': (3, 4, 'center', 'bottom', 'top'),
        '3 classes': (-3, 4, 'left', 'bottom', 'top'),
        '1 class': (8, 0, 'left', 'center', 'point'),
        'no memory': (-8, 0, 'right', 'center', 'point'),
        'pooled + no memory': (-8, 0, 'right', 'center', 'point'),
    }
    for name, pe, df, se, _ in rows:
        ax.errorbar([pe], [df], yerr=[se], fmt='o', color=colour(name), ms=size(name), mec='white',
                    mew=0.6, elinewidth=1.1, capsize=2.6, capthick=1.1, zorder=3)
        dx, dy, ha, va, anchor = place_a[name]
        y_anchor = df + se if anchor == 'top' else df
        text = name.replace(' ', '\n') if name == 'pooled stages' else name
        ax.annotate(text, (pe, y_anchor), textcoords='offset points', xytext=(dx, dy), ha=ha, va=va,
                    linespacing=1.0)
    ax.set_xlim(0.0, x_hi)
    ax.set_ylim(lo_a, hi_a)
    ax.set_xlabel(xlab)
    ax.set_ylabel("CRC deaths minus proposed model's\nfrontier at the same colonoscopy\nvolume (per 100,000)")
    title(ax, 'A', 'Efficiency loss')

    # Panel B: self-assessment error
    axb = axes[1]
    axb.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    place_b = {
        'proposed': (7, 6, 'left', 'bottom'),
        'pooled stages': (0, 8, 'center', 'bottom'),
        '3 classes': (-3, -8, 'center', 'top'),
        '1 class': (8, 0, 'left', 'center'),
        'no memory': (-8, 0, 'right', 'center'),
        'pooled + no memory': (-8, 0, 'right', 'center'),
    }
    for name, pe, _, _, fe in rows:
        if fe is None:                              # no in-model forecast for this abstraction
            continue
        axb.plot([pe], [fe], 'o', color=colour(name), ms=size(name), mec='white', mew=0.6, zorder=3)
        dx, dy, ha, va = place_b[name]
        axb.annotate(name.replace(' ', '\n') if name == 'pooled stages' else name, (pe, fe),
                     textcoords='offset points', xytext=(dx, dy), ha=ha, va=va)
    axb.set_xlim(0.0, x_hi)
    axb.set_ylim(lo_b, hi_b)
    axb.set_xlabel(xlab)
    axb.set_ylabel("Model-predicted minus engine CRC\ndeaths of the abstraction's own\npolicy (per 100,000)")
    title(axb, 'B', 'Self-assessment error')
    return finish(fig, 'Figure_S4_error_regret')


FIGURES = {
    '2': figure_2, '3': figure_3, '4': figure_4, '5': figure_5,
    'S1': figure_s1, 'S2': figure_s2, 'S3': figure_s3, 'S4': figure_s4,
}


def main(argv):
    global PREVIEW
    args = list(argv)
    if '--preview' in args:
        i = args.index('--preview')
        PREVIEW = Path(args[i + 1])
        del args[i:i + 2]
    if args and args[0] == '--only':
        args.pop(0)
    elif args and args[0] not in FIGURES:
        PREVIEW = Path(args.pop(0))
    if PREVIEW is not None:
        PREVIEW.mkdir(parents=True, exist_ok=True)
    unknown = [a for a in args if a not in FIGURES]
    if unknown:
        raise SystemExit(f'unknown figure(s) {unknown}; choose from {list(FIGURES)}')
    problems, missing = [], []
    for key in (args or FIGURES):
        try:
            problems += FIGURES[key]()
        except MissingInput as e:
            plt.close('all')
            missing.append(key)
            print(f'Figure {key} NOT drawn: {e}')
    if missing:
        print(f'not drawn (missing input): {missing}')
    return 2 if missing else 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
