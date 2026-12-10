"""Simple, large-type charts for the article, drawn from the paper's saved results."""
import os, tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.gettempdir() + '/rb-article-mpl')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np, pandas as pd
from pathlib import Path

R = Path.home() / 'reports/rb-fragility/work/results'
OUT = Path(__file__).with_name('img')
INK, MUTED, GRID, BG = '#191919', '#666666', '#e6e6e6', '#ffffff'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#bbbbbb',
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': BG, 'axes.facecolor': BG})


def title(fig, t, sub):
    fig.text(.06, .93, t, fontsize=26, fontweight='bold', va='top')
    fig.text(.06, .855, sub, fontsize=16, color=MUTED, va='top')


def save(fig, name):
    fig.savefig(OUT / name, dpi=110, facecolor=BG); plt.close(fig)


def bar(ax, x, h, color, w=.6, **k):
    from matplotlib.patches import FancyBboxPatch
    for xi, hi in zip(x, h):
        ax.add_patch(FancyBboxPatch((xi - w / 2, 0), w, hi, boxstyle='round,pad=0,rounding_size=0.04',
                                    mutation_aspect=1, fc=color, ec=BG, lw=2, **k))


# 1. Toy example: the same two scores, two weightings, two different winners.
def toy():
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
    title(fig, 'Same scores. Different weights. Different winner.',
          'A toy example: two models scored on two skills, Chat and Safety')
    A, B = (98, 90), (92, 95)
    for ax, (wc, ws), head in zip(axes, [(.5, .5), (.45, .55)], ['Weights 50 / 50', 'Weights 45 / 55']):
        sa, sb = wc * A[0] + ws * A[1], wc * B[0] + ws * B[1]
        bar(ax, [0, 1], [sa, sb], None or BLUE, w=.55)
        ax.patches[1].set_facecolor(ORANGE)
        for x, s in [(0, sa), (1, sb)]:
            ax.text(x, s + .25, f'{s:.2f}', ha='center', fontsize=22, fontweight='bold')
        win = 'Model A wins' if sa > sb else 'Model B wins'
        ax.set_title(f'{head}\n{win}', fontsize=19, pad=14, color=INK)
        ax.set_xticks([0, 1], ['Model A\nChat 98, Safety 90', 'Model B\nChat 92, Safety 95'], fontsize=15, color=INK)
        ax.set_ylim(90, 95.5); ax.set_xlim(-.6, 1.6)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    axes[0].set_ylabel('Overall score')
    fig.subplots_adjust(top=.68, bottom=.17, left=.08, right=.97, wspace=.15)
    save(fig, '1-toy-flip.png')


# 2. The real #1 vs #2 on RewardBench.
def real_case():
    fig, ax = plt.subplots(figsize=(16, 9))
    title(fig, 'The real #1 vs #2 on RewardBench',
          'INF-ORM-Llama3.1-70B leads QRM-Gemma-2-27B by 0.67 points. Moving 6.1% of the weight makes it a tie.')
    rows = [('LLMBar adversarial (GPTOut)', -2.58), ('XSTest should-respond', -3.50), ('DoNotAnswer (safety)', +6.08)]
    y = np.arange(len(rows))[::-1]
    for yi, (name, v) in zip(y, rows):
        c = ORANGE if v < 0 else BLUE
        ax.barh(yi, v, height=.5, color=c)
        ax.text(v / 2, yi, f'{v:+.2f}%', va='center', ha='center', fontsize=19, fontweight='bold', color='white')
    ax.set_yticks(y, [r[0] for r in rows], fontsize=17, color=INK)
    ax.axvline(0, color='#999999', lw=1.2); ax.set_xlim(-4.5, 7); ax.set_xticks([])
    ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False); ax.tick_params(length=0)
    ax.text(-2.2, -.75, 'take weight from these', color=MUTED, ha='center', fontsize=15)
    ax.text(3.0, -.75, 'give it to this', color=MUTED, ha='center', fontsize=15)
    fig.subplots_adjust(top=.74, bottom=.14, left=.30, right=.97)
    save(fig, '2-real-flip.png')


# 3. How many top-10 pairs can be tied, as the weight budget grows.
def curve():
    p = pd.read_csv(R / 'pairs.csv').query("variant=='U' and top10")
    six = pd.read_csv(R / 'rb2_six_domain_pairs.csv').query("cohort=='eligible' and rank_b<=10")
    fig, ax = plt.subplots(figsize=(16, 9))
    title(fig, 'How much weight must move to tie two top-10 models?',
          'Share of the 45 top-10 pairs that can be tied, by how much of the benchmark weight you move')
    series = [(p[p.benchmark == 'rb1'].radius, 'RewardBench', BLUE),
              (six.radius, 'RewardBench 2, all 6 parts', AQUA),
              (p[p.benchmark == 'rb2'].radius, 'RewardBench 2, without Ties', ORANGE)]
    for radii, label, color in series:
        r = radii.astype(float).to_numpy(); x = np.sort(r[r <= .5])
        yv = np.arange(1, len(x) + 1) / len(r)
        ax.step(np.r_[0, x, .5], np.r_[0, yv, yv[-1]], where='post', color=color, lw=3.5)
        ax.text(.505, yv[-1], f' {label}', color=INK, va='center', fontsize=16)
    ax.axvline(.10, color='#999999', ls='--', lw=1.5)
    ax.text(.103, .97, '10% of weight moved', color=MUTED, fontsize=15, va='top')
    ax.set_xlim(0, .5); ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Share of benchmark weight moved'); ax.set_ylabel('Top-10 pairs that can tie')
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.subplots_adjust(top=.76, bottom=.13, left=.1, right=.72)
    save(fig, '3-tie-curve.png')
    return {l: int((r.astype(float) <= .10 + 1e-12).sum()) for r, l, _ in series}


# 4. Headline counts at a 10% budget.
def counts(c):
    fig, ax = plt.subplots(figsize=(16, 9))
    title(fig, 'Half the top-10 matchups can be tied with a 10% nudge',
          'Top-10 pairs (out of 45) that can be tied by moving at most 10% of the weight')
    labels = ['RewardBench', 'RewardBench 2\nwithout Ties', 'RewardBench 2\nall 6 parts']
    vals = [c['RewardBench'], c['RewardBench 2, without Ties'], c['RewardBench 2, all 6 parts']]
    bar(ax, range(3), vals, BLUE, w=.55)
    for i, (v, col) in enumerate(zip(vals, [BLUE, ORANGE, AQUA])):
        ax.patches[i].set_facecolor(col)
        ax.text(i, v + .8, f'{v} of 45', ha='center', fontsize=24, fontweight='bold')
    ax.set_xticks(range(3), labels, fontsize=17, color=INK); ax.set_ylim(0, 45); ax.set_xlim(-.6, 2.6)
    ax.set_yticks([0, 15, 30, 45]); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.subplots_adjust(top=.74, bottom=.16, left=.08, right=.97)
    save(fig, '4-counts.png')


# 5. Published Ties score vs the plain average of the Ties items.
def ties():
    t = pd.read_csv(R / 'rb2_ties_check.csv').dropna()
    t = t[t.finite_item_outcomes >= 102]
    gap = (t.stored_Ties - t.naive_item_mean).abs() * 100
    fig, ax = plt.subplots(figsize=(16, 9))
    title(fig, 'Something did not add up',
          f'RewardBench 2 "Ties": the published score vs the plain average of its own items, {len(t)} models')
    ax.plot([0, 1], [0, 1], color='#999999', ls='--', lw=1.5)
    ax.text(.97, .90, 'perfect match line', color=MUTED, fontsize=15, ha='right')
    ax.scatter(t.naive_item_mean, t.stored_Ties, s=70, color=BLUE, ec=BG, lw=1.5, zorder=3)
    lo = min(t.naive_item_mean.min(), t.stored_Ties.min()) - .03
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Plain average of the Ties items'); ax.set_ylabel('Published Ties score')
    ax.text(.03, .93, f'0 of {len(t)} match\nmedian gap {gap.median():.2f} points', transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.subplots_adjust(top=.76, bottom=.13, left=.1, right=.95)
    save(fig, '5-ties-audit.png')
    return len(t), gap.median()


# 6. The weights you never see: RewardBench's four parts.
def weights():
    fig, ax = plt.subplots(figsize=(16, 6))
    title(fig, 'A leaderboard score is a recipe', 'RewardBench averages four parts, 25% each. That split is a choice.')
    parts = [('Chat', BLUE), ('Chat Hard', ORANGE), ('Safety', AQUA), ('Reasoning', '#f2a600')]
    left = 0
    for name, col in parts:
        ax.barh(0, 25, left=left, color=col, ec=BG, lw=3, height=.6)
        ax.text(left + 12.5, 0, f'{name}\n25%', ha='center', va='center', fontsize=19, fontweight='bold', color=INK)
        left += 25
    ax.set_xlim(0, 100); ax.axis('off')
    fig.subplots_adjust(top=.66, bottom=.08, left=.06, right=.94)
    save(fig, '0-recipe.png')


if __name__ == '__main__':
    weights(); toy(); real_case(); c = curve(); counts(c); print(c, ties())
