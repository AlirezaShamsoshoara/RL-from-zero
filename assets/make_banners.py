#!/usr/bin/env python3
"""Banners for the RL-from-zero READMEs: one for the repository, one per algorithm.

Every banner is 1280 x 320 on white with the same left column (series label, algorithm name,
full name, a one-line idea, chips for environment, actions and family) and a concept diagram on
the right that shows the algorithm's core idea. Text is measured with the fonts the renderer
uses (Liberation Serif and Liberation Sans), so nothing is clipped. PNGs are rendered at 2x
(2560 x 640) with headless Chromium through Playwright.

Usage (from the repository root):
  python assets/make_banners.py --repo .           # write every README banner PNG in place
  python assets/make_banners.py --out <dir>        # write SVG and PNG copies for review
  python assets/make_banners.py --repo . --only trpo
Needs Pillow and Playwright with Chromium (pip install playwright; playwright install chromium).
To add an algorithm, add an art_<algo> function and a BANNERS entry with its README path.
"""
import argparse
import math
import pathlib

from PIL import ImageFont

W, H = 1280, 320
INK, MUTED, SOFT, RULE, GRID = '#1d2733', '#56616e', '#8d99a6', '#d5dbe2', '#e4e8ed'
BLUE, BLUE_T, GREEN, GREEN_T, OCHRE, OCHRE_T = '#2356a8', '#eef3fb', '#39754d', '#edf5ef', '#996418', '#fbf4e6'
FONTS = {
    'serif-bold': ('Liberation Serif', 700, 'normal', '/usr/share/fonts/liberation-serif/LiberationSerif-Bold.ttf'),
    'serif-italic': ('Liberation Serif', 400, 'italic', '/usr/share/fonts/liberation-serif/LiberationSerif-Italic.ttf'),
    'sans': ('Liberation Sans', 400, 'normal', '/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf'),
    'sans-bold': ('Liberation Sans', 700, 'normal', '/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf'),
}
TEXT_X, TEXT_W = 56, 548
ART = (664, 40, 1236, 280)  # x0, y0, x1, y1 of the concept area


def measure(text, font, size):
    return ImageFont.truetype(FONTS[font][3], size).getlength(text)


def wrap(text, font, size, width):
    lines, line = [], ''
    for word in text.split():
        trial = f'{line} {word}'.strip()
        if measure(trial, font, size) <= width:
            line = trial
        else:
            lines.append(line); line = word
    return lines + [line]


class Svg:
    def __init__(self):
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, font='sans', size=14, fill=INK, anchor='start', extra=''):
        fam, weight, style, _ = FONTS[font]
        s = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-weight="{weight}" font-style="{style}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>')

    def line(self, x1, y1, x2, y2, stroke=INK, width=1.5, dash=None, arrow=False, cap='round'):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        m = ' marker-end="url(#arrow-%s)"' % stroke.strip('#') if arrow else ''
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="{cap}"{d}{m}/>')

    def path(self, d, stroke=INK, width=1.5, fill='none', dash=None, arrow=False, opacity=None):
        extra = (f' stroke-dasharray="{dash}"' if dash else '') + (' marker-end="url(#arrow-%s)"' % stroke.strip('#') if arrow else '') + (f' opacity="{opacity}"' if opacity is not None else '')
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round"{extra}/>')

    def rect(self, x, y, w, h, fill='#fff', stroke=RULE, width=1.2, r=4, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def circle(self, x, y, r, fill='#fff', stroke=INK, width=1.4):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def ellipse(self, x, y, rx, ry, angle=0, fill='none', stroke=INK, width=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" transform="rotate({angle} {x:.1f} {y:.1f})" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{d}/>')


def polyline(points):
    return 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in points)


def network(svg, x, y, layers, gap_x, gap_y, node_r=6, color=SOFT, edge=GRID, highlight=None):
    """Draw a small fully connected network; returns node positions per layer."""
    pos = []
    for i, n in enumerate(layers):
        top = y - (n - 1) * gap_y / 2
        pos.append([(x + i * gap_x, top + k * gap_y) for k in range(n)])
    for a, b in zip(pos, pos[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                svg.line(x1, y1, x2, y2, stroke=edge, width=0.9)
    for i, layer in enumerate(pos):
        for k, (cx, cy) in enumerate(layer):
            stroke = highlight.get((i, k), color) if highlight else color
            svg.circle(cx, cy, node_r, fill='#fff', stroke=stroke, width=1.4)
    return pos


# ---------- concept diagrams (each draws inside ART) ----------

def art_qlearning(s):
    x0, y0 = 690, 64
    cols, rows, cw, ch = ['←', '↓', '→', '↑'], 4, 58, 34
    s.text(x0 + 2 * cw + 30, y0 - 8, 'Q-table: one value per state and action', 'sans', 13, MUTED, 'middle')
    for j, c in enumerate(cols):
        s.text(x0 + 46 + j * cw + cw / 2, y0 + 18, c, 'sans-bold', 15, MUTED, 'middle')
    for i in range(rows):
        s.text(x0 + 30, y0 + 30 + i * ch + ch / 2 + 6, f's{i + 1}', 'serif-italic', 16, MUTED, 'end')
        for j in range(4):
            hot = (i, j) == (1, 2)
            s.rect(x0 + 46 + j * cw, y0 + 30 + i * ch, cw - 4, ch - 4, fill=OCHRE_T if hot else '#fff', stroke=OCHRE if hot else RULE, width=1.8 if hot else 1.1, r=3)
    hx, hy = x0 + 46 + 2 * cw + (cw - 4) / 2, y0 + 30 + ch + (ch - 4) / 2
    s.text(hx, hy + 5, 'Q(s,a)', 'serif-italic', 15, OCHRE, 'middle')
    bx = 1000
    s.rect(bx, 112, 212, 74, fill=BLUE_T, stroke=BLUE, width=1.3, r=8)
    s.text(bx + 106, 142, 'target', 'sans-bold', 13, BLUE, 'middle')
    s.text(bx + 106, 168, 'r + γ max Q(s′, a′)', 'serif-italic', 18, INK, 'middle')
    s.path(f'M{bx},{150} C{bx - 40},{150} {hx + 70},{hy - 2} {hx + 33},{hy - 2}', stroke=BLUE, width=1.8, arrow=True)
    s.text(950, 262, 'Q(s,a) ← Q(s,a) + α [ target − Q(s,a) ]', 'serif-italic', 19, INK, 'middle')


def art_dqn(s):
    # Replay buffer feeding a network that outputs one value per action, plus a target network copy.
    s.text(712, 70, 'replay buffer', 'sans-bold', 13, MUTED, 'middle')
    for k in range(6):
        s.rect(676, 82 + k * 22, 72, 16, fill='#fff' if k % 2 else BLUE_T, stroke=RULE, width=1, r=3)
    s.line(756, 148, 812, 148, stroke=BLUE, width=1.6, arrow=True)
    s.text(784, 140, 'sample', 'sans', 12, MUTED, 'middle')
    pos = network(s, 840, 148, [4, 6, 6, 3], 64, 22, node_r=6)
    outs = pos[-1]
    vals = [0.42, 0.78, 0.55]
    for (cx, cy), v, name in zip(outs, vals, ['left', 'none', 'right']):
        best = v == max(vals)
        s.rect(cx + 14, cy - 7, 90 * v, 14, fill=BLUE if best else BLUE_T, stroke=BLUE, width=1, r=2)
        s.text(cx + 14 + 90 * v + 8, cy + 5, name, 'sans', 12, INK if best else MUTED)
    s.text(1072, 82, 'Q(s, a) for each action', 'sans', 13, MUTED, 'middle')
    s.rect(870, 236, 150, 34, fill=OCHRE_T, stroke=OCHRE, width=1.2, r=6)
    s.text(945, 258, 'target network', 'sans-bold', 13, OCHRE, 'middle')
    s.line(936, 218, 936, 230, stroke=OCHRE, width=1.5, dash='3 3', arrow=True)
    s.text(1032, 251, 'a copy, refreshed every', 'sans', 12, MUTED)
    s.text(1032, 266, 'C steps, gives steady targets', 'sans', 12, MUTED)


def art_a3c(s):
    for i in range(4):
        x, y = 680, 58 + i * 52
        s.rect(x, y, 116, 40, fill='#fff', stroke=RULE, r=6)
        s.text(x + 12, y + 25, f'worker {i + 1}', 'sans-bold', 13, [BLUE, GREEN, OCHRE, MUTED][i])
        s.line(x + 124, y + 20, 862, 160, stroke=SOFT, width=1.3, arrow=True)
    s.text(830, 54, 'push gradients', 'sans', 12, MUTED)
    pos = network(s, 884, 160, [4, 5, 5], 58, 24, node_r=6)
    top = pos[-1]
    for k, (cx, cy) in enumerate([(1060, 112), (1060, 136), (1060, 160), (1060, 184)]):
        s.line(top[2][0] + 6, top[2][1], cx - 8, cy, stroke=GRID, width=0.9)
        s.circle(cx, cy, 8, fill=BLUE_T, stroke=BLUE, width=1.4)
    s.text(1076, 104, 'actor  π(a | s)', 'serif-italic', 17, BLUE)
    s.circle(1060, 236, 8, fill=OCHRE_T, stroke=OCHRE, width=1.4)
    s.line(top[4][0] + 6, top[4][1], 1052, 236, stroke=GRID, width=0.9)
    s.text(1076, 242, 'critic  V(s)', 'serif-italic', 17, OCHRE)
    s.text(1002, 274, 'one shared network', 'sans', 12, MUTED, 'middle')


def art_trpo(s):
    # Surrogate objective rising toward the upper right; trust region around the old policy.
    ox, oy = 1062, 118
    for k, (rx, ry) in enumerate([(32, 17), (66, 35), (102, 53), (138, 72)]):
        s.ellipse(ox, oy, rx, ry, angle=-18, stroke=RULE if k == 0 else GRID, width=1.3)
    s.text(ox, oy + 5, 'higher L(θ)', 'sans', 12, SOFT, 'middle')
    cx, cy, rx, ry, rot = 852, 196, 96, 50, -18
    s.ellipse(cx, cy, rx, ry, angle=rot, fill=GREEN_T, stroke=GREEN, width=1.6, dash='6 5')
    s.text(cx, cy + 74, 'trust region:  KL(π_old ‖ π) ≤ δ', 'serif-italic', 17, GREEN, 'middle')
    ang = math.atan2(oy - cy, ox - cx)
    rr = math.radians(rot)
    ux, uy = math.cos(ang - rr), math.sin(ang - rr)
    t = 1 / math.sqrt((ux / rx) ** 2 + (uy / ry) ** 2)
    ex, ey = cx + t * math.cos(ang), cy + t * math.sin(ang)
    s.circle(cx, cy, 5.5, fill=INK, stroke=INK)
    s.text(cx - 10, cy + 22, 'θ_old', 'serif-italic', 16, INK, 'end')
    s.line(cx, cy, ex - 6 * math.cos(ang), ey - 6 * math.sin(ang), stroke=BLUE, width=2.4, arrow=True)
    for f in (0.5, 0.75):
        s.circle(cx + (ex - cx) * f, cy + (ey - cy) * f, 3.2, fill='#fff', stroke=BLUE, width=1.3)
    s.circle(ex, ey, 5.5, fill=BLUE, stroke=BLUE)
    s.text(ex + 6, ey - 14, 'θ_new', 'serif-italic', 16, BLUE)
    s.text(1000, 226, 'step along the natural gradient,', 'sans', 12.5, MUTED)
    s.text(1000, 243, 'as far as the region allows;', 'sans', 12.5, MUTED)
    s.text(1000, 260, 'a line search checks it', 'sans', 12.5, MUTED)


def art_ppo(s):
    eps = 0.2
    for k, (label, sign) in enumerate([('A > 0', 1), ('A < 0', -1)]):
        x0, y0, w, h = 690 + k * 276, 62, 236, 168
        rx = lambda r: x0 + (r - 0.5) / 1.0 * w
        ry = lambda v: y0 + h / 2 - v * 52
        s.line(x0, ry(0), x0 + w, ry(0), stroke=RULE, width=1.1)
        for r, name in ((1 - eps, '1−ε'), (1, '1'), (1 + eps, '1+ε')):
            s.line(rx(r), y0 + 4, rx(r), y0 + h - 4, stroke=GRID if r == 1 else SOFT, width=1, dash=None if r == 1 else '4 4')
            s.text(rx(r), y0 + h + 17, name, 'serif-italic', 14, MUTED, 'middle')
        pts = []
        for i in range(101):
            r = 0.5 + i / 100
            clipped = min(max(r, 1 - eps), 1 + eps)
            pts.append((rx(r), ry(min(r * sign, clipped * sign))))
        color = GREEN if sign > 0 else OCHRE
        s.path(polyline(pts), stroke=color, width=2.6)
        s.text(x0 + 6, y0 + 12, label, 'serif-italic', 17, color)
        s.text(x0 + w + 4, ry(0) + 5, 'r', 'serif-italic', 16, MUTED)
    s.text(950, 276, 'objective = min( r A ,  clip(r, 1−ε, 1+ε) A ),   r = π / π_old', 'serif-italic', 16, INK, 'middle')


def critic_curve(a):
    return 0.95 * math.exp(-((a - 0.35) ** 2) / 0.18) + 0.25 * math.exp(-((a + 0.55) ** 2) / 0.05)


def art_ddpg(s):
    x0, y0, w, h = 700, 70, 400, 170
    ax = lambda a: x0 + (a + 1) / 2 * w
    ay = lambda q: y0 + h - q * 150
    s.line(x0, y0 + h, x0 + w, y0 + h, stroke=RULE, width=1.1)
    s.text(x0 + w + 6, y0 + h + 5, 'a', 'serif-italic', 17, MUTED)
    s.text(x0 - 6, y0 + 4, 'Q(s, a)', 'serif-italic', 16, MUTED, 'end')
    s.path(polyline([(ax(a), ay(critic_curve(a))) for a in [i / 100 - 1 for i in range(201)]]), stroke=OCHRE, width=2.4)
    a0 = -0.05
    q0 = critic_curve(a0)
    slope = (critic_curve(a0 + 1e-3) - critic_curve(a0 - 1e-3)) / 2e-3
    s.line(ax(a0), y0 + h, ax(a0), ay(q0), stroke=SOFT, width=1, dash='3 4')
    s.circle(ax(a0), ay(q0), 6, fill=BLUE, stroke=BLUE)
    dx = 0.22
    s.line(ax(a0), ay(q0), ax(a0 + dx), ay(q0 + slope * dx), stroke=BLUE, width=2.2, arrow=True)
    s.text(ax(a0), y0 + h + 20, 'μ(s)', 'serif-italic', 17, BLUE, 'middle')
    s.text(1120, 96, 'the actor outputs one', 'sans', 13, MUTED)
    s.text(1120, 114, 'action and moves it', 'sans', 13, MUTED)
    s.text(1120, 132, 'up the critic\u2019s slope', 'sans', 13, MUTED)
    s.text(1120, 176, '∇ₐ Q(s, a) at a = μ(s)', 'serif-italic', 16, BLUE)


def art_td3(s):
    x0, y0, w, h = 700, 64, 330, 150
    ax = lambda a: x0 + (a + 1) / 2 * w
    ay = lambda q: y0 + h - q * 120
    q1 = lambda a: 0.85 * math.exp(-((a - 0.2) ** 2) / 0.25) + 0.12
    q2 = lambda a: 0.75 * math.exp(-((a - 0.45) ** 2) / 0.2) + 0.2
    grid = [i / 100 - 1 for i in range(201)]
    s.line(x0, y0 + h, x0 + w, y0 + h, stroke=RULE, width=1.1)
    s.path(polyline([(ax(a), ay(q1(a))) for a in grid]), stroke=BLUE, width=1.8)
    s.path(polyline([(ax(a), ay(q2(a))) for a in grid]), stroke=GREEN, width=1.8)
    s.path(polyline([(ax(a), ay(min(q1(a), q2(a)))) for a in grid]), stroke=OCHRE, width=3.2, opacity=0.85)
    s.text(x0 + 4, y0 + 10, 'Q₁', 'serif-italic', 17, BLUE)
    s.text(x0 + 40, y0 + 10, 'Q₂', 'serif-italic', 17, GREEN)
    s.text(x0 + 82, y0 + 10, 'min(Q₁, Q₂): the target', 'serif-italic', 16, OCHRE)
    s.text(x0 + w + 6, y0 + h + 5, 'a', 'serif-italic', 17, MUTED)
    tx, ty = 1062, 86
    s.text(tx, ty, 'critic updates', 'sans', 12, MUTED)
    s.text(tx, ty + 46, 'actor updates', 'sans', 12, MUTED)
    for k in range(6):
        s.circle(tx + 8 + k * 26, ty + 16, 6, fill=BLUE, stroke=BLUE)
        on = k % 2 == 1
        s.circle(tx + 8 + k * 26, ty + 62, 6, fill=OCHRE if on else '#fff', stroke=OCHRE if on else RULE)
    s.text(tx, ty + 96, 'delayed: every 2nd step', 'sans', 12, MUTED)
    bx = lambda a: 760 + (a + 1) * 60
    s.path(polyline([(bx(a), 262 - 22 * math.exp(-(a ** 2) / 0.08)) for a in [i / 50 - 1 for i in range(101)]]), stroke=SOFT, width=1.4)
    s.text(900, 262, 'target action + small clipped noise', 'sans', 12, MUTED)


def art_sac(s):
    x0, y0, w, h = 700, 66, 380, 168
    ax = lambda a: x0 + (a + 1) / 2 * w
    pdf = lambda a, m, sd: math.exp(-((a - m) ** 2) / (2 * sd * sd)) / (sd * math.sqrt(2 * math.pi))
    grid = [i / 100 - 1 for i in range(201)]
    s.line(x0, y0 + h, x0 + w, y0 + h, stroke=RULE, width=1.1)
    wide = [(ax(a), y0 + h - pdf(a, 0.15, 0.34) * 118) for a in grid]
    s.path(polyline(wide) + f' L{ax(1):.1f},{y0 + h} L{ax(-1):.1f},{y0 + h} Z', stroke='none', fill=GREEN_T)
    s.path(polyline(wide), stroke=GREEN, width=2.4)
    s.path(polyline([(ax(a), y0 + h - pdf(a, 0.3, 0.09) * 30) for a in grid]), stroke=SOFT, width=1.4, dash='5 4')
    s.text(ax(0.3) + 40, y0 + 28, 'a nearly certain policy', 'sans', 12, SOFT)
    s.text(ax(-0.9), y0 + h - 70, 'π(a | s)', 'serif-italic', 17, GREEN)
    s.text(x0 + w + 6, y0 + h + 5, 'a', 'serif-italic', 17, MUTED)
    s.text(1100, 116, 'maximize', 'sans', 13, MUTED)
    s.text(1100, 142, 'r + α H(π(· | s))', 'serif-italic', 18, INK)
    s.text(1100, 176, 'entropy keeps the', 'sans', 13, MUTED)
    s.text(1100, 194, 'policy wide; α sets', 'sans', 13, MUTED)
    s.text(1100, 212, 'how much it counts', 'sans', 13, MUTED)


def art_iql(s):
    s.add(f'<ellipse cx="740" cy="86" rx="52" ry="14" fill="{BLUE_T}" stroke="{BLUE}" stroke-width="1.4"/>')
    s.add(f'<path d="M688,86 L688,190 A52,14 0 0 0 792,190 L792,86" fill="{BLUE_T}" stroke="{BLUE}" stroke-width="1.4"/>')
    for yy in (120, 150):
        s.add(f'<path d="M688,{yy} A52,14 0 0 0 792,{yy}" fill="none" stroke="{BLUE}" stroke-width="1"/>')
    s.text(740, 226, 'a fixed dataset', 'sans-bold', 13, BLUE, 'middle')
    s.text(740, 244, '(s, a, r, s′)', 'serif-italic', 15, MUTED, 'middle')
    s.text(740, 262, 'no new environment data', 'sans', 12, MUTED, 'middle')
    x0, y0, w, h = 850, 70, 260, 170
    ux = lambda u: x0 + (u + 1) / 2 * w
    tau = 0.7
    loss = lambda u: (tau if u >= 0 else 1 - tau) * u * u
    s.line(x0, y0 + h, x0 + w, y0 + h, stroke=RULE, width=1.1)
    s.line(ux(0), y0 + 4, ux(0), y0 + h, stroke=GRID, width=1)
    s.path(polyline([(ux(u), y0 + h - loss(u) * 210) for u in [i / 100 - 1 for i in range(201)]]), stroke=OCHRE, width=2.6)
    s.text(x0 + w + 6, y0 + h + 5, 'u', 'serif-italic', 17, MUTED)
    s.text(ux(0), y0 + h + 20, '0', 'serif-italic', 15, MUTED, 'middle')
    s.text(x0 + 4, y0 + 12, 'expectile loss, τ = 0.7', 'sans', 12, MUTED)
    s.text(1124, 118, 'V learns an upper', 'sans', 13, MUTED)
    s.text(1124, 136, 'expectile of Q over', 'sans', 13, MUTED)
    s.text(1124, 154, 'actions in the data', 'sans', 13, MUTED)
    s.text(1124, 188, 'π ∝ exp(β A)', 'serif-italic', 18, INK)


def art_independent_ql(s):
    cells, x0, y = 7, 724, 196
    goals = {5: (BLUE, BLUE_T, 'goal 1'), 6: (OCHRE, OCHRE_T, 'goal 2')}
    for i in range(cells):
        color, tint, label = goals.get(i, (RULE, '#fff', ''))
        s.rect(x0 + i * 62, y, 56, 42, fill=tint, stroke=color if label else RULE, width=1.4 if label else 1.2, r=4)
        if label:
            s.text(x0 + i * 62 + 28, y + 62, label, 'sans-bold', 12, color, 'middle')
    for k, (cell, color, name) in enumerate([(1, BLUE, 'agent 1'), (3, OCHRE, 'agent 2')]):
        cx = x0 + cell * 62 + 28
        s.circle(cx, y + 21, 12, fill=color, stroke=color)
        s.line(cx + 16, y + 21, cx + 40, y + 21, stroke=color, width=1.6, arrow=True)
        tx = 700 + k * 270
        s.text(tx + 80, 70, f'{name}: its own Q-table', 'sans-bold', 13, color, 'middle')
        for i in range(3):
            for j in range(2):
                s.rect(tx + 34 + j * 46, 82 + i * 24, 42, 20, fill='#fff', stroke=color, width=1, r=3)
        s.line(tx + 80, 156, cx, y - 6, stroke=color, width=1.4, dash='4 4', arrow=True)
    s.text(1228, 124, 'each agent treats', 'sans', 12, MUTED, 'end')
    s.text(1228, 140, 'the other as part', 'sans', 12, MUTED, 'end')
    s.text(1228, 156, 'of the world; a bonus', 'sans', 12, MUTED, 'end')
    s.text(1228, 172, 'when both arrive', 'sans', 12, MUTED, 'end')


def art_nash_ql(s):
    x0, y0, cw, ch = 790, 92, 118, 62
    s.text(x0 + cw, y0 - 22, 'agent 2', 'sans-bold', 13, OCHRE, 'middle')
    s.text(x0 - 44, y0 + ch + 5, 'agent 1', 'sans-bold', 13, BLUE, 'middle', extra=f' transform="rotate(-90 {x0 - 44} {y0 + ch})"')
    for j, a in enumerate(['c', 'd']):
        s.text(x0 + j * cw + cw / 2, y0 - 6, a, 'serif-italic', 16, OCHRE, 'middle')
    for i, a in enumerate(['a', 'b']):
        s.text(x0 - 14, y0 + i * ch + ch / 2 + 5, a, 'serif-italic', 16, BLUE, 'middle')
    payoff = [[3, 1], [4, 2]]
    for i in range(2):
        for j in range(2):
            eq = (i, j) == (1, 1)
            s.rect(x0 + j * cw, y0 + i * ch, cw - 6, ch - 6, fill=GREEN_T if eq else '#fff', stroke=GREEN if eq else RULE, width=1.8 if eq else 1.1, r=4)
            v = payoff[i][j]
            s.text(x0 + j * cw + (cw - 6) / 2, y0 + i * ch + (ch - 6) / 2 + 6, f'{v}, \u2212{v}', 'serif-italic', 19, INK, 'middle')
    s.text(1060, 112, 'learn Q for joint actions', 'sans', 13, MUTED)
    s.text(1060, 140, 'update with the value', 'sans', 13, MUTED)
    s.text(1060, 158, 'of the stage game\u2019s', 'sans', 13, MUTED)
    s.text(1060, 176, 'Nash equilibrium', 'sans', 13, MUTED)
    s.text(1060, 214, 'here: (b, d), value 2', 'sans-bold', 13, GREEN)
    s.text(x0 + cw, y0 + 2 * ch + 22, 'zero-sum: one agent\u2019s gain is the other\u2019s loss', 'sans', 12, MUTED, 'middle')


def art_maddpg(s):
    s.rect(960, 66, 250, 64, fill=OCHRE_T, stroke=OCHRE, width=1.3, r=8)
    s.text(1085, 92, 'a centralized critic per agent', 'sans-bold', 13, OCHRE, 'middle')
    s.text(1085, 116, 'Qᵢ(o₁, o₂, o₃, a₁, a₂, a₃)', 'serif-italic', 16, INK, 'middle')
    for k, color in enumerate([BLUE, GREEN, MUTED]):
        y = 92 + k * 62
        s.text(700, y + 5, f'o{"₁₂₃"[k]}', 'serif-italic', 17, MUTED)
        s.line(722, y, 760, y, stroke=SOFT, width=1.2, arrow=True)
        s.circle(786, y, 20, fill='#fff', stroke=color, width=1.8)
        s.text(786, y + 6, f'μ{"₁₂₃"[k]}', 'serif-italic', 17, color, 'middle')
        s.line(808, y, 850, y, stroke=SOFT, width=1.2, arrow=True)
        s.text(862, y + 5, f'a{"₁₂₃"[k]}', 'serif-italic', 17, MUTED)
        s.path(f'M886,{y - 4} C920,{y - 4} 930,110 954,104', stroke=OCHRE, width=1.1, dash='4 4')
    s.text(1085, 172, 'used only while training', 'sans', 12, MUTED, 'middle')
    s.text(1085, 214, 'each actor acts on its', 'sans', 13, MUTED, 'middle')
    s.text(1085, 232, 'own observation alone', 'sans', 13, MUTED, 'middle')


def art_mappo(s):
    for k in range(3):
        x = 700 + k * 64
        s.circle(x + 20, 214, 14, fill=[BLUE_T, GREEN_T, OCHRE_T][k], stroke=[BLUE, GREEN, OCHRE][k], width=1.6)
        s.text(x + 20, 219, f'{k + 1}', 'sans-bold', 13, INK, 'middle')
        s.line(x + 20, 198, 790, 150, stroke=SOFT, width=1.2)
    s.text(782, 252, 'agents share one policy', 'sans', 12, MUTED, 'middle')
    s.rect(730, 104, 120, 46, fill=BLUE_T, stroke=BLUE, width=1.3, r=8)
    s.text(790, 124, 'shared policy', 'sans-bold', 13, BLUE, 'middle')
    s.text(790, 142, 'π_θ(a | o)', 'serif-italic', 15, INK, 'middle')
    x0, y0, w, h = 900, 80, 150, 110
    rx = lambda r: x0 + r / 2 * w
    ry = lambda v: y0 + h / 2 - v * 34
    s.line(x0, y0 + h / 2, x0 + w, y0 + h / 2, stroke=RULE, width=1)
    s.path(polyline([(rx(r), ry(min(r, min(max(r, 0.8), 1.2)))) for r in [i / 40 for i in range(81)]]), stroke=GREEN, width=2.2)
    s.text(x0 + w / 2, y0 + h + 18, 'PPO\u2019s clipped update', 'sans', 12, MUTED, 'middle')
    s.line(856, 127, 894, 127, stroke=SOFT, width=1.2, arrow=True)
    s.rect(1080, 100, 140, 56, fill=OCHRE_T, stroke=OCHRE, width=1.3, r=8)
    s.text(1150, 122, 'centralized value', 'sans-bold', 13, OCHRE, 'middle')
    s.text(1150, 144, 'V(global state)', 'serif-italic', 15, INK, 'middle')
    s.line(1150, 160, 1150, 196, stroke=SOFT, width=1.2)
    s.text(1150, 214, 'guides every agent\u2019s', 'sans', 12, MUTED, 'middle')
    s.text(1150, 230, 'advantage in training', 'sans', 12, MUTED, 'middle')


SERIES = [('Q-learning', BLUE), ('DQN', BLUE), ('A3C', GREEN), ('TRPO', GREEN), ('PPO', GREEN), ('DDPG', OCHRE), ('TD3', OCHRE), ('SAC', OCHRE),
          ('IQL', SOFT), ('Ind. QL', INK), ('Nash QL', INK), ('MADDPG', INK), ('MAPPO', INK)]


def art_main(s):
    row1, row2 = SERIES[:7], SERIES[7:]
    xs1 = [688 + i * 84 for i in range(7)]
    xs2 = [688 + 6 * 84 - i * 84 for i in range(6)]
    y1, y2 = 96, 214
    pts = [(x, y1) for x in xs1] + [(x, y2) for x in xs2]
    d = polyline([pts[0], pts[6]]) + f' C{pts[6][0] + 46},{y1} {pts[6][0] + 46},{y2} {pts[7][0]},{y2}' + ' L' + f'{pts[-1][0]:.1f},{y2}'
    s.path(d, stroke=GRID, width=3)
    for (name, color), (x, y) in zip(SERIES, pts):
        s.circle(x, y, 11, fill='#fff', stroke=color, width=2.2)
        s.text(x, y + (-22 if y == y1 else 34), name, 'sans-bold', 12.5, color, 'middle')
    s.text(pts[0][0], y1 + 34, 'start here', 'sans', 11.5, MUTED, 'middle')
    legend = [('value-based', BLUE), ('policy gradient', GREEN), ('continuous control', OCHRE), ('offline', SOFT), ('multi-agent', INK)]
    x = 690
    for name, color in legend:
        s.circle(x + 5, 270, 5, fill=color, stroke=color)
        s.text(x + 15, 274, name, 'sans', 12, MUTED)
        x += 28 + measure(name, 'sans', 12)


BANNERS = {
    'rl-from-zero': ('RL From Zero', 'Reinforcement learning, built from scratch',
                     'Thirteen algorithms, each with clean PyTorch code, the math and a trained agent.',
                     ['PyTorch', 'Gymnasium', 'PettingZoo', 'W&B'], art_main, 'assets/rl-from-zero-banner.png'),
    'qlearning': ('Q-learning', 'Tabular Q-learning', 'Learn a table of action values, one experience at a time.',
                  ['FrozenLake-v1', 'discrete', 'tabular'], art_qlearning, 'Qlearning/assets/qlearning-banner.png'),
    'dqn': ('DQN', 'Deep Q-Network, with a Double DQN option', 'Replace the table with a network, and keep its targets steady.',
            ['MountainCar-v0', 'discrete', 'value-based'], art_dqn, 'deepQN/assets/dqn-banner.png'),
    'a3c': ('A3C', 'Asynchronous Advantage Actor-Critic', 'Learn the policy itself, judged by a critic, with parallel workers.',
            ['LunarLander-v3', 'discrete', 'actor-critic'], art_a3c, 'A3C/assets/a3c-banner.png'),
    'trpo': ('TRPO', 'Trust Region Policy Optimization', 'Improve the policy, but only within a trust region around the old one.',
             ['Acrobot-v1', 'discrete and continuous', 'on-policy'], art_trpo, 'TRPO/assets/trpo-banner.png'),
    'ppo': ('PPO', 'Proximal Policy Optimization', 'Keep each policy update small with a simple clipped objective.',
            ['CartPole-v1', 'discrete', 'on-policy'], art_ppo, 'PPO/assets/ppo-banner.png'),
    'ddpg': ('DDPG', 'Deep Deterministic Policy Gradient', 'A deterministic actor for continuous actions, steered by a critic.',
             ['LunarLanderContinuous-v3', 'continuous', 'off-policy'], art_ddpg, 'DDPG/assets/ddpg-banner.png'),
    'td3': ('TD3', 'Twin Delayed DDPG', 'Twin critics, delayed actor updates and smoothed targets.',
            ['MountainCarContinuous-v0', 'continuous', 'off-policy'], art_td3, 'TD3/assets/td3-banner.png'),
    'sac': ('SAC', 'Soft Actor-Critic', 'Maximize reward and entropy, so the policy keeps exploring.',
            ['Pendulum-v1', 'continuous', 'maximum entropy'], art_sac, 'SAC/assets/sac-banner.png'),
    'iql': ('IQL', 'Implicit Q-Learning', 'Learn from a fixed dataset without querying actions it never saw.',
            ['Pendulum-v1 dataset', 'continuous', 'offline'], art_iql, 'IQL/assets/iql-banner.png'),
    'independent-ql': ('Independent Q-learning', 'Multi-agent, one Q-table per agent', 'Each agent learns alone; the others are part of its world.',
                       ['LineWorld, 2 agents', 'discrete', 'multi-agent'], art_independent_ql, 'Independent-QL/assets/independent-ql-banner.png'),
    'nash-ql': ('Nash Q-learning', 'Multi-agent learning with game theory', 'Value joint actions and play the equilibrium of each stage game.',
                ['GridSoccer, 2 agents', 'discrete', 'zero-sum'], art_nash_ql, 'Nash-QL/assets/nash-ql-banner.png'),
    'maddpg': ('MADDPG', 'Multi-Agent DDPG', 'Centralized critics while training, independent actors when acting.',
               ['simple_spread_v3', 'continuous', 'multi-agent'], art_maddpg, 'MADDPG/assets/maddpg-banner.png'),
    'mappo': ('MAPPO', 'Multi-Agent PPO', 'PPO for teams: a shared policy and a centralized value function.',
              ['multiwalker_v9', 'continuous', 'multi-agent'], art_mappo, 'MAPPO/assets/mappo-banner.png'),
}


def banner(key):
    name, full, idea, chips, art, _ = BANNERS[key]
    s = Svg()
    s.add(f'<rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="18" fill="#ffffff" stroke="{RULE}" stroke-width="1.5"/>')
    s.add(f'<line x1="{ART[0] - 32}" y1="44" x2="{ART[0] - 32}" y2="{H - 44}" stroke="{GRID}" stroke-width="1.2"/>')
    s.text(TEXT_X, 70, 'RL FROM ZERO' if key != 'rl-from-zero' else 'OPEN-SOURCE REINFORCEMENT LEARNING', 'sans-bold', 14, BLUE, extra=' letter-spacing="2.4"')
    size = 62
    while measure(name, 'serif-bold', size) > TEXT_W and size > 36:
        size -= 2
    s.text(TEXT_X, 136, name, 'serif-bold', size, INK)
    fsize = 23
    while measure(full, 'sans-bold', fsize) > TEXT_W and fsize > 16:
        fsize -= 1
    s.text(TEXT_X, 174, full, 'sans-bold', fsize, '#2a3846')
    lines = wrap(idea, 'sans', 17, TEXT_W)
    assert len(lines) <= 2, (key, lines)
    for i, line in enumerate(lines):
        s.text(TEXT_X, 206 + i * 23, line, 'sans', 17, MUTED)
    x, y = TEXT_X, 256 if len(lines) == 1 else 268
    for chip in chips:
        w = measure(chip, 'sans', 13) + 22
        assert x + w <= TEXT_X + TEXT_W, (key, chip)
        s.rect(x, y - 17, w, 25, fill='#f5f7fa', stroke=RULE, width=1, r=12.5)
        s.text(x + 11, y, chip, 'sans', 13, '#414d5a')
        x += w + 8
    s.add('<g clip-path="url(#art-clip)">')
    art(s)
    s.add('</g>')
    markers = ''.join(f'<marker id="arrow-{c.strip("#")}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="{c}"/></marker>'
                      for c in (INK, BLUE, GREEN, OCHRE, SOFT, MUTED))
    title = f'{name}: {full}'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{title}">'
            f'<title>{title}</title><defs>{markers}<clipPath id="art-clip"><rect x="{ART[0] - 24}" y="22" width="{W - ART[0] - 2}" height="{H - 44}"/></clipPath></defs>' + ''.join(s.parts) + '</svg>\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=pathlib.Path, help='write SVG and PNG copies here for review')
    p.add_argument('--repo', type=pathlib.Path, help='repository root: write each PNG to its README path')
    p.add_argument('--only', default='')
    a = p.parse_args()
    if not (a.out or a.repo):
        p.error('give --out, --repo or both')
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    keys = [k for k in BANNERS if not a.only or k in a.only.split(',')]
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': W, 'height': H}, device_scale_factor=2)
        for key in keys:
            svg = banner(key)
            page.set_content(f'<html><body style="margin:0;background:transparent">{svg}</body></html>')
            png = page.locator('svg').screenshot(omit_background=True)
            if a.out:
                (a.out / f'{key}.svg').write_text(svg)
                (a.out / f'{key}.png').write_bytes(png)
            if a.repo:
                (a.repo / BANNERS[key][5]).write_bytes(png)
            print(f'{key}: {BANNERS[key][5]}')
        browser.close()


if __name__ == '__main__':
    main()
