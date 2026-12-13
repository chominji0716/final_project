"""Tiny SVG chart writer (standard library only) for the experiment figures.

Supports scatter / line series and bar charts with axes, ticks, units and a legend.
"""
import html
import math

WIDTH, HEIGHT = 760, 470
MARGIN = {"l": 78, "r": 24, "t": 54, "b": 66}
PALETTE = ["#2f6fb2", "#d1495b", "#3a9d6a", "#e09f3e", "#7b5ea7", "#555555"]
FONT = "font-family='Malgun Gothic, Apple SD Gothic Neo, sans-serif'"


def _nice_ticks(lo, hi, n=6):
    if hi == lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 10))
        t += step
    return ticks


def _text_width(text, size=12.5):
    """Rough rendered width: Hangul/CJK glyphs are about twice as wide as Latin ones."""
    return sum(size * (0.95 if ord(ch) > 0x2E80 else 0.55) for ch in text)


def _fmt(v):
    return f"{v:g}" if abs(v) < 1e5 else f"{v:.2e}"


class Chart:
    def __init__(self, title, xlabel, ylabel, xlim=None, ylim=None, logx=False, legend="tl"):
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.legend = legend          # t/m/b + l/r: where the legend sits inside the plot
        self.xlim, self.ylim, self.logx = xlim, ylim, logx
        self.series = []        # (kind, xs, ys, label, color, extra)
        self.notes = []

    def scatter(self, xs, ys, label, color=None, size=4):
        self.series.append(("scatter", list(xs), list(ys), label, color, size))

    def line(self, xs, ys, label, color=None, dash=None, width=2.2, markers=False):
        self.series.append(("line", list(xs), list(ys), label, color, (dash, width, markers)))

    def hline(self, y, label, color="#888", dash="6 4"):
        self.series.append(("hline", [], [y], label, color, dash))

    def note(self, text):
        self.notes.append(text)

    # ------------------------------------------------------------------
    def _limits(self):
        xs = [x for s in self.series for x in s[1]]
        ys = [y for s in self.series for y in s[2]]
        xlim = self.xlim or (min(xs), max(xs))
        ylim = self.ylim or (min(ys), max(ys))
        return xlim, ylim

    def save(self, path):
        (x0, x1), (y0, y1) = self._limits()
        fx = (lambda v: math.log10(v)) if self.logx else (lambda v: v)
        xticks = ([10 ** e for e in range(math.floor(fx(x0)), math.ceil(fx(x1)) + 1)]
                  if self.logx else _nice_ticks(x0, x1))
        yticks = _nice_ticks(y0, y1)
        if not self.logx:
            x0, x1 = min(x0, xticks[0]), max(x1, xticks[-1])
        y0, y1 = min(y0, yticks[0]), max(y1, yticks[-1])
        pw = WIDTH - MARGIN["l"] - MARGIN["r"]
        ph = HEIGHT - MARGIN["t"] - MARGIN["b"]
        X = lambda v: MARGIN["l"] + (fx(v) - fx(x0)) / (fx(x1) - fx(x0)) * pw
        Y = lambda v: MARGIN["t"] + ph - (v - y0) / (y1 - y0) * ph
        out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{WIDTH}' height='{HEIGHT}' viewBox='0 0 {WIDTH} {HEIGHT}' {FONT}>",
               f"<rect width='{WIDTH}' height='{HEIGHT}' fill='white'/>",
               f"<text x='{WIDTH / 2}' y='28' font-size='17' text-anchor='middle' font-weight='bold'>{html.escape(self.title)}</text>"]
        for t in yticks:
            if y0 <= t <= y1:
                out.append(f"<line x1='{MARGIN['l']}' x2='{MARGIN['l'] + pw}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='#e6e6e6'/>")
                out.append(f"<text x='{MARGIN['l'] - 8}' y='{Y(t) + 4:.1f}' font-size='12' text-anchor='end'>{_fmt(t)}</text>")
        for t in xticks:
            if x0 <= t <= x1:
                out.append(f"<line y1='{MARGIN['t']}' y2='{MARGIN['t'] + ph}' x1='{X(t):.1f}' x2='{X(t):.1f}' stroke='#f0f0f0'/>")
                out.append(f"<text x='{X(t):.1f}' y='{MARGIN['t'] + ph + 18}' font-size='12' text-anchor='middle'>{_fmt(t)}</text>")
        out.append(f"<rect x='{MARGIN['l']}' y='{MARGIN['t']}' width='{pw}' height='{ph}' fill='none' stroke='#333'/>")
        out.append(f"<text x='{MARGIN['l'] + pw / 2}' y='{HEIGHT - 18}' font-size='14' text-anchor='middle'>{html.escape(self.xlabel)}</text>")
        out.append(f"<text transform='translate(20,{MARGIN['t'] + ph / 2}) rotate(-90)' font-size='14' text-anchor='middle'>{html.escape(self.ylabel)}</text>")
        legend = []
        for i, (kind, xs, ys, label, color, extra) in enumerate(self.series):
            color = color or PALETTE[i % len(PALETTE)]
            if kind == "scatter":
                for x, y in zip(xs, ys):
                    out.append(f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='{extra}' fill='{color}' fill-opacity='.75'/>")
            elif kind == "line":
                dash, width, markers = extra
                pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
                d = f" stroke-dasharray='{dash}'" if dash else ""
                out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='{width}'{d}/>")
                if markers:
                    out += [f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='3.5' fill='{color}'/>" for x, y in zip(xs, ys)]
            elif kind == "hline":
                out.append(f"<line x1='{MARGIN['l']}' x2='{MARGIN['l'] + pw}' y1='{Y(ys[0]):.1f}' y2='{Y(ys[0]):.1f}' "
                           f"stroke='{color}' stroke-dasharray='{extra}' stroke-width='1.5'/>")
            legend.append((label, color, kind))
        box_w = 30 + max(_text_width(l) for l, _, _ in legend)
        lx = MARGIN["l"] + 12 if self.legend[1] == "l" else MARGIN["l"] + pw - box_w
        ly = {"t": MARGIN["t"] + 14, "m": MARGIN["t"] + ph / 2 - 19 * len(legend) / 2 + 10,
              "b": MARGIN["t"] + ph - 19 * len(legend) + 4}[self.legend[0]]
        out.append(f"<rect x='{lx - 6}' y='{ly - 16}' width='{box_w + 4}' height='{19 * len(legend) + 6}' fill='white' fill-opacity='.85'/>")
        for j, (label, color, kind) in enumerate(legend):
            yy = ly + j * 19
            if kind == "scatter":
                out.append(f"<circle cx='{lx + 8}' cy='{yy - 4}' r='4.5' fill='{color}'/>")
            else:
                out.append(f"<line x1='{lx}' x2='{lx + 18}' y1='{yy - 4}' y2='{yy - 4}' stroke='{color}' stroke-width='2.5'/>")
            out.append(f"<text x='{lx + 26}' y='{yy}' font-size='12.5'>{html.escape(label)}</text>")
        if self.notes:   # subtitle line under the title
            out.append(f"<text x='{WIDTH / 2}' y='46' font-size='12.5' text-anchor='middle' fill='#444'>{html.escape(' · '.join(self.notes))}</text>")
        out.append("</svg>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))


def bar_chart(path, title, categories, groups, ylabel, ylim=None, colors=None):
    """groups: list of (label, values) — one bar per category per group."""
    vals = [v for _, vs in groups for v in vs]
    y0, y1 = ylim or (0, max(vals) * 1.15)
    yticks = _nice_ticks(y0, y1)
    y1 = max(y1, yticks[-1])
    pw = WIDTH - MARGIN["l"] - MARGIN["r"]
    ph = HEIGHT - MARGIN["t"] - MARGIN["b"]
    Y = lambda v: MARGIN["t"] + ph - (v - y0) / (y1 - y0) * ph
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{WIDTH}' height='{HEIGHT}' viewBox='0 0 {WIDTH} {HEIGHT}' {FONT}>",
           f"<rect width='{WIDTH}' height='{HEIGHT}' fill='white'/>",
           f"<text x='{WIDTH / 2}' y='28' font-size='17' text-anchor='middle' font-weight='bold'>{html.escape(title)}</text>"]
    for t in yticks:
        out.append(f"<line x1='{MARGIN['l']}' x2='{MARGIN['l'] + pw}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='#e6e6e6'/>")
        out.append(f"<text x='{MARGIN['l'] - 8}' y='{Y(t) + 4:.1f}' font-size='12' text-anchor='end'>{_fmt(t)}</text>")
    slot = pw / len(categories)
    bw = slot * 0.75 / len(groups)
    for gi, (label, values) in enumerate(groups):
        color = (colors or PALETTE)[gi % len(colors or PALETTE)]
        for ci, v in enumerate(values):
            x = MARGIN["l"] + ci * slot + slot * 0.125 + gi * bw
            out.append(f"<rect x='{x:.1f}' y='{Y(v):.1f}' width='{bw - 2:.1f}' height='{Y(y0) - Y(v):.1f}' fill='{color}'/>")
            out.append(f"<text x='{x + bw / 2 - 1:.1f}' y='{Y(v) - 5:.1f}' font-size='11.5' text-anchor='middle'>{_fmt(round(v, 3))}</text>")
        ly = MARGIN["t"] + 14 + gi * 19
        out.append(f"<rect x='{MARGIN['l'] + 12}' y='{ly - 10}' width='14' height='10' fill='{color}'/>")
        out.append(f"<text x='{MARGIN['l'] + 32}' y='{ly}' font-size='12.5'>{html.escape(label)}</text>")
    for ci, c in enumerate(categories):
        out.append(f"<text x='{MARGIN['l'] + ci * slot + slot / 2:.1f}' y='{MARGIN['t'] + ph + 18}' font-size='12.5' text-anchor='middle'>{html.escape(c)}</text>")
    out.append(f"<rect x='{MARGIN['l']}' y='{MARGIN['t']}' width='{pw}' height='{ph}' fill='none' stroke='#333'/>")
    out.append(f"<text transform='translate(20,{MARGIN['t'] + ph / 2}) rotate(-90)' font-size='14' text-anchor='middle'>{html.escape(ylabel)}</text>")
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
