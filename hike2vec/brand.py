"""The hike2vec identity: the logo, the bracket mark, and four spot illustrations.

The logo is the bracket mark (a football between vector brackets) followed by the wordmark "hike2vec" set in
JetBrains Mono ExtraBold, with a leather-brown 2. It is hoop2vec's logo with the ball swapped. Both halves are SVG
paths (the letters are the font's own outlines), so the logo is identical everywhere, needs no web font, and never
shifts while fonts load. The mark also stands alone (favicon, app icons, loading state, home hero). Spot art: Seam
Vector (ratings: the ball's seam runs on into an arrow), Play Call (the matchup model: O's, X's and routes), Pass Arc
(forecasts: a pass toward the goalposts) and Style Ball (team identities scattered in a football-shaped space).

Inline SVGs carry no colors of their own: classes map to theme tokens in style.css (``.art .f-ink`` etc.), so every
mark follows the light/dark theme. The ball's gradient is defined once per page, inside the logo, and every mark on
the page points at it. The favicon and the PNG icons, which can't read the page's CSS, carry their own colors.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

# Light-theme brand colors. style.css holds the same values as tokens (--text, --brand, --ball-hi, --ball-lo) along
# with their dark-theme versions; these are for the favicon, icons and share images, which can't read it.
INK, BG, BRAND, BALL_HI, BALL_LO = "#0b0b0b", "#f6f6f4", "#8c4621", "#bd6e37", "#7e3208"
FONT = Path(__file__).resolve().parent / "fonts" / "JetBrainsMono-ExtraBold.ttf"    # the wordmark, for share images

# Default (light theme) colors written onto each shape, so the art renders correctly even before or without
# style.css. The theme classes in style.css override these attributes.
DEFAULTS = {"f-ink": ("fill", INK), "s-ink": ("stroke", INK), "f-ball": ("fill", BRAND), "s-ball": ("stroke", BRAND),
            "f-brand": ("fill", BRAND), "f-cut": ("fill", BG), "s-cut": ("stroke", BG), "f-lace": ("fill", BG),
            "s-lace": ("stroke", BG), "f-blue": ("fill", "#2a78d6"), "s-blue": ("stroke", "#2a78d6"),
            "f-soft": ("fill", "#fde3d7")}


def _paint(svg: str) -> str:
    def one(m):
        attrs = "".join(f' {a}="{v}"' for c in m.group(1).split() if c in DEFAULTS
                        for a, v in [DEFAULTS[c]] if f" {a}=" not in m.group(2))
        return f'class="{m.group(1)}"{attrs}{m.group(2)}'
    return re.sub(r'class="([^"]*)"([^>]*)', lambda m: one(m) if not m.group(1).startswith("art") else m.group(0), svg)


def _r(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _n(x: float) -> str:
    """Two decimals, trimmed: precise enough for the mark at any size it's drawn."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _xy(p) -> str:
    return f"{_n(p[0])} {_n(p[1])}"


# ------------------------------------------------------------------ the mark: ⟨football⟩
# Drawn on a grid 100 units tall, centred on (0, 0). Each bracket is a solid chevron with flat, level ends. Its arms
# run 0.732 across for every unit down and are 18.6 units thick measured across. Corners are rounded by how much they
# turn: the outer corners of the ends generously, the outer point a little, the inner corners barely. The brackets
# are the same as hoop2vec's, set 3.5 units further apart for the longer ball.
SLOPE, ARM = 0.732, 18.6
OUTER = 91.2                                   # centre to the outer point, before rounding
RADII = (5.0, 0.8, 1.2, 0.8, 5.0, 2.0)          # end (outer, inner), inner point, end (inner, outer), outer point


def _corners(pts, radii):
    """Round each corner of a polygon. Per corner: (tangent point in, tangent point out, arc centre, radius, sweep)."""
    out = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        u = [(q[0] - p[0], q[1] - p[1]) for q in (pts[i - 1], pts[(i + 1) % len(pts)])]
        u = [(x / math.hypot(x, y), y / math.hypot(x, y)) for x, y in u]
        half = math.acos(max(-1.0, min(1.0, u[0][0] * u[1][0] + u[0][1] * u[1][1]))) / 2
        t, c = r / math.tan(half), r / math.sin(half)          # corner to tangent points; corner to arc centre
        bx, by = u[0][0] + u[1][0], u[0][1] + u[1][1]
        b = math.hypot(bx, by)
        out.append(((p[0] + u[0][0] * t, p[1] + u[0][1] * t), (p[0] + u[1][0] * t, p[1] + u[1][1] * t),
                    (p[0] + bx / b * c, p[1] + by / b * c), r, int(u[0][1] * u[1][0] - u[0][0] * u[1][1] > 0)))
    return out


def _chevron(side: int):
    """⟨ (side -1) or ⟩ (side 1), as rounded corners."""
    s = SLOPE * 50
    pts = [(-OUTER + s, -50), (-OUTER + ARM + s, -50), (-OUTER + ARM, 0), (-OUTER + ARM + s, 50), (-OUTER + s, 50),
           (-OUTER, 0)]
    return _corners([(-x, y) for x, y in pts] if side > 0 else pts, RADII)


def _round_path(cs) -> str:
    return ("M" + _xy(cs[-1][1]) + "".join(f"L{_xy(t1)}A{_n(r)} {_n(r)} 0 0 {sw} {_xy(t2)}" for t1, t2, _, r, sw in cs)
            + "Z")


def _round_points(cs, n: int = 12) -> list:
    """The same outline as points, for Pillow."""
    pts = []
    for t1, t2, c, r, _ in cs:
        a0, a1 = math.atan2(t1[1] - c[1], t1[0] - c[0]), math.atan2(t2[1] - c[1], t2[0] - c[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi                    # the short way round
        pts += [(c[0] + r * math.cos(a0 + da * k / n), c[1] + r * math.sin(a0 + da * k / n)) for k in range(n + 1)]
    return pts


_LEFT, _RIGHT = _chevron(-1), _chevron(1)
BRACKETS = _round_path(_LEFT) + _round_path(_RIGHT)
HALF_W = RADII[5] - _LEFT[5][2][0]              # the rounded outer point: the mark is 2 x HALF_W wide, 100 tall
MARK_VIEWBOX = f"{_n(-HALF_W)} -50 {_n(2 * HALF_W)} 100"

# The football: two cubic curves meeting in points at each end, 109.6 long and 69.6 tall. Its stripes and laces are
# cut in the background color (light: the page; dark: cream, like a real ball's). Each stripe is a straight band that
# stops 3.4 units short of the edge, so its ends follow the ball's curve. The laces are a bar crossed by four stitches.
FB_A, FB_K, FB_H = 54.8, 28.0, 46.4            # half-length; control points' inset from the tips and height
_FB_TOP = ((-FB_A, 0), (-FB_A + FB_K, -FB_H), (FB_A - FB_K, -FB_H), (FB_A, 0))
STRIPE, STRIPE_INSET = (29.5, 37.1), 3.4         # each stripe's inner and outer x
LACE_W, STITCH_W = 5.0, 4.4
LACE = ((-19.6, 0), (19.6, 0))
STITCHES = tuple(((x, -7.9), (x, 7.9)) for x in (-16.85, -5.6, 5.6, 16.85))


def _cubic(P, n: int = 64) -> list:
    return [tuple((1 - t) ** 3 * P[0][i] + 3 * (1 - t) ** 2 * t * P[1][i] + 3 * (1 - t) * t * t * P[2][i]
                  + t ** 3 * P[3][i] for i in range(2)) for t in (k / n for k in range(n + 1))]


def _football():
    """The outline (SVG path data and points), and the stripes as polygons."""
    (x0, _), (x1, y1), (x2, y2), (x3, _) = _FB_TOP
    d = (f"M{_n(x0)} 0C{_xy((x1, y1))} {_xy((x2, y2))} {_n(x3)} 0"
         f"C{_xy((x2, -y2))} {_xy((x1, -y1))} {_n(x0)} 0Z")
    edge = _cubic(_FB_TOP, 96)
    outline = edge + [(x, -y) for x, y in reversed(edge)][1:-1]
    top = _cubic(_FB_TOP, 2000)
    inset = []                                  # the top edge moved STRIPE_INSET toward the middle
    for (ax, ay), (bx, by) in zip(top, top[2:]):
        l = math.hypot(bx - ax, by - ay)
        nx, ny = (by - ay) / l, -(bx - ax) / l
        if ny < 0:
            nx, ny = -nx, -ny
        inset.append(((ax + bx) / 2 + nx * STRIPE_INSET, (ay + by) / 2 + ny * STRIPE_INSET))
    y_at = lambda x: min(inset, key=lambda p: abs(p[0] - x))[1]  # noqa: E731
    stripes = []
    for s in (-1, 1):
        xi, xo = s * STRIPE[0], s * STRIPE[1]
        yi, yo = y_at(xi), y_at(xo)
        stripes.append([(xo, yo), (xi, yi), (xi, -yi), (xo, -yo)])
    return d, outline, stripes


FOOTBALL, _FB_POINTS, _STRIPES = _football()
STRIPES = "".join("M" + "L".join(_xy(p) for p in poly) + "Z" for poly in _STRIPES)
LACES = f"M{_xy(LACE[0])}H{_n(LACE[1][0])}"
STITCH = "".join(f"M{_xy(a)}V{_n(b[1])}" for a, b in STITCHES)
BALL_GRADIENT = ('<linearGradient id="h2v-ball" x1="0" y1="0" x2="0" y2="1">'
                 f'<stop class="ball-hi" offset="0" stop-color="{BALL_HI}"/>'
                 f'<stop class="ball-lo" offset="1" stop-color="{BALL_LO}"/></linearGradient>')


def _mark_shapes() -> str:
    return (f'<path class="f-ink" d="{BRACKETS}"/>'
            f'<path class="f-orb" d="{FOOTBALL}" fill="url(#h2v-ball) {BRAND}"/>'
            f'<path class="f-lace" d="{STRIPES}"/>'
            f'<path class="s-lace" d="{LACES}" fill="none" stroke-width="{_n(LACE_W)}" stroke-linecap="round"/>'
            f'<path class="s-lace" d="{STITCH}" fill="none" stroke-width="{_n(STITCH_W)}" stroke-linecap="round"/>')


def mark(cls: str = "brand-mark") -> str:
    """The bracket mark alone, for inline use. Its ball uses the gradient defined in the page's logo."""
    return _paint(f'<svg class="art {cls}" viewBox="{MARK_VIEWBOX}" width="{_n(0.24 * 2 * HALF_W)}" height="24" '
                  f'aria-hidden="true">{_mark_shapes()}</svg>')


# ------------------------------------------------------------------ the logo: ⟨football⟩ hike2vec
# Laid out in font units (1,000 to the em). The mark is 1.13 em tall and centred on the cap height (730), 0.24 em
# before the first letter. Letters advance 0.6 em less 0.028 em of tracking.
WORD = "hike2vec"
EM, MARK_EM, CAP_MID, GAP, ADVANCE, LAST_INK = 1000, 1130, 365, 240, 572, 552
# JetBrains Mono ExtraBold 2.304 (SIL OFL, fonts/OFL.txt): outlines in font units, y down, origin on the baseline.
GLYPHS = {
    "h": "M66 0V-730H216V-550L211-451Q224-501 263.5-530.5Q303-560 359-560Q439-560 487.5-504Q536-448 536-355V0H386V-340Q386-383 363.5-406.5Q341-430 301-430Q261-430 238.5-406.5Q216-383 216-340V0Z",
    "i": "M70 0V-135H252V-415H90V-550H402V-135H560V0ZM320-637Q279-637 254.5-658Q230-679 230-715Q230-751 254.5-772Q279-793 320-793Q361-793 385.5-772Q410-751 410-715Q410-679 385.5-658Q361-637 320-637Z",
    "k": "M71 0V-730H221V-342H297L412-550H577L424-281L580 0H412L296-216H221V0Z",
    "e": "M301 10Q228 10 173.5-17.5Q119-45 89.5-94.5Q60-144 60-210V-340Q60-406 89.5-455.5Q119-505 173.5-532.5Q228-560 301-560Q374-560 427.5-532.5Q481-505 510.5-455.5Q540-406 540-340V-238H203V-210Q203-158 227.5-134Q252-110 301-110Q333-110 357-120Q381-130 385-150H532Q516-78 453-34Q390 10 301 10ZM203-340V-327L397-329V-342Q397-393 373.5-421Q350-449 301-449Q252-449 227.5-420Q203-391 203-340Z",
    "2": "M65 0V-134L342-409Q384-451 384-510Q384-551 359.5-578Q335-605 295-605Q254-605 228.5-577Q203-549 203-505H53Q53-575 84.5-627.5Q116-680 171.5-710Q227-740 300-740Q371-740 424-712.5Q477-685 507-635.5Q537-586 537-521Q537-463 512-408.5Q487-354 431-301L257-135H545V0Z",
    "v": "M207 0L24-550H179L275-241Q284-213 291.5-183Q299-153 301-127Q303-153 310-183Q317-213 325-240L419-550H576L395 0Z",
    "c": "M309 10Q236 10 181-17.5Q126-45 96-94.5Q66-144 66-210V-340Q66-407 96-456Q126-505 181-532.5Q236-560 309-560Q418-560 483-505Q548-450 552-355H406Q403-390 376.5-410Q350-430 309-430Q264-430 240-407Q216-384 216-340V-210Q216-167 240-143.5Q264-120 309-120Q350-120 376.5-139.5Q403-159 406-195H552Q548-100 483-45Q418 10 309 10Z",
}


def _shift(d: str, dx: float) -> str:
    """Move absolute path data (M L H V Q Z) right by dx."""
    out, cmd, i = [], "", 0
    for tok in re.findall(r"[A-Za-z]|-?[\d.]+", d):
        if tok.isalpha():
            cmd, i = tok, 0
            out.append(tok)
            continue
        v = float(tok)
        if cmd == "H" or (cmd != "V" and i % 2 == 0):
            v += dx
        s = _n(v)
        out.append(("" if out[-1].isalpha() or s.startswith("-") else " ") + s)
        i += 1
    return "".join(out)


MARK_SCALE = MARK_EM / 100                     # mark units -> font units
TEXT_X = round(2 * HALF_W * MARK_SCALE + GAP)  # the first letter's origin (whole units keep the paths short)
LOGO_W = TEXT_X + (len(WORD) - 1) * ADVANCE + LAST_INK
_INK_WORD = "".join(_shift(GLYPHS[c], TEXT_X + i * ADVANCE) for i, c in enumerate(WORD) if c != "2")
_TWO = _shift(GLYPHS["2"], TEXT_X + WORD.index("2") * ADVANCE)


def logo(height: int = 26) -> str:
    """The logo for the top bar: mark and wordmark in one SVG, sized by its height. It also carries the page's one
    copy of the ball gradient."""
    top = -CAP_MID - MARK_EM / 2
    return _paint(f'<svg class="art brand-logo" viewBox="0 {_n(top)} {_n(LOGO_W)} {MARK_EM}" '
                  f'width="{_n(height * LOGO_W / MARK_EM)}" height="{height}" aria-hidden="true">'
                  f'<defs>{BALL_GRADIENT}</defs>'
                  f'<g transform="translate({_n(HALF_W * MARK_SCALE)} {-CAP_MID}) scale({_n(MARK_SCALE)})">'
                  f'{_mark_shapes()}</g>'
                  f'<path class="f-ink" d="{_INK_WORD}"/><path class="f-brand" d="{_TWO}"/></svg>')


def favicon() -> str:
    """SVG favicon as a data URI: the mark on a square canvas, stripes and laces cut out with a mask so any tab
    color shows through, brackets dark on light browsers and light on dark ones."""
    s = HALF_W + 1
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='{_n(-s)} {_n(-s)} {_n(2 * s)} {_n(2 * s)}'>"
           f"<style>.k{{fill:{INK}}}@media (prefers-color-scheme:dark){{.k{{fill:#f0efec}}}}</style>"
           f"<defs><linearGradient id='g' x1='0' y1='0' x2='0' y2='1'><stop stop-color='{BALL_HI}'/>"
           f"<stop offset='1' stop-color='{BALL_LO}'/></linearGradient>"
           f"<mask id='m'><path d='{FOOTBALL}' fill='#fff'/><path d='{STRIPES}'/>"
           f"<path d='{LACES}' stroke='#000' stroke-width='{_n(LACE_W + .6)}' stroke-linecap='round'/>"
           f"<path d='{STITCH}' stroke='#000' stroke-width='{_n(STITCH_W + .6)}' stroke-linecap='round'/></mask></defs>"
           f"<path class='k' d='{BRACKETS}'/><path d='{FOOTBALL}' fill='url(#g)' mask='url(#m)'/></svg>")
    return "data:image/svg+xml," + svg.replace("#", "%23")


def _fb(cx: float, cy: float, w: float, cls: str = "f-ball", laces: str = "s-cut", lw: float = 1.6) -> str:
    """A small horizontal football centered at (cx, cy), w wide."""
    h = w * 0.36
    x0, x1 = cx - w / 2, cx + w / 2
    k = w * 0.17
    out = (f'<path class="{cls}" d="M{_r(x0)} {_r(cy)}C{_r(x0 + k)} {_r(cy - h)} {_r(x1 - k)} {_r(cy - h)} {_r(x1)} {_r(cy)}'
           f'C{_r(x1 - k)} {_r(cy + h)} {_r(x0 + k)} {_r(cy + h)} {_r(x0)} {_r(cy)}Z"/>')
    if laces:
        s = w * 0.11
        out += (f'<path class="{laces}" d="M{_r(cx - 2.2 * s)} {_r(cy)}H{_r(cx + 2.2 * s)}'
                + "".join(f'M{_r(cx + d * s)} {_r(cy - s)}V{_r(cy + s)}' for d in (-1.5, -0.5, 0.5, 1.5))
                + f'" fill="none" stroke-width="{lw}" stroke-linecap="round"/>')
    return out


# ------------------------------------------------------------------ spot illustrations (120 x 120)
def _vector() -> str:
    """Ratings: a football whose seam runs on into a vector arrow."""
    return ('<path class="f-ball" d="M8 60C21 31 75 31 88 60C75 89 21 89 8 60Z"/>'
            '<path class="s-cut" d="M30 50V70M38 50V70M46 50V70M54 50V70" fill="none" stroke-width="4" stroke-linecap="round"/>'
            '<path class="s-cut" d="M20 43Q26 60 20 77M76 43Q70 60 76 77" fill="none" stroke-width="3"/>'
            '<path class="s-ink" d="M24 60H104" stroke-width="5" stroke-linecap="round"/>'
            '<path class="f-ink s-ink" d="M99 49L113 60L99 71Z" stroke-width="3" stroke-linejoin="round"/>')


def _head(tip, frm, cls: str, size: float = 9.0) -> str:
    """A filled arrowhead at ``tip``, pointing away from ``frm``."""
    dx, dy = tip[0] - frm[0], tip[1] - frm[1]
    n = math.hypot(dx, dy) or 1
    ux, uy = dx / n, dy / n
    bx, by = tip[0] - ux * size, tip[1] - uy * size
    px, py = -uy * size * 0.55, ux * size * 0.55
    return (f'<path class="{cls}" d="M{_r(tip[0])} {_r(tip[1])}L{_r(bx + px)} {_r(by + py)}L{_r(bx - px)} {_r(by - py)}Z"/>')


def _neural() -> str:
    """The matchup model as a play call: O's on the line, routes with arrowheads, X's for the defense."""
    out = '<path class="s-ink" d="M8 84H112" stroke-width="2" stroke-dasharray="4 4" opacity=".55"/>'
    # routes: a post on the left, a go up the middle, a curling slant on the right (the brand-colored one)
    out += '<path class="s-ink" d="M26 84V50L42 32" fill="none" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>'
    out += _head((46, 27.5), (42, 32), "f-ink", 10)
    out += '<path class="s-ink" d="M60 82V30" fill="none" stroke-width="4.5" stroke-linecap="round"/>'
    out += _head((60, 22), (60, 30), "f-ink", 10)
    out += '<path class="s-ball" d="M94 84Q94 52 76 42" fill="none" stroke-width="4.5" stroke-linecap="round"/>'
    out += _head((71, 39.5), (76, 42), "f-ball", 11)
    # the offense: O's on the line of scrimmage
    out += "".join(f'<circle class="f-cut s-ink" cx="{x}" cy="96" r="8" stroke-width="4"/>' for x in (26, 60, 94))
    # the defense: X's
    for x, y in ((40, 58), (82, 62)):
        out += f'<path class="s-blue" d="M{x - 6} {y - 6}L{x + 6} {y + 6}M{x + 6} {y - 6}L{x - 6} {y + 6}" stroke-width="4.5" stroke-linecap="round"/>'
    return out


def _arc() -> str:
    """Forecasts: a pass dotted along its arc toward the goalposts."""
    p0, p1, p2 = 98, 14, 46
    qa = 2 * (p2 - 2 * p1 + p0)
    qb = p2 - p0 - qa
    pts = [(10 + 70 * t, qa * t * t + qb * t + p0) for t in (k / 2000 * 0.86 for k in range(2001))]
    cum = [0.0]
    for p, q in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    dots, n = "", 8
    for i in range(n):
        target = cum[-1] * i / (n - 1)
        x, y = pts[min(range(len(cum)), key=lambda j: abs(cum[j] - target))]
        f = i / (n - 1)
        dots += f'<circle class="f-ink" cx="{_r(x)}" cy="{_r(y)}" r="{1.9 + 1.9 * f:.2f}" opacity="{0.45 + 0.55 * f:.2f}"/>'
    return (dots + '<path class="s-ink" d="M98 106V72M84 72H112M84 72V28M112 72V28" stroke-width="5" stroke-linecap="round" fill="none"/>'
            + _fb(68, 40, 24, lw=1.6))


def _latent() -> str:
    """Team styles: teams scattered in a football-shaped style space."""
    pts = [(36, 52, 3.4), (52, 44, 2.6), (74, 48, 3.4), (84, 64, 2.6), (62, 74, 3.4), (40, 70, 2.6), (68, 60, 2.2)]
    return ('<path class="f-soft s-ink" d="M8 60C21 26 99 26 112 60C99 94 21 94 8 60Z" stroke-width="2.5"/>'
            '<path class="s-ink" d="M8 60H112M60 34V86M30 40Q37 60 30 80M90 40Q83 60 90 80" fill="none" stroke-width="2" opacity=".7"/>'
            + "".join(f'<circle class="f-blue" cx="{x}" cy="{y}" r="{r}"/>' for x, y, r in pts)
            + '<circle class="f-ball s-cut" cx="60" cy="60" r="7" stroke-width="2.5"/>')


ART = {"vector": _vector, "neural": _neural, "arc": _arc, "latent": _latent}


def art(name: str, cls: str = "spot") -> str:
    return _paint(f'<svg class="art {cls}" viewBox="0 0 120 120" width="40" height="40" aria-hidden="true">{ART[name]()}</svg>')


def templates() -> str:
    return "".join(f'<template id="art-{k}">{art(k)}</template>' for k in ART) + f'<template id="art-mark">{mark("spot")}</template>'


# ------------------------------------------------------------------ raster (share images, PNG icons)
def _gradient(size, y0: float, y1: float, hi: str, lo: str):
    """An RGBA image the size of the layer, fading from hi at y0 to lo at y1 (like the SVG's linearGradient)."""
    from PIL import Image
    col = Image.new("L", (1, size[1]))
    col.putdata([max(0, min(255, round(255 * (y + 0.5 - y0) / (y1 - y0)))) for y in range(size[1])])
    return Image.composite(Image.new("RGBA", size, lo), Image.new("RGBA", size, hi), col.resize(size))


def draw_mark(img, x: float, y: float, height: float, ink: str = INK, hi: str = BALL_HI, lo: str = BALL_LO,
              cut: str | None = None) -> int:
    """Draw the mark with Pillow, its top-left at (x, y), ``height`` pixels tall (width = height x 2 x HALF_W / 100).
    Drawn at 4x and scaled down. ``cut`` is the stripes' and laces' color (default: transparent cutouts). Returns
    the width."""
    from PIL import Image, ImageChops, ImageDraw
    k = 4 * height / 100
    W, H = math.ceil(2 * HALF_W * k), math.ceil(100 * k)
    tx = lambda p: ((p[0] + HALF_W) * k, (p[1] + 50) * k)  # noqa: E731  grid -> layer pixels
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for cs in (_LEFT, _RIGHT):
        d.polygon([tx(p) for p in _round_points(cs)], fill=ink)
    ball = Image.new("L", (W, H), 0)
    ImageDraw.Draw(ball).polygon([tx(p) for p in _FB_POINTS], fill=255)
    marks = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(marks)
    for poly in _STRIPES:
        md.polygon([tx(p) for p in poly], fill=255)
    for (a, b), w in [(LACE, LACE_W)] + [(s, STITCH_W) for s in STITCHES]:
        (ax, ay), (bx, by), r = tx(a), tx(b), w * k / 2
        md.line([(ax, ay), (bx, by)], fill=255, width=round(w * k))
        for cx, cy in ((ax, ay), (bx, by)):
            md.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    cy = tx((0, 0))[1]
    layer.paste(_gradient((W, H), cy - FB_H * 0.75 * k, cy + FB_H * 0.75 * k, hi, lo), (0, 0),
                ImageChops.subtract(ball, marks))
    if cut:
        layer.paste(Image.new("RGBA", (W, H), cut), (0, 0), ImageChops.multiply(ball, marks))
    layer = layer.resize((max(1, round(W / 4)), max(1, round(H / 4))), Image.LANCZOS)
    img.alpha_composite(layer, (round(x), round(y)))
    return layer.width


def draw_logo(img, x: float, y: float, height: float, ink: str = INK, two: str = BRAND,
              cut: str | None = None) -> float:
    """Draw the whole logo with Pillow: the mark ``height`` pixels tall with its top-left at (x, y), then the wordmark
    in the bundled JetBrains Mono, laid out as in logo(). Returns the logo's width."""
    from PIL import ImageDraw, ImageFont
    draw_mark(img, x, y, height, ink=ink, cut=cut)
    px = height / MARK_EM                                    # pixels per font unit
    font = ImageFont.truetype(str(FONT), EM * px)
    d = ImageDraw.Draw(img)
    base = y + height / 2 + CAP_MID * px
    for i, c in enumerate(WORD):
        d.text((x + (TEXT_X + i * ADVANCE) * px, base), c, font=font, fill=two if c == "2" else ink, anchor="ls")
    return LOGO_W * px


ICONS = {"icon-32.png": 32, "apple-touch-icon.png": 180, "icon-512.png": 512}


def icons(out_dir):
    """icon-32.png and icon-512.png: the mark alone on a transparent background, stripes and laces cut out, like the
    SVG favicon. apple-touch-icon.png (180): the mark on the page background, since iOS fills transparent pixels
    with black."""
    from PIL import Image
    for name, size in ICONS.items():
        solid = name.startswith("apple")
        img = Image.new("RGBA", (size, size), BG if solid else (0, 0, 0, 0))
        w = size * (0.76 if solid else 0.96)
        h = w * 100 / (2 * HALF_W)
        draw_mark(img, (size - w) / 2, (size - h) / 2, h, cut=BG if solid else None)
        img.save(out_dir / name, optimize=True)
