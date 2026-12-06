"""Rank NFL corners by what they allow in coverage, and draw two share images.

Inputs are nflverse releases: PFR advanced defense by week (who was targeted, what was allowed), weekly snap counts,
and rosters (to tell corners from safeties among players listed as DB). Files are cached in data/nfl/coverage/.

The main number is adjusted yards allowed per 60 defensive snaps (about one game), compared to the average qualifying
corner. Adjusted yards are yards allowed plus 20 per touchdown minus 45 per interception, the same weights as adjusted
net yards per attempt. Snaps are all defensive snaps, run plays included, since coverage snaps aren't public.

    python research/coverage/corners.py [SEASON] [MIN_SNAPS]
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "nfl" / "coverage"
OUT = Path(__file__).resolve().parent
REL = "https://github.com/nflverse/nflverse-data/releases/download"
TD_W, INT_W, PER = 20, 45, 60

FONTS = ROOT / "hike2vec" / "fonts"
for f in FONTS.glob("*.otf"):
    font_manager.fontManager.addfont(str(f))
font_manager.fontManager.addfont(str(FONTS / "JetBrainsMono-ExtraBold.ttf"))
plt.rcParams["font.family"] = "Inter"

INK, INK2, INK3, BG, GRID = "#0b0b0b", "#555555", "#8a8a8a", "#f6f6f4", "#e2e2de"
GOOD, BAD, BAND = "#257de0", "#ec4647", "#ecece8"
DPI = 200


def fetch(rel: str) -> Path:
    p = CACHE / Path(rel).name
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{REL}/{rel}", p)
    return p


def build(season: int, min_snaps: int) -> tuple[pd.DataFrame, dict]:
    wk = pd.read_csv(fetch(f"pfr_advstats/advstats_week_def_{season}.csv"))
    sn = pd.read_csv(fetch(f"snap_counts/snap_counts_{season}.csv"))
    ro = pd.read_csv(fetch(f"rosters/roster_{season}.csv"))
    wk, sn = wk[wk.game_type == "REG"], sn[sn.game_type == "REG"]
    g = wk.groupby("pfr_player_id").agg(
        name=("pfr_player_name", "first"), team=("team", "last"), tgt=("def_targets", "sum"),
        cmp=("def_completions_allowed", "sum"), yds=("def_yards_allowed", "sum"),
        td=("def_receiving_td_allowed", "sum"), ints=("def_ints", "sum"))
    g["snaps"] = sn.groupby("pfr_player_id").defense_snaps.sum()
    depth = ro.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id", keep="last").set_index("pfr_id").depth_chart_position
    g["depth"] = depth
    q = g[(g.depth == "CB") & (g.snaps >= min_snaps)].copy()
    adj = q.yds + TD_W * q.td - INT_W * q.ints
    avg = adj.sum() / q.snaps.sum()
    q["adj"] = PER * adj / q.snaps
    q["vs_avg"] = PER * avg - q.adj                     # positive: allows less than an average corner
    q["tgt_rate"] = PER * q.tgt / q.snaps
    q["ypt"] = q.yds / q.tgt
    q = q.sort_values("vs_avg", ascending=False).reset_index()
    q["rank"] = range(1, len(q) + 1)
    meta = dict(season=season, min_snaps=min_snaps, week=int(wk.week.max()), n=len(q), avg=PER * avg,
                tgt_rate=PER * q.tgt.sum() / q.snaps.sum(), ypt=q.yds.sum() / q.tgt.sum())
    return q, meta


def short(name: str) -> str:
    return name.replace(" Jr.", "").replace(" II", "").replace(" III", "")


ESPN_ABBR = {"LA": "lar", "WAS": "wsh"}            # where the charting's team codes differ from the logo files


def logo(team: str, px: int):
    """The team's logo trimmed to its visible pixels and scaled to fit a px-by-px box, as an RGBA array."""
    from PIL import Image
    code = ESPN_ABBR.get(team, team.lower())
    p = CACHE / "logos" / f"{code}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://a.espncdn.com/i/teamlogos/nfl/500/{code}.png", p)
    im = Image.open(p).convert("RGBA")
    im = im.crop(im.getbbox())
    im.thumbnail((px, px), Image.LANCZOS)
    return np.asarray(im)


def place(fig, team: str, px: int, x: float, y: float, zorder: int = 5) -> None:
    """A team logo centred on figure coordinates (x, y), drawn at its true pixel size so it stays sharp."""
    fig.add_artist(AnnotationBbox(OffsetImage(logo(team, px), zoom=1, dpi_cor=False), (x, y), xycoords="figure fraction",
                                  frameon=False, pad=0, zorder=zorder))


def ranking(q: pd.DataFrame, m: dict, path: Path) -> None:
    W, H = 12, 16.2
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.text(0.04, 0.968, "Which NFL corners give up the least?", fontsize=32, weight="heavy", color=INK, va="top")
    fig.text(0.04, 0.931, f"Yards allowed in coverage compared to an average corner, per {PER} defensive snaps "
             "(about one game).", fontsize=15, color=INK2, va="top", weight="medium")
    fig.text(0.04, 0.911, f"Touchdowns count as {TD_W} more yards, interceptions as {INT_W} fewer. Blue allows "
             "less than average, red allows more.", fontsize=15, color=INK2, va="top", weight="medium")

    half = (len(q) + 1) // 2
    renderer = fig.canvas.get_renderer()
    lim = q.vs_avg.abs().max() * 1.2               # headroom so outside labels stay clear of the next column
    top, bot = 0.872, 0.088
    rh = (top - bot) / half
    cw = 0.452                                      # column width
    lx = 0.034                                      # logo centre
    nx = 0.052                                      # name start
    bx, bw = 0.212, 0.12                            # bar axes
    sx = (0.353, 0.392, 0.441)                      # tgt, yds/tgt, TD-INT centres
    lg_px = round(rh * H * DPI * 0.66)
    for c, part in enumerate((q.iloc[:half], q.iloc[half:])):
        x0 = 0.04 + c * (cw + 0.028)
        rows = len(part)
        hk = dict(fontsize=11.5, color=INK3, ha="center", weight="semibold")
        fig.text(x0 + bx + bw / 2, top + 0.006, "vs average", **hk)
        for x, lab in zip(sx, ("tgt", "yds/tgt", "TD-INT")):
            fig.text(x0 + x, top + 0.006, lab, **hk)
        ax = fig.add_axes((x0 + bx, top - rows * rh, bw, rows * rh))
        ax.set_zorder(2)
        ax.patch.set_alpha(0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.axis("off")
        ax.axvline(0, color=INK3, lw=1, zorder=1)
        for i, r in enumerate(part.itertuples()):
            y = top - (i + 0.5) * rh
            if i % 2 == 0:
                fig.patches.append(Rectangle((x0 - 0.012, y - rh / 2), cw + 0.012, rh, transform=fig.transFigure,
                                             fc=BAND, ec="none", zorder=0))
            fig.text(x0 + 0.012, y, f"{r.rank}", fontsize=12.5, color=INK3, ha="right", va="center",
                     weight="semibold")
            place(fig, r.team, lg_px, x0 + lx, y)
            fs = 14
            t = fig.text(x0 + nx, y, short(r.name), fontsize=fs, color=INK, va="center", weight="semibold")
            while t.get_window_extent(renderer).x1 / fig.bbox.width > x0 + bx - 0.006 and fs > 11:
                fs -= 0.5                           # shrink only the rare name too long for its column
                t.set_fontsize(fs)
            v = r.vs_avg
            ax.barh(i, v, height=0.6, color=GOOD if v >= 0 else BAD, zorder=2)
            inside = abs(v) >= 0.5 * lim            # long bars carry their value inside, so it never reaches the names
            off = (-1 if inside else 1) * (1 if v >= 0 else -1) * lim * 0.035
            ax.text(v + off, i, f"{v:+.0f}" if round(v) else "0", fontsize=12.5, color="#ffffff" if inside else INK,
                    va="center", ha=("right" if inside else "left") if v >= 0 else ("left" if inside else "right"),
                    weight="bold", zorder=3)
            for x, val in zip(sx, (f"{r.tgt:.0f}", f"{r.ypt:.1f}", f"{r.td:.0f}-{r.ints:.0f}")):
                fig.text(x0 + x, y, val, fontsize=13, color=INK2, ha="center", va="center", weight="medium")

    fk = dict(fontsize=12.5, color=INK2, weight="medium")
    fig.text(0.04, 0.066, f"{m['season']} regular season through week {m['week']}. All {m['n']} corners with "
             f"{m['min_snaps']}+ defensive snaps. Snaps include run plays.", **fk)
    fig.text(0.04, 0.05, f"An average corner allows {m['avg']:.0f} adjusted yards per {PER} snaps. "
             "tgt = times thrown at, from game charting.", **fk)
    fig.text(0.04, 0.024, "Free, no ads, open source.", fontsize=12.5, color=INK3, va="bottom", weight="medium")
    fig.text(0.96, 0.022, "hike2vec", fontsize=22, color=INK, ha="right", va="bottom", family="JetBrains Mono",
             weight="heavy")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def scatter(q: pd.DataFrame, m: dict, path: Path) -> None:
    S = 12
    fig = plt.figure(figsize=(S, S), dpi=DPI, facecolor=BG)
    fig.text(0.06, 0.958, "Avoided, or beaten?", fontsize=32, weight="heavy", color=INK, va="top")
    fig.text(0.06, 0.914, "How often each corner gets thrown at, and what happens when he does.", fontsize=15.5,
             color=INK2, va="top", weight="medium")
    fig.text(0.06, 0.889, "Color shows adjusted yards allowed per game compared to an average corner.",
             fontsize=15.5, color=INK2, va="top", weight="medium")
    ax = fig.add_axes((0.1, 0.145, 0.85, 0.71), facecolor=BG)
    x, y = q.tgt_rate, q.ypt
    ax.axvline(m["tgt_rate"], color=INK3, lw=1.1, ls=(0, (3, 3)), zorder=1)
    ax.axhline(m["ypt"], color=INK3, lw=1.1, ls=(0, (3, 3)), zorder=1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [BAD, "#e4e4e0", GOOD])
    lim = q.vs_avg.abs().max()
    ax.scatter(x, y, s=q.snaps / 3, c=q.vs_avg, cmap=cmap, vmin=-lim, vmax=lim, edgecolor=BG, lw=1.5, zorder=3)
    pad_y = (y.max() - y.min()) * 0.1
    ax.set_ylim(y.max() + pad_y, y.min() - 1.6 * pad_y)   # fewer yards per target is better, so up is good
    pad_x = (x.max() - x.min()) * 0.04
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=14)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(f"Times thrown at per {PER} snaps", fontsize=16, color=INK, weight="semibold", labelpad=10)
    ax.set_ylabel("Yards allowed per target (best at top)", fontsize=16, color=INK, weight="semibold",
                  labelpad=10)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    kw = dict(fontsize=14, color=INK3, weight="semibold")
    mx = m["tgt_rate"]
    ax.text(mx - 0.06, y1 + 0.08, "Rarely tested, rarely beaten", va="top", ha="right", **kw)
    ax.text(mx + 0.06, y1 + 0.08, "Tested a lot, holds up", va="top", ha="left", **kw)
    ax.text(mx - 0.06, y0 - 0.08, "Rarely tested, beaten when tested", va="bottom", ha="right", **kw)
    ax.text(mx + 0.06, y0 - 0.08, "Tested a lot, beaten a lot", va="bottom", ha="left", **kw)
    pick = pd.concat([q.head(10), q.tail(6),
                      q[q.name.isin(["Sauce Gardner", "Patrick Surtain II", "Derek Stingley Jr.",
                                     "Christian Gonzalez", "Devon Witherspoon"])]]).drop_duplicates("pfr_player_id")
    from adjustText import adjust_text
    gap = "\u2007" * 3                               # blank room at the front of each label for the team logo
    texts = [ax.text(r.tgt_rate, r.ypt, gap + short(r.name), fontsize=13, color=INK, weight="semibold", zorder=4,
                     va="center") for r in pick.itertuples()]
    adjust_text(texts, x=list(x), y=list(y), ax=ax, expand=(1.25, 1.8), iter_lim=2000,
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.7))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, gap, fontsize=13, weight="semibold")
    gw = probe.get_window_extent(renderer).width
    probe.remove()
    px = round(13 / 72 * DPI * 1.35)
    for t, r in zip(texts, pick.itertuples()):
        bb = t.get_window_extent(renderer)
        place(fig, r.team, px, (bb.x0 + gw * 0.45) / fig.bbox.width, (bb.y0 + bb.y1) / 2 / fig.bbox.height)
    fk = dict(fontsize=12.5, color=INK2, weight="medium")
    fig.text(0.06, 0.05, f"{m['season']} regular season through week {m['week']}. {m['n']} corners with "
             f"{m['min_snaps']}+ defensive snaps.", **fk)
    fig.text(0.06, 0.03, "Dot size shows snaps. Dashed lines are averages.", **fk)
    fig.text(0.95, 0.03, "hike2vec", fontsize=22, color=INK, ha="right", va="bottom", family="JetBrains Mono",
             weight="heavy")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def main() -> None:
    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    min_snaps = int(sys.argv[2]) if len(sys.argv) > 2 else 350
    q, m = build(season, min_snaps)
    q.to_csv(OUT / f"corners_{season}.csv", index=False, float_format="%.3f")
    ranking(q, m, OUT / f"corners_{season}_ranking.png")
    scatter(q, m, OUT / f"corners_{season}_scatter.png")
    print(q[["rank", "name", "team", "snaps", "tgt", "vs_avg"]].head(10).to_string(index=False), m)


if __name__ == "__main__":
    main()
