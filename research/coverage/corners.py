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
from matplotlib.patches import FancyBboxPatch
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
GOOD, BAD, BRAND = "#257de0", "#ec4647", "#8c4621"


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


def ranking(q: pd.DataFrame, m: dict, path: Path) -> None:
    W, H = 12, 15.6
    fig = plt.figure(figsize=(W, H), dpi=200, facecolor=BG)
    fig.text(0.045, 0.966, "Which NFL corners give up the least?", fontsize=30, weight="heavy", color=INK, va="top")
    fig.text(0.045, 0.928, f"Yards allowed in coverage compared to an average corner, per {PER} defensive snaps "
             "(about one game).", fontsize=13.5, color=INK2, va="top", weight="medium")
    fig.text(0.045, 0.909, f"Touchdowns count as {TD_W} more yards, interceptions as {INT_W} fewer. "
             f"Blue bars allow less than average, red bars allow more.", fontsize=13.5, color=INK2, va="top",
             weight="medium")

    half = (len(q) + 1) // 2
    renderer = fig.canvas.get_renderer()
    cols = [q.iloc[:half], q.iloc[half:]]
    lim = q.vs_avg.abs().max() + 14                 # room for the value label beside the longest bar
    top, bot = 0.872, 0.085
    for c, part in enumerate(cols):
        x0 = 0.045 + c * 0.48
        rows = len(part)
        rh = (top - bot) / half
        # column header
        fig.text(x0 + 0.26, top + 0.008, "vs avg", fontsize=9.5, color=INK3, ha="center", weight="semibold")
        fig.text(x0 + 0.36, top + 0.008, "tgt", fontsize=9.5, color=INK3, ha="center", weight="semibold")
        fig.text(x0 + 0.397, top + 0.008, "yds/tgt", fontsize=9.5, color=INK3, ha="center", weight="semibold")
        fig.text(x0 + 0.441, top + 0.008, "TD-INT", fontsize=9.5, color=INK3, ha="center", weight="semibold")
        ax = fig.add_axes((x0 + 0.185, bot + (half - rows) * rh, 0.15, rows * rh))
        ax.set_zorder(2)
        ax.patch.set_alpha(0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.axis("off")
        ax.axvline(0, color=INK3, lw=0.9, zorder=1)
        for i, r in enumerate(part.itertuples()):
            y = top - (i + 0.5) * rh
            if i % 2 == 0:
                fig.patches.append(FancyBboxPatch((x0 - 0.008, y - rh / 2), 0.465, rh, boxstyle="square,pad=0",
                                                  transform=fig.transFigure, fc="#ecece8", ec="none", zorder=0))
            fig.text(x0 + 0.012, y, f"{r.rank}", fontsize=11, color=INK3, ha="right", va="center", weight="semibold")
            t = fig.text(x0 + 0.02, y, short(r.name), fontsize=11.5, color=INK, va="center", weight="semibold")
            end = fig.transFigure.inverted().transform(t.get_window_extent(renderer).corners()[-1])[0]
            fig.text(end + 0.005, y, r.team, fontsize=9.5, color=INK3, va="center", weight="medium")
            v = r.vs_avg
            ax.barh(i, v, height=0.62, color=GOOD if v >= 0 else BAD, zorder=2)
            ax.text(v + (1.2 if v >= 0 else -1.2), i, f"{v:+.0f}" if round(v) else "0", fontsize=9.5, color=INK, va="center",
                    ha="left" if v >= 0 else "right", weight="semibold", zorder=3)
            fig.text(x0 + 0.36, y, f"{r.tgt:.0f}", fontsize=10.5, color=INK2, ha="center", va="center")
            fig.text(x0 + 0.397, y, f"{r.ypt:.1f}", fontsize=10.5, color=INK2, ha="center", va="center")
            fig.text(x0 + 0.441, y, f"{r.td:.0f}-{r.ints:.0f}", fontsize=10.5, color=INK2, ha="center", va="center")

    fig.text(0.045, 0.058, f"{m['season']} regular season through week {m['week']}. All {m['n']} corners with "
             f"{m['min_snaps']}+ defensive snaps. An average corner allows {m['avg']:.0f} adjusted yards per "
             f"{PER} snaps.", fontsize=11, color=INK2, weight="medium")
    fig.text(0.045, 0.041, "Snaps include run plays. Targets come from game charting of who was in coverage on each "
             "throw. tgt = times thrown at.", fontsize=11, color=INK2, weight="medium")
    fig.text(0.955, 0.022, "hike2vec", fontsize=19, color=INK, ha="right", va="bottom", family="JetBrains Mono",
             weight="heavy")
    fig.text(0.045, 0.022, "Free, no ads, open source.", fontsize=11, color=INK3, va="bottom", weight="medium")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def scatter(q: pd.DataFrame, m: dict, path: Path) -> None:
    fig = plt.figure(figsize=(12, 12), dpi=200, facecolor=BG)
    fig.text(0.06, 0.955, "Avoided, or beaten?", fontsize=30, weight="heavy", color=INK, va="top")
    fig.text(0.06, 0.912, "How often each corner gets thrown at, and what happens when he does.", fontsize=14,
             color=INK2, va="top", weight="medium")
    fig.text(0.06, 0.888, "Color shows adjusted yards allowed per game compared to an average corner.",
             fontsize=14, color=INK2, va="top", weight="medium")
    ax = fig.add_axes((0.09, 0.13, 0.86, 0.73), facecolor=BG)
    x, y = q.tgt_rate, q.ypt
    ax.axvline(m["tgt_rate"], color=INK3, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.axhline(m["ypt"], color=INK3, lw=1, ls=(0, (3, 3)), zorder=1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [BAD, "#e4e4e0", GOOD])
    lim = q.vs_avg.abs().max()
    ax.scatter(x, y, s=q.snaps / 3.2, c=q.vs_avg, cmap=cmap, vmin=-lim, vmax=lim, edgecolor=BG, lw=1.5, zorder=3)
    pad_y = (y.max() - y.min()) * 0.1
    ax.set_ylim(y.max() + pad_y, y.min() - pad_y)   # fewer yards per target is better, so up is good
    pad_x = (x.max() - x.min()) * 0.04
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x)                               # fewer yards per target is better, so up is good
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=12)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(f"Times thrown at per {PER} snaps", fontsize=14, color=INK, weight="semibold", labelpad=10)
    ax.set_ylabel("Yards allowed per target (best at top)", fontsize=14, color=INK, weight="semibold",
                  labelpad=10)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    kw = dict(fontsize=12.5, color=INK3, weight="semibold")
    mx, my = m["tgt_rate"], m["ypt"]
    ax.text(mx - 0.06, y1 + 0.08, "Rarely tested, rarely beaten", va="top", ha="right", **kw)
    ax.text(mx + 0.06, y1 + 0.08, "Tested a lot, holds up", va="top", ha="left", **kw)
    ax.text(mx - 0.06, y0 - 0.08, "Rarely tested, beaten when tested", va="bottom", ha="right", **kw)
    ax.text(mx + 0.06, y0 - 0.08, "Tested a lot, beaten a lot", va="bottom", ha="left", **kw)
    pick = pd.concat([q.head(10), q.tail(6), q[q.snaps >= q.snaps.quantile(0.9)]]).drop_duplicates("pfr_player_id")
    pick = pd.concat([pick, q[q.name.isin(["Sauce Gardner", "Patrick Surtain II", "Derek Stingley Jr.",
                                           "Jalen Ramsey", "Christian Gonzalez", "Devon Witherspoon"])]])
    pick = pick.drop_duplicates("pfr_player_id")
    from adjustText import adjust_text  # noqa: E402
    texts = [ax.text(r.tgt_rate, r.ypt, short(r.name), fontsize=10.5, color=INK, weight="semibold", zorder=4)
             for r in pick.itertuples()]
    adjust_text(texts, x=list(x), y=list(y), ax=ax, expand=(1.25, 1.6),
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.6))
    fig.text(0.06, 0.045, f"{m['season']} regular season through week {m['week']}. {m['n']} corners with "
             f"{m['min_snaps']}+ defensive snaps. Dot size shows snaps. Dashed lines are averages.", fontsize=11,
             color=INK2, weight="medium")
    fig.text(0.06, 0.025, "Free, no ads, open source.", fontsize=11, color=INK3, weight="medium")
    fig.text(0.95, 0.022, "hike2vec", fontsize=19, color=INK, ha="right", va="bottom", family="JetBrains Mono",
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
