"""Rank NFL defensive linemen and edge rushers on pass rush and run defense, and draw two share images.

Pass rush is pressures (hurries, hits, and sacks, from game charting). Run defense is run stops: tackles, solo or
assisted, on designed runs that count as a failure for the offense. A failure is a gain under 40 percent of the
yards needed on first down, under 60 percent on second, or short of the line to gain on third and fourth.

Snaps aren't split by play type, so each game's defensive snaps are split by the team's pass and run mix that game
(scrambles count as passes). Each player is compared to the average of the whole group in plays per 60 snaps, so a
pressure and a stop count the same: one disruptive play.

The group is everyone listed on the line (DE, DT, NT), plus outside linebackers who rush often enough to be edge
players (pressures on at least 2 percent of estimated pass snaps; off-ball linebackers sit near 1 percent).

    python research/coverage/dline.py [SEASON] [MIN_SNAPS]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from corners import (BAD, BAND, BG, DPI, GOOD, GRID, INK, INK2, INK3, OUT, PER, Rectangle, fetch, place, short)

EDGE, INTERIOR = "#6a4ce2", "#f2a600"
TACKLERS = ["solo_tackle_1_player_id", "solo_tackle_2_player_id", "assist_tackle_1_player_id",
            "assist_tackle_2_player_id", "assist_tackle_3_player_id", "assist_tackle_4_player_id",
            "tackle_with_assist_1_player_id", "tackle_with_assist_2_player_id", "tackle_for_loss_1_player_id",
            "tackle_for_loss_2_player_id"]


def build(season: int, min_snaps: int) -> tuple[pd.DataFrame, dict]:
    pbp = pd.read_parquet(fetch(f"pbp/play_by_play_{season}.parquet"))
    sn = pd.read_csv(fetch(f"snap_counts/snap_counts_{season}.csv"))
    wk = pd.read_csv(fetch(f"pfr_advstats/advstats_week_def_{season}.csv"))
    ro = pd.read_csv(fetch(f"rosters/roster_{season}.csv"))
    pbp, sn, wk = pbp[pbp.season_type == "REG"], sn[sn.game_type == "REG"], wk[wk.game_type == "REG"]

    plays = pbp[pbp.play_type.isin(["pass", "run"])]
    mix = plays.groupby(["game_id", "defteam"]).qb_dropback.mean().rename("pass_share").reset_index()
    runs = plays[(plays.play_type == "run") & (plays.qb_scramble == 0)].copy()
    need = np.select([runs.down == 1, runs.down == 2], [0.4, 0.6], 1.0) * runs.ydstogo
    runs["stop"] = runs.yards_gained < need
    cols = [c for c in TACKLERS if c in runs.columns]
    tk = (runs.melt(id_vars=["game_id", "play_id", "stop"], value_vars=cols, value_name="gsis")
          .dropna(subset=["gsis"]).drop_duplicates(["game_id", "play_id", "gsis"]))
    ids = ro.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id").pfr_id
    stops = tk.groupby("gsis").stop.sum()
    stops.index = stops.index.map(ids)
    stops = stops[stops.index.notna()].groupby(level=0).sum()

    s = sn.merge(mix, left_on=["game_id", "team"], right_on=["game_id", "defteam"], how="left")
    s["pass_snaps"] = s.defense_snaps * s.pass_share.fillna(mix.pass_share.mean())
    g = s.groupby("pfr_player_id").agg(name=("player", "first"), team=("team", "last"),
                                       snap_pos=("position", lambda x: x.mode().iat[0]),
                                       snaps=("defense_snaps", "sum"), pass_snaps=("pass_snaps", "sum"))
    g["run_snaps"] = g.snaps - g.pass_snaps
    pr = wk.groupby("pfr_player_id")[["def_pressures", "def_sacks"]].sum()
    g = g.join(pr).join(stops.rename("stops")).fillna({"def_pressures": 0, "def_sacks": 0, "stops": 0})
    r = ro.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id", keep="last").set_index("pfr_id")
    g["pos"], g["depth"] = r.position, r.depth_chart_position
    g["press_rate"] = g.def_pressures / g.pass_snaps

    line = (g.pos == "DL") | g.snap_pos.isin(["DE", "DT", "NT", "DL"])
    edge_lb = (g.depth == "OLB") & (g.press_rate >= 0.02)
    q = g[(line | edge_lb) & (g.snaps >= min_snaps)].copy()
    q["edge"] = q.depth.isin(["DE", "OLB"]) | (q.depth.isna() & q.snap_pos.isin(["DE", "LB", "OLB"]))
    p_avg = q.def_pressures.sum() / q.pass_snaps.sum()
    s_avg = q.stops.sum() / q.run_snaps.sum()
    q["pass_v"] = PER * (q.def_pressures - p_avg * q.pass_snaps) / q.snaps
    q["run_v"] = PER * (q.stops - s_avg * q.run_snaps) / q.snaps
    q["total"] = q.pass_v + q.run_v
    q = q.sort_values("total", ascending=False).reset_index()
    q["rank"] = range(1, len(q) + 1)
    meta = dict(season=season, min_snaps=min_snaps, week=int(wk.week.max()), n=len(q), p_avg=p_avg, s_avg=s_avg)
    return q, meta


def signed(v: float) -> str:
    t = f"{v:+.1f}"
    return "0.0" if t in ("+0.0", "-0.0") else t


def ranking(q: pd.DataFrame, m: dict, path: Path, top: int = 50) -> None:
    W, H = 12, 16.2
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.text(0.04, 0.968, "Which NFL linemen make the most plays?", fontsize=32, weight="heavy", color=INK,
             va="top")
    fig.text(0.04, 0.931, f"Disruptive plays per {PER} snaps (about one game) compared to an average defensive "
             "lineman or edge rusher.", fontsize=15, color=INK2, va="top", weight="medium")
    fig.text(0.04, 0.911, "Pass rush counts pressures. Run defense counts stops, tackles that leave the offense "
             "behind schedule.", fontsize=15, color=INK2, va="top", weight="medium")

    rows = q.head(top)
    hi, lo = 0.868, 0.106
    rh = (hi - lo) / top
    renderer = fig.canvas.get_renderer()
    lim = max(rows.pass_v.abs().max(), rows.run_v.abs().max()) * 1.32
    x_total, bars = 0.405, ((0.45, 0.17, "pass_v", "Pass rush"), (0.645, 0.17, "run_v", "Run defense"))
    stats = ((0.865, "def_pressures", "press"), (0.913, "def_sacks", "sacks"), (0.958, "stops", "stops"))
    hk = dict(fontsize=11.5, color=INK3, ha="center", weight="semibold")
    fig.text(x_total, hi + 0.006, "total", **hk)
    fig.text(0.325, hi + 0.006, "pos", **hk)
    for x, col, lab in stats:
        fig.text(x, hi + 0.006, lab, **hk)
    axes = {}
    for x, w, col, lab in bars:
        fig.text(x + w / 2, hi + 0.006, lab, **hk)
        ax = fig.add_axes((x, lo, w, hi - lo))
        ax.set_zorder(2)
        ax.patch.set_alpha(0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(top - 0.5, -0.5)
        ax.axis("off")
        ax.axvline(0, color=INK3, lw=1, zorder=1)
        axes[col] = ax
    lg_px = round(rh * H * DPI * 0.7)
    for i, r in enumerate(rows.itertuples()):
        y = hi - (i + 0.5) * rh
        if i % 2 == 0:
            fig.patches.append(Rectangle((0.03, y - rh / 2), 0.94, rh, transform=fig.transFigure, fc=BAND,
                                         ec="none", zorder=0))
        fig.text(0.062, y, f"{r.rank}", fontsize=12.5, color=INK3, ha="right", va="center", weight="semibold")
        place(fig, r.team, lg_px, 0.082, y)
        t = fig.text(0.102, y, short(r.name), fontsize=14, color=INK, va="center", weight="semibold")
        fs = 14
        while t.get_window_extent(renderer).x1 / fig.bbox.width > 0.3 and fs > 11:
            fs -= 0.5
            t.set_fontsize(fs)
        fig.text(0.325, y, "EDGE" if r.edge else "DT", fontsize=11, color=INK2, ha="center", va="center",
                 weight="semibold")
        fig.text(x_total, y, signed(r.total), fontsize=14, color=INK, ha="center", va="center", weight="bold")
        for col in ("pass_v", "run_v"):
            v = getattr(r, col)
            ax = axes[col]
            ax.barh(i, v, height=0.6, color=GOOD if v >= 0 else BAD, zorder=2)
            off = (1 if v >= 0 else -1) * lim * 0.03
            ax.text(v + off, i, signed(v), fontsize=11.5, color=INK2, va="center", ha="left" if v >= 0 else "right",
                    weight="semibold", zorder=3)
        for x, col, lab in stats:
            v = getattr(r, col)
            fig.text(x, y, f"{v:g}", fontsize=13, color=INK2, ha="center", va="center", weight="medium")

    fk = dict(fontsize=12.5, color=INK2, weight="medium")
    fig.text(0.04, 0.08, f"{m['season']} regular season through week {m['week']}. Top {top} of {m['n']} linemen and "
             f"edge rushers with {m['min_snaps']}+ defensive snaps.", **fk)
    fig.text(0.04, 0.064, f"An average player here pressures the QB on {100 * m['p_avg']:.1f} percent of pass "
             f"snaps and makes a stop on {100 * m['s_avg']:.1f} percent of run snaps.", **fk)
    fig.text(0.04, 0.048, "Total = pass rush + run defense. Snaps are split into pass and run by each team's play "
             "mix in each game.", **fk)
    fig.text(0.04, 0.024, "Free, no ads, open source.", fontsize=12.5, color=INK3, va="bottom", weight="medium")
    fig.text(0.96, 0.022, "hike2vec", fontsize=22, color=INK, ha="right", va="bottom", family="JetBrains Mono",
             weight="heavy")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def scatter(q: pd.DataFrame, m: dict, path: Path) -> None:
    S = 12
    fig = plt.figure(figsize=(S, S), dpi=DPI, facecolor=BG)
    fig.text(0.06, 0.958, "Pass rusher, run stopper, or both?", fontsize=32, weight="heavy", color=INK, va="top")
    fig.text(0.06, 0.914, f"Pressures and run stops per {PER} snaps, compared to an average lineman.",
             fontsize=15.5, color=INK2, va="top", weight="medium")
    fig.text(0.06, 0.889, "Up and to the right is better at both.", fontsize=15.5, color=INK2, va="top",
             weight="medium")
    ax = fig.add_axes((0.1, 0.145, 0.85, 0.71), facecolor=BG)
    x, y = q.pass_v, q.run_v
    ax.axvline(0, color=INK3, lw=1.1, ls=(0, (3, 3)), zorder=1)
    ax.axhline(0, color=INK3, lw=1.1, ls=(0, (3, 3)), zorder=1)
    for is_edge, color, lab in ((True, EDGE, "Edge rusher"), (False, INTERIOR, "Interior lineman")):
        d = q[q.edge == is_edge]
        ax.scatter(d.pass_v, d.run_v, s=d.snaps / 3, color=color, alpha=0.8, edgecolor=BG, lw=1.5, zorder=3,
                   label=lab)
    px, py = (x.max() - x.min()) * 0.05, (y.max() - y.min()) * 0.08
    ax.set_xlim(x.min() - px, x.max() + px)
    ax.set_ylim(y.min() - py, y.max() + 1.5 * py)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=14)
    ax.xaxis.set_major_formatter(lambda v, _: signed(v) if v else "0")
    ax.yaxis.set_major_formatter(lambda v, _: signed(v) if v else "0")
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(f"Pass rush: extra pressures per {PER} snaps", fontsize=16, color=INK, weight="semibold",
                  labelpad=10)
    ax.set_ylabel(f"Run defense: extra stops per {PER} snaps", fontsize=16, color=INK, weight="semibold",
                  labelpad=10)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    kw = dict(fontsize=14, color=INK3, weight="semibold")
    ax.text(x0 + 0.05, y1 - 0.05, "Run stoppers", va="top", ha="left", **kw)
    ax.text(x1 - 0.05, y1 - 0.05, "Does both", va="top", ha="right", **kw)
    ax.text(x1 - 0.05, y0 + 0.05, "Pass rushers", va="bottom", ha="right", **kw)
    ax.text(x0 + 0.05, y0 + 0.05, "Neither", va="bottom", ha="left", **kw)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.06), frameon=False, fontsize=13, labelcolor=INK2,
              markerscale=0.7, handletextpad=0.3)

    pick = pd.concat([q.head(6), q.nlargest(4, "pass_v"), q.nlargest(3, "run_v"), q.tail(3),
                      q[q.name.isin(["T.J. Watt", "Aidan Hutchinson", "Chris Jones", "Jalen Carter", "Nick Bosa",
                                     "Vita Vea"])]]).drop_duplicates("pfr_player_id")
    from adjustText import adjust_text
    gap = " " * 3
    texts = [ax.text(r.pass_v, r.run_v, gap + short(r.name), fontsize=13, color=INK, weight="semibold", zorder=4,
                     va="center") for r in pick.itertuples()]
    adjust_text(texts, x=list(x), y=list(y), ax=ax, expand=(1.25, 1.8), iter_lim=2000,
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.7))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, gap, fontsize=13, weight="semibold")
    gw = probe.get_window_extent(renderer).width
    probe.remove()
    px_logo = round(13 / 72 * DPI * 1.35)
    for t, r in zip(texts, pick.itertuples()):
        bb = t.get_window_extent(renderer)
        place(fig, r.team, px_logo, (bb.x0 + gw * 0.45) / fig.bbox.width, (bb.y0 + bb.y1) / 2 / fig.bbox.height)
    fk = dict(fontsize=12.5, color=INK2, weight="medium")
    fig.text(0.06, 0.05, f"{m['season']} regular season through week {m['week']}. {m['n']} linemen and edge rushers "
             f"with {m['min_snaps']}+ defensive snaps.", **fk)
    fig.text(0.06, 0.03, "Dot size shows snaps. Dashed lines are the group average.", **fk)
    fig.text(0.95, 0.03, "hike2vec", fontsize=22, color=INK, ha="right", va="bottom", family="JetBrains Mono",
             weight="heavy")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def main() -> None:
    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    min_snaps = int(sys.argv[2]) if len(sys.argv) > 2 else 350
    q, m = build(season, min_snaps)
    q.to_csv(OUT / f"dline_{season}.csv", index=False, float_format="%.3f")
    ranking(q, m, OUT / f"dline_{season}_ranking.png")
    scatter(q, m, OUT / f"dline_{season}_scatter.png")
    print(q[["rank", "name", "team", "edge", "snaps", "def_pressures", "stops", "pass_v", "run_v", "total"]]
          .head(12).round(2).to_string(index=False), m)


if __name__ == "__main__":
    main()
