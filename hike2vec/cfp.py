"""College Football Playoff odds: the rest of the FBS season played out many times, then selection and the bracket.

* Every remaining regular-season game is priced by the game model at its real site. As with the NFL, each simulated
  season moves every team's strength by a random amount (the Kalman rating's uncertainty), so a team that's overrated
  is overrated in all of its games at once, and the per-game spread shrinks to keep the total calibrated.
* Conference championship games: participants already set on ESPN's schedule are locked in; the rest are the top two
  teams by conference record (ties: head-to-head, then overall record, then the stronger team). A conference with no
  title game crowns its best conference record.
* Selection: the committee is approximated by a resume score, Power minus a fixed number of points per loss. The
  per-loss penalty is fit each day to the committee's latest top 25 (or a default before the first ranking). The
  five highest-scored conference champions get in, the next best teams fill the 12 spots, and seeding is straight by
  score (the 2025-26 rules, unchanged for 2026). The top four seeds get byes.
* Bracket: first round 5 v 12, 6 v 11, 7 v 10, 8 v 9 on the higher seed's campus; quarterfinals 1 v 8/9, 2 v 7/10,
  3 v 6/11, 4 v 5/12; semifinals and the title game, all neutral. Once ESPN lists the bracket, the real field and seeds
  are used and games already played are locked in.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_LOSS_PTS = 6.0
N_AUTO, N_BYES = 5, 4
FIRST = [(4, 11), (5, 10), (6, 9), (7, 8)]       # 5 v 12, 6 v 11, 7 v 10, 8 v 9 (0-based seeds); seed k+1 meets FIRST[3-k]


def ccg_conf(note: str | None, confs: list[str]) -> str | None:
    """Which FBS conference a championship-game note belongs to ("Edward Jones Big 12 Championship" -> "Big 12")."""
    n = (note or "").lower()
    if "championship" not in n or "fcs" in n or "playoff" in n:
        return None
    hits = [c for c in confs if c.lower() in n or (c == "Conference USA" and "c-usa" in n)]
    return max(hits, key=len) if hits else None


def fit_loss_pts(power: dict[str, float], losses: dict[str, float], ranking: list[str]) -> float:
    """Points per loss that best reproduce the committee's order (Spearman over its ranked teams)."""
    rk = [t for t in ranking if t in power]
    if len(rk) < 10:
        return DEFAULT_LOSS_PTS
    pool = list(power)
    best, best_c = -2.0, DEFAULT_LOSS_PTS
    for c in np.arange(0.0, 15.01, 0.25):
        score = {t: power[t] - c * losses.get(t, 0) for t in pool}
        order = sorted(pool, key=lambda t: -score[t])
        pos = {t: i for i, t in enumerate(order)}
        x = np.array([pos[t] for t in rk], float)
        rho = np.corrcoef(np.argsort(np.argsort(x)), np.arange(len(rk)))[0, 1]
        if rho > best + 1e-9:
            best, best_c = rho, float(c)
    return best_c


def official_bracket(post: pd.DataFrame, ranking: list[str], idx: dict) -> list[int] | None:
    """Seeds 1..12 from ESPN's CFP games once the bracket is set: the four teams without a first-round game are seeds
    1-4 in committee order, first-round hosts are 5-8 in committee order, and each visitor takes the mirror seed."""
    cfp = post[post["round"].astype(str).str.startswith("CFP")]
    first = cfp[cfp["round"] == "CFP First Round"]
    if len(first) < 4 or not first["home_id"].isin(idx).all() or not first["away_id"].isin(idx).all():
        return None
    qf = cfp[cfp["round"] == "CFP Quarterfinal"]
    in_first = set(first["home_id"]) | set(first["away_id"])
    byes = [t for t in pd.concat([qf["home_id"], qf["away_id"]]) if t in idx and t not in in_first]
    pos = {t: i for i, t in enumerate(ranking)}
    byes = sorted(set(byes), key=lambda t: pos.get(t, 99))
    if len(byes) != 4:
        return None
    hosts = sorted(first.itertuples(), key=lambda r: pos.get(r.home_id, 99))
    seeds = [None] * 12
    for k, t in enumerate(byes):
        seeds[k] = idx[t]
    for k, r in enumerate(hosts):
        seeds[4 + k] = idx[r.home_id]
        seeds[11 - k] = idx[r.away_id]
    return seeds


class Standings:
    """Wins and games overall and in conference, plus head-to-head results, for every team (vectorized base)."""

    def __init__(self, n: int):
        self.w, self.g = np.zeros(n), np.zeros(n)
        self.cw, self.cg = np.zeros(n), np.zeros(n)
        self.h2h: dict[tuple[int, int], float] = {}

    def add(self, h: int, a: int, res: float, conf: bool):
        self.w[h] += res
        self.w[a] += 1 - res
        self.g[h] += 1
        self.g[a] += 1
        if conf:
            self.cw[h] += res
            self.cw[a] += 1 - res
            self.cg[h] += 1
            self.cg[a] += 1
        self.h2h[(h, a)] = self.h2h.get((h, a), 0) + res
        self.h2h[(a, h)] = self.h2h.get((a, h), 0) + 1 - res


def _pct(w, g):
    return np.where(g > 0, w / np.maximum(g, 1), 0.5)


def conf_order(members: list[int], cw, cg, w, g, h2h: dict, strength) -> list[int]:
    """Teams best first: conference win pct, then head-to-head among the tied, then overall pct, then strength."""
    cp, op = _pct(cw, cg), _pct(w, g)
    groups: dict[float, list[int]] = {}
    for i in members:
        groups.setdefault(round(float(cp[i]), 6), []).append(i)
    out = []
    for key in sorted(groups, reverse=True):
        grp = groups[key]
        if len(grp) > 1:
            hh = {i: sum(h2h.get((i, j), 0.0) for j in grp if j != i) for i in grp}
            grp = sorted(grp, key=lambda i: (-hh[i], -op[i], -strength[i]))
        out += grp
    return out


def simulate(teams: list[str], fbs: list[str], conf: dict[str, str], done: pd.DataFrame, remaining: pd.DataFrame,
             ccgs: dict[str, dict], margin_fn, sigma: float, tau: dict[str, float], power: dict[str, float],
             loss_pts: float, n_sims: int = 10000, official: list[int] | None = None, played_post: dict | None = None,
             seed_rng: int = 7) -> dict:
    """done / remaining: this season's regular-season games (home_id, away_id, neutral; margin for done), conference
    title games excluded. ccgs: conference -> {"teams": [ids already in it], "neutral": bool, "winner": id or None,
    "host": id or None}. margin_fn(home, away, neutral, playoff) -> expected home margin."""
    idx = {t: i for i, t in enumerate(teams)}
    N = len(teams)
    F = np.array([idx[t] for t in fbs])
    is_fbs = np.zeros(N, bool)
    is_fbs[F] = True
    cofi = {idx[t]: conf.get(t) for t in teams}
    confs = sorted({conf[t] for t in fbs if conf.get(t) and conf[t] != "Independent"})
    cmembers = {c: [idx[t] for t in fbs if conf.get(t) == c] for c in confs}
    rng = np.random.default_rng(seed_rng)
    base = Standings(N)
    for r in done.itertuples():
        if r.home_id in idx and r.away_id in idx:
            res = 1.0 if r.margin > 0 else 0.0 if r.margin < 0 else 0.5
            h, a = idx[r.home_id], idx[r.away_id]
            same = cofi[h] is not None and cofi[h] == cofi[a] and cofi[h] in cmembers
            base.add(h, a, res, same)
    rem = [(idx[r.home_id], idx[r.away_id], bool(r.neutral)) for r in remaining.itertuples()
           if r.home_id in idx and r.away_id in idx]
    hi = np.array([x[0] for x in rem], int)
    ai = np.array([x[1] for x in rem], int)
    m_rem = np.array([margin_fn(teams[h], teams[a], n, False) for h, a, n in rem]) if rem else np.zeros(0)
    same_rem = np.array([cofi[h] is not None and cofi[h] == cofi[a] and cofi[h] in cmembers for h, a, _ in rem], bool)
    tau_v = np.array([tau.get(t, 4.0) for t in teams])
    strength = np.array([power.get(t, -30.0) for t in teams])
    mcache: dict[tuple[int, int, bool, bool], float] = {}

    def margin(h, a, neutral, playoff=True):
        k = (h, a, neutral, playoff)
        if k not in mcache:
            mcache[k] = margin_fn(teams[h], teams[a], neutral, playoff)
        return mcache[k]

    nF = len(F)
    keys = ("conf", "ccg", "cfp", "bye", "qf", "sf", "final", "champ")
    cnt = {k: np.zeros(N) for k in keys}
    seed_ct = np.zeros((N, 12))
    wins = np.zeros((n_sims, N))
    Z = rng.normal(0, 1, (n_sims, N)) * tau_v
    if len(rem):
        sg = np.sqrt(np.maximum(sigma ** 2 - tau_v[hi] ** 2 - tau_v[ai] ** 2, 36))
        P = norm.cdf((m_rem[None, :] + Z[:, hi] - Z[:, ai]) / sg[None, :])
        RES = (rng.random(P.shape) < P).astype(float)
    played_post = played_post or {}

    def game(i, j, neutral, z, playoff=True):
        k = frozenset((i, j))
        if k in played_post:
            return played_post[k]
        noise = max(sigma ** 2 - tau_v[i] ** 2 - tau_v[j] ** 2, 36) ** 0.5       # what the two teams' own draws leave
        p = norm.cdf((margin(i, j, neutral, playoff) + z[i] - z[j]) / noise)
        return i if rng.random() < p else j

    for s in range(n_sims):
        z = Z[s]
        w, g, cw, cg = base.w.copy(), base.g.copy(), base.cw.copy(), base.cg.copy()
        h2h = dict(base.h2h)
        if len(rem):
            res = RES[s]
            np.add.at(w, hi, res)
            np.add.at(w, ai, 1 - res)
            np.add.at(g, hi, 1)
            np.add.at(g, ai, 1)
            np.add.at(cw, hi[same_rem], res[same_rem])
            np.add.at(cw, ai[same_rem], 1 - res[same_rem])
            np.add.at(cg, hi[same_rem], 1)
            np.add.at(cg, ai[same_rem], 1)
            for k in np.nonzero(same_rem)[0]:
                h, a, x = hi[k], ai[k], res[k]
                h2h[(h, a)] = h2h.get((h, a), 0) + x
                h2h[(a, h)] = h2h.get((a, h), 0) + 1 - x
        champs = {}
        for c in confs:
            info = ccgs.get(c)
            order = conf_order(cmembers[c], cw, cg, w, g, h2h, strength + z)
            if not info:
                champs[c] = order[0]
                continue
            if info.get("winner") in idx:
                champs[c] = idx[info["winner"]]
                continue
            locked = [idx[t] for t in info.get("teams", []) if t in idx]
            pair = (locked + [t for t in order if t not in locked])[:2]
            if len(pair) < 2:
                champs[c] = pair[0]
                continue
            cnt["ccg"][pair] += 1
            host = idx.get(info.get("host")) if info.get("host") else None
            neutral = info.get("neutral", True) or host is None
            hh, aa = (host, pair[1] if pair[0] == host else pair[0]) if not neutral and host in pair else (pair[0], pair[1])
            win = game(hh, aa, neutral, z, playoff=False)     # a title game is a regular-season game, not a bowl
            champs[c] = win
            lose = aa if win == hh else hh
            w[win] += 1
            g[win] += 1
            g[lose] += 1
        for c, t in champs.items():
            cnt["conf"][t] += 1
        wins[s] = w
        if official:
            seeds = official
        else:
            losses = g - w
            score = strength + z - loss_pts * losses
            order = F[np.argsort(-score[F])]
            champ_set = set(champs.values())
            autos = [t for t in order if t in champ_set][:N_AUTO]
            field = list(autos)
            for t in order:
                if len(field) >= 12:
                    break
                if t not in field:
                    field.append(t)
            seeds = sorted(field, key=lambda t: -score[t])
        for k, t in enumerate(seeds):
            seed_ct[t, k] += 1
            cnt["cfp"][t] += 1
            if k < N_BYES:
                cnt["bye"][t] += 1
        first_w = {}
        for a, b in FIRST:
            first_w[(a, b)] = game(seeds[a], seeds[b], False, z)
        qf = [seeds[top] for top in range(4)] + list(first_w.values())
        for t in qf:
            cnt["qf"][t] += 1
        qw = [game(seeds[top], first_w[FIRST[3 - top]], True, z) for top in range(4)]
        for t in qw:
            cnt["sf"][t] += 1
        f1 = game(qw[0], qw[3], True, z)
        f2 = game(qw[1], qw[2], True, z)
        cnt["final"][f1] += 1
        cnt["final"][f2] += 1
        cnt["champ"][game(f1, f2, True, z)] += 1
    out = {"n_sims": n_sims, "loss_pts": loss_pts, "teams": []}
    for t in fbs:
        i = idx[t]
        wv = wins[:, i]
        out["teams"].append({"id": t, "conf": conf.get(t), "w": float(base.w[i]), "g": float(base.g[i]),
                             "cw": float(base.cw[i]), "cg": float(base.cg[i]),
                             "proj_w": float(wv.mean()), "w_lo": float(np.quantile(wv, 0.1)), "w_hi": float(np.quantile(wv, 0.9)),
                             **{f"p_{k}": (float(v[i] / n_sims) if k not in ("conf", "ccg") or conf.get(t) in confs else None)
                                for k, v in cnt.items()},   # independents have no conference to win
                             "seeds": (seed_ct[i] / n_sims).round(4).tolist()})
    # if the season ended today: current conference leaders as champions, today's losses in the score
    champs = {}
    for c in confs:
        info = ccgs.get(c) or {}
        champs[c] = idx[info["winner"]] if info.get("winner") in idx else conf_order(
            cmembers[c], base.cw, base.cg, base.w, base.g, base.h2h, strength)[0]
    if official:
        today = official
    else:
        score = strength - loss_pts * (base.g - base.w)
        order = F[np.argsort(-score[F])]
        cs = set(champs.values())
        field = [t for t in order if t in cs][:N_AUTO]
        field += [t for t in order if t not in field][: 12 - len(field)]
        today = sorted(field, key=lambda t: -score[t])
    out["today"] = [teams[i] for i in today]
    out["leaders"] = {c: teams[i] for c, i in champs.items()}
    out["n_fbs"] = nF
    return out
