"""Playoff odds: the rest of the regular season played out many times, then the NFL bracket.

* Every remaining game is priced by the game model at its real site. Each simulated season also moves every team's
  strength by a random amount (the rating's own uncertainty, from the Kalman filter), so a team that's overrated
  is overrated in all of its games at once. The game-level spread shrinks to match, so totals stay calibrated.
* Seeding: four division winners by record, then the best non-winners (three wild cards since 2020, two before).
  Ties follow the league's rules: head-to-head, division record (within a division), conference record, common games,
  strength of victory, and strength of schedule. The last steps count points, which a simulated season doesn't have,
  so a coin flip stands in for them. These rules give the real seeds in every season since 2002 (tests/test_playoffs.py).
  Once the regular season is over, ESPN's official seeds are used.
* Bracket: since 2020 only the 1 seed gets a bye (2 v 7, 3 v 6, 4 v 5); before, the top two did. The top
  remaining seed plays the lowest one in the divisional round; the higher seed hosts every game until the Super
  Bowl, which is neutral. Games already played are locked in.
* Settled seeds: once only the last regular-season week is left, every win/loss combination of the remaining games
  is seeded with the same rules (settled). A team that gets the same seed in all of them has nothing left to play
  for and often rests starters. The linear game model has an input for it (final_week_locks; research/rest.md).
* Injured starters: a team whose regular quarterback is hurt gets that quarterback back on a date drawn for each simulated season
  from the quarterback's chance of being back by then (qb.p_back). Every game from that date on, playoffs included, is priced with
  the regular; every game before it with the fill-in.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

# ESPN team id -> (conference, division)
DIVISIONS = {
    "AFC East": ["2", "15", "17", "20"], "AFC North": ["33", "4", "5", "23"],
    "AFC South": ["34", "11", "30", "10"], "AFC West": ["7", "12", "13", "24"],
    "NFC East": ["6", "19", "21", "28"], "NFC North": ["3", "8", "9", "16"],
    "NFC South": ["1", "29", "18", "27"], "NFC West": ["22", "14", "25", "26"],
}
CONF = {t: d.split()[0] for d, ts in DIVISIONS.items() for t in ts}
DIV = {t: d for d, ts in DIVISIONS.items() for t in ts}
TEAMS = sorted(CONF)
IDX = {t: i for i, t in enumerate(TEAMS)}
N = len(TEAMS)


class Record:
    """Win/loss/tie counts overall, in division, in conference, and head to head (ties count half)."""

    def __init__(self):
        self.w = np.zeros(N)
        self.g = np.zeros(N)
        self.dw = np.zeros(N)
        self.dg = np.zeros(N)
        self.cw = np.zeros(N)
        self.cg = np.zeros(N)
        self.h2h = np.zeros((N, N))
        self.hg = np.zeros((N, N))

    def add(self, h: int, a: int, res: float):
        """res = 1 home win, 0 away win, 0.5 tie"""
        th, ta = TEAMS[h], TEAMS[a]
        self.w[h] += res
        self.w[a] += 1 - res
        self.g[h] += 1
        self.g[a] += 1
        if DIV[th] == DIV[ta]:
            self.dw[h] += res
            self.dw[a] += 1 - res
            self.dg[h] += 1
            self.dg[a] += 1
        if CONF[th] == CONF[ta]:
            self.cw[h] += res
            self.cw[a] += 1 - res
            self.cg[h] += 1
            self.cg[a] += 1
        self.h2h[h, a] += res
        self.h2h[a, h] += 1 - res
        self.hg[h, a] += 1
        self.hg[a, h] += 1

    def copy(self):
        r = Record()
        for k in ("w", "g", "dw", "dg", "cw", "cg", "h2h", "hg"):
            setattr(r, k, getattr(self, k).copy())
        return r


def _pct(w, g):
    return np.where(g > 0, w / np.maximum(g, 1), 0.5)


def _sweep(R: Record, t: list[int]) -> np.ndarray:
    """Head-to-head in a conference tie: two teams' record against each other. With three or more it only counts for a team
    that beat all of the others (1) or lost to all of them (0). Everyone else gets a half."""
    W, G = R.h2h[t][:, t], R.hg[t][:, t]
    if len(t) == 2:
        return _pct(W.sum(1), G.sum(1))
    met = (G > 0).sum(1) == len(t) - 1
    won, lost = (W == G).all(1), (W == 0).all(1)          # a team's row has zeros in both for itself
    return np.where(met & won, 1.0, np.where(met & lost, 0.0, 0.5))


def _common(R: Record, t: list[int], least: int) -> np.ndarray:
    """Each team's record against the opponents all of them have played, or all even with fewer than ``least`` games."""
    m = (R.hg[t] > 0).all(0)
    g = R.hg[t][:, m].sum(1)
    return _pct(R.h2h[t][:, m].sum(1), g) if len(g) and g.min() >= least else np.zeros(len(t))


# The league's tiebreakers, in order, for teams with the same record. ``t`` is a list of team indices.
_CONF = lambda R, t: _pct(R.cw[t], R.cg[t])      # noqa: E731
_SOV = lambda R, t: _pct(R.h2h[t] @ R.w, R.h2h[t] @ R.g)      # noqa: E731    the combined record of the teams they beat
_SOS = lambda R, t: _pct(R.hg[t] @ R.w, R.hg[t] @ R.g)      # noqa: E731    ... and of everyone they played
DIV_STEPS = (("h2h", lambda R, t: _pct(R.h2h[t][:, t].sum(1), R.hg[t][:, t].sum(1))),
             ("div", lambda R, t: _pct(R.dw[t], R.dg[t])), ("common", lambda R, t: _common(R, t, 1)),
             ("conf", _CONF), ("sov", _SOV), ("sos", _SOS))
CONF_STEPS = (("h2h", _sweep), ("conf", _CONF), ("common", lambda R, t: _common(R, t, 4)), ("sov", _SOV), ("sos", _SOS))


def _winner(t: list[int], R: Record, rng, same_div: bool, used: set) -> int:
    """The team that wins a tie. A step that separates the teams knocks out all but its best, and the ones left start over
    from the first step. In a conference tie, only the best team from each division is in it. ``used`` collects the
    names of the steps that decided something."""
    if len(t) == 1:
        return t[0]
    if not same_div:
        divs: dict[str, list[int]] = {}
        for i in t:
            divs.setdefault(DIV[TEAMS[i]], []).append(i)
        if len(divs) < len(t):
            t = [_winner(x, R, rng, True, used) for x in divs.values()]
            return _winner(t, R, rng, False, used)
    for name, step in DIV_STEPS if same_div else CONF_STEPS:
        v = step(R, t).tolist()
        cut = max(v) - 1e-9
        if min(v) <= cut:
            used.add(name)
            return _winner([i for i, x in zip(t, v) if x > cut], R, rng, same_div, used)
    used.add("coin")
    return t[int(rng.random() * len(t))]


def rank(team_idx: list[int], R: Record, rng, same_div: bool, n: int | None = None, used: set | None = None) -> list[int]:
    """The best ``n`` teams (all of them by default), best first: win pct, then the league's tiebreakers (``DIV_STEPS``
    within a division, ``CONF_STEPS`` across a conference), then a coin flip. One team is placed at a time, and
    the rest start over."""
    left, out = [int(i) for i in team_idx], []
    wp = dict(zip(left, _pct(R.w[left], R.g[left]).tolist()))
    used = set() if used is None else used
    while left and len(out) < (n or len(team_idx)):
        best = max([wp[i] for i in left]) - 1e-9
        out.append(_winner([i for i in left if wp[i] > best], R, rng, same_div, used))
        left.remove(out[-1])
    return out


def seed(R: Record, rng, n_seeds: int, confs=("AFC", "NFC"), used: set | None = None) -> dict[str, list[int]]:
    """Conference -> team indices in seed order (1..n_seeds)."""
    out = {}
    for conf in confs:
        winners, rest = [], []
        for d, ts in DIVISIONS.items():
            if not d.startswith(conf):
                continue
            o = rank([IDX[t] for t in ts], R, rng, True, used=used)
            winners.append(o[0])
            rest += o[1:]
        out[conf] = rank(winners, R, rng, False, used=used) + rank(rest, R, rng, False, n_seeds - 4, used)
    return out


MAX_ENUM = 20       # most remaining games settled() will enumerate for one conference (2^20 combinations)


class _Coin:
    """A coin flip that always lands the same way: on the first team tied (0) or the last (just under 1)."""

    def __init__(self, x: float):
        self.x = x

    def random(self) -> float:
        return self.x


def settled(done: pd.DataFrame, remaining: pd.DataFrame, season: int) -> dict[str, int]:
    """Teams whose seed can't change: team -> seed (1..n_seeds, or 0 for out of the playoffs). Every win/loss
    combination of the remaining regular-season games is seeded. Games between two teams from the other conference only
    matter for strength of victory and schedule, so they're tried when a tie gets that far. A conference is
    checked only when that takes MAX_ENUM or fewer games. Ties within the remaining games aren't tried, and a tie
    broken by a coin flip counts as not settled."""
    from .config import playoff_seeds
    n_seeds = playoff_seeds(season)
    base = Record()
    for r in done.itertuples():
        if r.home_id in IDX and r.away_id in IDX:
            base.add(IDX[r.home_id], IDX[r.away_id], 1.0 if r.margin > 0 else 0.0 if r.margin < 0 else 0.5)
    rem = [(IDX[h], IDX[a]) for h, a in zip(remaining["home_id"], remaining["away_id"]) if h in IDX and a in IDX]

    def play(R0, games, res) -> Record:
        R = R0.copy()
        for (h, a), x in zip(games, res):
            R.add(h, a, x)
        return R

    def combos(n: int) -> np.ndarray:
        return np.array(list(itertools.product((1.0, 0.0), repeat=n))).reshape(2 ** n, n)

    def distinct(R, conf, others, res) -> np.ndarray:
        """The rows of ``res`` (results of the other conference's games) worth seeding. Those games only change
        this conference's strengths of victory and schedule, and only how teams with equal records compare counts. So one
        row stands in for all that order those teams the same way."""
        t = np.array([i for i in range(N) if CONF[TEAMS[i]] == conf])
        w, g = np.tile(R.w, (len(res), 1)), R.g.copy()
        for k, (h, a) in enumerate(others):
            w[:, h] += res[:, k]
            w[:, a] += 1 - res[:, k]
            g[h] += 1
            g[a] += 1
        i, j = np.nonzero(np.triu(np.abs(np.subtract.outer(_pct(R.w[t], R.g[t]), _pct(R.w[t], R.g[t]))) < 1e-9, 1))
        order = []
        for M in (R.h2h[t], R.hg[t]):
            v = _pct(w @ M.T, M @ g)
            d = v[:, i] - v[:, j]
            order.append(np.where(np.abs(d) < 1e-9, 0, np.sign(d)))
        return res[np.unique(np.hstack(order), axis=0, return_index=True)[1]]

    def tries(R, conf):
        """The conference's seeds, twice if a coin flip mattered (once each way), and the tiebreakers used."""
        used: set = set()
        runs = [seed(R, _Coin(0.0), n_seeds, (conf,), used)[conf]]
        if "coin" in used:
            runs.append(seed(R, _Coin(0.999), n_seeds, (conf,))[conf])
        return runs, used
    out = {}
    for conf in ("AFC", "NFC"):
        games = [(h, a) for h, a in rem if conf in (CONF[TEAMS[h]], CONF[TEAMS[a]])]
        others = [x for x in rem if x not in games]
        if len(games) > MAX_ENUM:
            continue
        runs, rest = [], combos(len(others)) if len(rem) <= MAX_ENUM else None
        for x in combos(len(games)):
            R = play(base, games, x)
            got, used = tries(R, conf)
            if others and used & {"sov", "sos", "coin"}:
                if rest is None:
                    runs = []
                    break
                got = [s for y in distinct(R, conf, others, rest) for s in tries(play(R, others, y), conf)[0]]
            runs += got
        if runs:
            seeds = np.zeros((len(runs), len(TEAMS)), dtype=int)
            np.put_along_axis(seeds, np.array(runs), np.arange(1, n_seeds + 1)[None], axis=1)
            out.update({t: int(seeds[0, i]) for i, t in enumerate(TEAMS)
                        if CONF[t] == conf and (seeds[:, i] == seeds[0, i]).all()})
    return out


def rest_flags(done: pd.DataFrame, remaining: pd.DataFrame, season: int, last_week: int) -> dict[str, int]:
    """Teams with a settled playoff seed (team -> seed 1..n_seeds) when every remaining regular-season game is in the
    last week, else nothing. Teams settled out of the playoffs aren't flagged: they don't play worse than forecast."""
    if not len(remaining) or (remaining["week"] != last_week).any():
        return {}
    return {t: s for t, s in settled(done, remaining, season).items() if s > 0}


ROUND_DAYS = (7, 14, 21, 35)      # wild card, divisional, conference, Super Bowl: days after the last regular week


def round_dates(*frames: pd.DataFrame) -> list[pd.Timestamp]:
    """Approximate dates of the four playoff rounds, from the last regular-season game in the frames given."""
    d = [pd.to_datetime(f["date"], utc=True).max() for f in frames if len(f) and "date" in f]
    last = max(d) if d else pd.Timestamp.now(tz="UTC")
    return [last + pd.Timedelta(days=x) for x in ROUND_DAYS]


def bracket_odds(seeds: dict[str, list[int]], win_p, n_seeds: int, rng, played: dict | None = None):
    """Play one bracket. win_p(i, j, neutral, rnd) -> P(i beats j) with i hosting unless neutral, in round rnd (0 wild
    card, 1 divisional, 2 conference, 3 Super Bowl). ``played`` maps frozenset({i, j}) -> winner for games already
    played. Returns reached[round] sets and the champion."""
    played = played or {}

    def game(i, j, rnd, neutral=False):
        k = frozenset((i, j))
        if k in played:
            return played[k]
        return i if rng.random() < win_p(i, j, neutral, rnd) else j
    reached = {"div": set(), "conf": set(), "sb": set()}
    champs = {}
    for conf, s in seeds.items():
        byes = 1 if n_seeds == 7 else 2
        alive = list(s[:byes])
        pairs = [(byes + k, n_seeds - 1 - k) for k in range((n_seeds - byes) // 2)]
        for a, b in pairs:
            alive.append(game(s[a], s[b], 0))
        order = {t: r for r, t in enumerate(s)}
        alive.sort(key=lambda t: order[t])
        reached["div"].update(alive)
        if len(alive) == 4:
            w1 = game(alive[0], alive[3], 1)
            w2 = game(alive[1], alive[2], 1)
        else:
            w1, w2 = alive[0], alive[1]
        two = sorted([w1, w2], key=lambda t: order[t])
        reached["conf"].update(two)
        champs[conf] = game(two[0], two[1], 2)
        reached["sb"].add(champs[conf])
    a, n = champs["AFC"], champs["NFC"]
    winner = game(a, n, 3, neutral=True)
    return reached, winner


def simulate(done: pd.DataFrame, remaining: pd.DataFrame, margin_fn, sigma: float, tau: dict[str, float],
             season: int, n_sims: int = 10000, official_seeds: dict | None = None, played_post: dict | None = None,
             seed_rng: int = 7, back: dict | None = None) -> dict:
    """done / remaining: regular-season games (home_id, away_id, margin for done, date). margin_fn(home, away,
    neutral, playoff) -> expected home margin. tau: per-team strength uncertainty (points).

    back: team -> f(date), the chance its injured regular quarterback is back by that date. Each simulated season
    draws one return date per team, so a starter who's back stays back. margin_fn then also takes two flags, whether
    the home and the away side have their regular back."""
    from .config import playoff_seeds
    n_seeds = playoff_seeds(season)
    rng = np.random.default_rng(seed_rng)
    base = Record()
    for r in done.itertuples():
        if r.home_id in IDX and r.away_id in IDX:
            res = 1.0 if r.margin > 0 else 0.0 if r.margin < 0 else 0.5
            base.add(IDX[r.home_id], IDX[r.away_id], res)
    rem = [(IDX[r.home_id], IDX[r.away_id], bool(r.neutral)) for r in remaining.itertuples()
           if r.home_id in IDX and r.away_id in IDX]
    m_rem = np.array([margin_fn(TEAMS[h], TEAMS[a], n, False) for h, a, n in rem])
    back = {t: f for t, f in (back or {}).items() if t in IDX}
    if back:
        dates = [pd.Timestamp(r.date) for r in remaining.itertuples() if r.home_id in IDX and r.away_id in IDX]
        dates = [d.tz_localize("UTC") if d.tzinfo is None else d for d in dates]

        def avail(i, d):
            return back[TEAMS[i]](d) if TEAMS[i] in back else 0.0
        # chance each side's regular is back for each remaining game, and margins for the four combinations
        F_h = np.array([avail(h, d) for (h, _, _), d in zip(rem, dates)])
        F_a = np.array([avail(a, d) for (_, a, _), d in zip(rem, dates)])
        m4 = np.array([[[margin_fn(TEAMS[h], TEAMS[a], n, False, x, y) for y in (False, True)] for x in (False, True)]
                       for h, a, n in rem]).reshape(len(rem), 2, 2)
        rd = round_dates(done, remaining)
        F_r = np.array([[avail(i, d) for d in rd] for i in range(N)])        # team x playoff round
    # playoff matrices: P(i beats j) with i hosting / at a neutral site
    # (row team has its regular back, column team has its regular back) -> margin matrix
    MH = np.zeros((2, 2, N, N))
    MN = np.zeros((2, 2, N, N))
    for x in ((False,) if not back else (False, True)):
        for y in ((False,) if not back else (False, True)):
            extra = (x, y) if back else ()
            for i in range(N):
                for j in range(N):
                    if i != j:
                        MH[int(x), int(y), i, j] = margin_fn(TEAMS[i], TEAMS[j], False, True, *extra)
                        MN[int(x), int(y), i, j] = margin_fn(TEAMS[i], TEAMS[j], True, True, *extra)
    tau_v = np.array([tau.get(t, 3.0) for t in TEAMS])
    from scipy.stats import norm
    wins = np.zeros((n_sims, N))
    cnt = {k: np.zeros(N) for k in ("playoffs", "div", "bye", "r_div", "r_conf", "r_sb", "champ")}
    seed_ct = np.zeros((N, n_seeds))
    hi, ai = (np.array([x[0] for x in rem], int), np.array([x[1] for x in rem], int)) if rem else (np.zeros(0, int),) * 2
    for s in range(n_sims):
        z = rng.normal(0, 1, N) * tau_v
        u = rng.random(N) if back else None          # this season's return draw for each team's injured regular
        R = base.copy()
        if len(rem):
            sg = np.sqrt(np.maximum(sigma ** 2 - tau_v[hi] ** 2 - tau_v[ai] ** 2, 25))
            m = m4[np.arange(len(rem)), (u[hi] < F_h).astype(int), (u[ai] < F_a).astype(int)] if back else m_rem
            p = norm.cdf((m + z[hi] - z[ai]) / sg)
            res = (rng.random(len(rem)) < p).astype(float)
            for (h, a, _), x in zip(rem, res):
                R.add(h, a, x)
        wins[s] = R.w
        sd = official_seeds if official_seeds else seed(R, rng, n_seeds)
        for conf, lst in sd.items():
            for k, t in enumerate(lst):
                seed_ct[t, k] += 1
                cnt["playoffs"][t] += 1
                if k < 4:
                    cnt["div"][t] += 1
                if k < (1 if n_seeds == 7 else 2):
                    cnt["bye"][t] += 1
        sgp = np.sqrt(max(sigma ** 2 - 2 * 9.0, 25))

        q_r = (u[:, None] < F_r).astype(int) if back else None      # team x round: regular back?

        def win_p(i, j, neutral, rnd, z=z, sgp=sgp, q_r=q_r):
            qi, qj = (q_r[i, rnd], q_r[j, rnd]) if q_r is not None else (0, 0)
            m = (MN if neutral else MH)[qi, qj, i, j] + z[i] - z[j]
            return float(norm.cdf(m / sgp))
        reached, champ = bracket_odds(sd, win_p, n_seeds, rng, played_post)
        for k, key in (("div", "r_div"), ("conf", "r_conf"), ("sb", "r_sb")):
            for t in reached[k]:
                cnt[key][t] += 1
        cnt["champ"][champ] += 1
    out = {"n_sims": n_sims, "n_seeds": n_seeds, "teams": []}
    for t in TEAMS:
        i = IDX[t]
        w = wins[:, i]
        out["teams"].append({"id": t, "conf": CONF[t], "div": DIV[t], "w": float(base.w[i]), "g": float(base.g[i]),
                             "proj_w": float(w.mean()), "w_lo": float(np.quantile(w, 0.1)), "w_hi": float(np.quantile(w, 0.9)),
                             **{f"p_{k}": float(v[i] / n_sims) for k, v in cnt.items()},
                             "seeds": (seed_ct[i] / n_sims).round(4).tolist()})
    out["standings_seeds"] = {c: [TEAMS[i] for i in lst] for c, lst in seed(base, np.random.default_rng(1), n_seeds).items()}
    out["records"] = {TEAMS[i]: {"w": float(base.w[i]), "g": float(base.g[i]), "dw": float(base.dw[i]), "dg": float(base.dg[i]),
                                 "cw": float(base.cw[i]), "cg": float(base.cg[i])} for i in range(N)}
    return out


# ------------------------------------------------------------------ final week: seeds that can't change
def locked_seeds(done: pd.DataFrame, final: pd.DataFrame, season: int) -> set[str]:
    """Teams whose playoff seed is the same however the final regular-season week goes, from every earlier game's
    result (settled, every win/loss combination). These teams often rest starters: in the season-ahead backtest they
    did about 7 points worse than forecast in the final week."""
    return {t for t, s in settled(done, final, season).items() if s > 0}


def final_week_locks(games: pd.DataFrame) -> pd.DataFrame:
    """event_id, team, locked (1.0) for every final-regular-week game whose earlier regular-season games are all
    played. ``games``: all games, finished (home_pts set) and upcoming, with season, stype, week, home_id, away_id."""
    rows = []
    reg = games[games["stype"] == 2]
    for s, gs in reg.groupby("season"):
        last = gs["week"].max()
        before, final = gs[gs["week"] < last], gs[gs["week"] == last]
        if before["home_pts"].isna().any() or len(final) < 8:
            continue
        done = before.assign(margin=before["home_pts"] - before["away_pts"])
        locked = locked_seeds(done, final, int(s))
        for e, h, a in zip(final["event_id"], final["home_id"], final["away_id"]):
            rows += [(e, h, float(h in locked)), (e, a, float(a in locked))]
    return pd.DataFrame(rows, columns=["event_id", "team", "locked"])
