"""Win probability added (WPA) for every player: how many wins his plays and snaps were worth this season. NFL only.

Every play changes his team's chance to win (swings.py). A player gets credit two ways. The first is by name: the
passer, runner, receiver, sacker, tackler, kicker, or returner gets a set share of the play (``SHARES``). The second
is by being on the field: on defense and special teams, what's left of the unit's change that game is split by snaps.
Game-by-game snap counts say who was out there, so cornerbacks nobody throws at get a number too.

Offensive linemen are different, since five of them share nearly every snap. Theirs comes from their penalties, which are
all theirs, and from how the offense does with and without each of them over several seasons (blocking.py).

Four adjustments are built in, so there's one number and nothing to correct for afterward:

* Every game is scored as if the teams were even at kickoff, so players on good teams aren't held to a higher bar.
* Each play is measured against what that opponent usually allows (``strengths``).
* A player is compared with the average player at his position, per play, with each play counted by how much was riding
  on it (its leverage). So WPA is wins above an average player, and an average starter is at zero.
* A small sample is pulled toward average: ``PAD`` average plays are added before dividing. Then a ridge regression on
  who played together (``together``) moves credit toward the players whose units did well whoever was next to them.

A season's WPA is that adjusted rate times the plays he was out there for. A career is the sum of its seasons.
research/wpa.md has the tests behind every constant here.

Past seasons are kept in history/nfl/wpa.parquet and recomputed only when the win probability model or these rules
change. Snap counts start in 2013 (``FIRST_SEASON``).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd

from . import blocking, defenders, parse, qb, swings, winprob
from .config import HIST, current_season

FIRST_SEASON = 2013
VERSION = 7                     # raise it when code here or in swings.py changes the numbers, so past seasons are redone
HIST_FILE = HIST / "wpa.parquet"

# Share of a play's change that goes to each player named on it. The rest goes to his unit's pool.
SHARES = {
    "pass": 0.5, "sack": 0.75, "scramble": 0.75, "qb_run": 0.75,   # the quarterback's: more of it when he keeps the ball
    "qb_flag": 0.5,             # a foul that wiped out his dropback or run: one the defense committed, or his own
    "rush": 0.5, "target": 0.25,
    "flag": 0.25,               # the player flagged on a play that didn't count, on either side
    "ol_flag": 1.0,             # the same for an offensive lineman, whose linemates would split the rest
    "d_sack": 1.0, "d_int": 0.5, "d_ff": 0.5, "d_pd": 0.5, "d_hit": 0.25,
    "d_stop": 0.5,              # a tackle on a play that failed or lost yards; other tackles get nothing
    "fg": 1.0, "xp": 1.0, "punt": 0.5, "kickoff": 0.5, "punt_return": 0.5, "kick_return": 0.5,
}
QB_JOBS = ("pass", "sack", "scramble", "qb_run", "qb_flag")
POOL = {"off": ("OL",), "def": ("DL", "LB", "DB"), "st": ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "LS")}
AVG_LEV = 0.027                 # the average play's leverage: a point on the scoreboard is worth 2.7 percentage points
# Average plays at the position's average rate, added to every player. A defender needs more, since most of his credit is
# his share of what the whole group did. A lineman's are for his penalties.
PAD = {"QB": 500, "RB": 800, "WR": 800, "TE": 800, "OL": 3000, "DL": 1500, "LB": 1500, "DB": 1500, "st": 500}
# how hard ``together`` holds a player to his own steadied rate, in average plays. Linemen stay put: blocking.py already
# sorted out who played with whom
PULL = {"QB": 5000, "RB": 5000, "WR": 5000, "TE": 5000, "OL": 1e9, "DL": 15000, "LB": 15000, "DB": 15000}
SCHED = 4.0                     # games of an average opponent added to every team's strength
# a field goal's chance by distance: logit = a + b z + c z^2, z = (yards - 40) / 10
FG = (1.84, -1.05, 0.14)
XP = 0.97
# an average punt's change, in points, by the punting team's distance from the end zone: cubic in (yards - 50) / 10
PUNT = (0.592, 0.260, -0.204, 0.023)

GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE", "T": "OL", "G": "OL", "C": "OL", "OL": "OL",
         "OT": "OL", "OG": "OL", "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL", "LB": "LB", "OLB": "LB",
         "ILB": "LB", "MLB": "LB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB", "K": "K", "P": "P", "LS": "LS"}
# where a lineman or a pass rusher plays, from the snap counts' position or the player table's
SPOT = {"T": "T", "OT": "T", "G": "G", "OG": "G", "C": "C", "ED": "edge", "DE": "edge", "OLB": "edge", "EDGE": "edge",
        "DI": "inside", "DT": "inside", "NT": "inside", "DL": "inside"}
# team abbreviations in the snap counts and in older games -> ours
ABBR = {**winprob.ABBR_ALIAS, "HST": "HOU", "BLT": "BAL", "ARZ": "ARI", "CLV": "CLE", "SL": "LAR", "STL": "LAR", "LA": "LAR",
        "WAS": "WSH", "JAC": "JAX", "OAK": "LV", "SD": "LAC"}

# ------------------------------------------------------------------ who's named on a play
RE_PENALTY = re.compile(r"penalty on ([A-Z]{2,4})(?:-([^,]+))?,\s*([^,.]+)", re.I)
DROPBACK = ("pass", "sacked", "scrambles", "spiked")     # parse.nfl_actor's verbs for a dropback
# fouls only a defense commits, for the rare penalty whose team abbreviation matches neither side
DEF_FOULS = re.compile(r"^(defensive|roughing the passer|neutral zone|encroachment|illegal contact)", re.I)
NAME = r"([A-Z][\w'-]*\.\s?(?:St\. ?)?[A-Z][\w'-]+(?: (?:Jr|Sr|II|III|IV|V)\b\.?)?)"
RE_KICKER = {"fg": r"^\s*(?:\([^)]*\)\s*)*(.+?)\s+\d+\s+[yY](?:ar)?d", "punt": NAME + r"\s+punts\b", "kickoff": NAME + r"\s+kicks\b",
             "xp": NAME + r"\s+(?:extra point|Extra Point) is"}
RE_RETURN = r"\. " + NAME + r" (?:pushed ob|ran ob|to|for|MUFFS)\b"


def _side(team: str, off: str | None, de: str | None, foul: str) -> str:
    t = winprob.ABBR_ALIAS.get(team.upper(), team.upper())
    if off and t == off:
        return "off"
    if de and t == de:
        return "def"
    return "def" if DEF_FOULS.match(foul.strip()) else "off"


def penalty(text: str, off: str | None, de: str | None) -> tuple[str | None, str | None, str | None]:
    """For a play wiped out by a penalty: (what the quarterback did, whose foul it was, the name of the player who
    acted). The action is "dropback", "run", or None when the text has no play before the flag (a dead-ball foul).
    Whose foul: "defense", "own" (the player who acted), "offense" (a teammate), "offsetting", "presnap", or None when
    every foul was declined (the play stands). ``off`` and ``de`` are the two teams' abbreviations."""
    text = text or ""
    hits = list(RE_PENALTY.finditer(text))
    if not hits:
        return None, None, None
    pre = text[:hits[0].start()]
    if "REVERSED." in pre:
        pre = pre.split("REVERSED.", 1)[-1]
    body = parse.LEAD.sub("", parse.NOISE.sub("", parse.LEAD.sub("", pre))).strip()
    m = parse.nfl_actor(body)
    actor = m.group(1) if m else None
    action = None if not m else "dropback" if m.group(2) in DROPBACK else "run"
    fouls = []
    for k, h in enumerate(hits):
        seg = text[h.start():hits[k + 1].start() if k + 1 < len(hits) else len(text)].lower()
        if "declined" in seg or "superseded" in seg:
            continue
        if "offsetting" in seg:
            return action, "offsetting", actor
        fouls.append((_side(h.group(1), off, de, h.group(3)), (h.group(2) or "").strip()))
    if not fouls:
        return action, None, actor
    if action is None:
        return None, "presnap", None
    sides = {s for s, _ in fouls}
    if sides == {"def"}:
        return action, "defense", actor
    if sides == {"off"}:
        own = actor is not None and all(p and parse.text_key(p) == parse.text_key(actor) for _, p in fouls)
        return action, "own" if own else "offense", actor
    return action, "offsetting", actor     # one foul on each side, both enforced


def quarterback(P: pd.DataFrame, games: pd.DataFrame, qbs: set | None = None) -> pd.DataFrame:
    """The quarterback's job on every play, on ``P``'s index: ``qb_id`` and ``job`` (one of ``QB_JOBS``), both missing
    when no quarterback acted. ``qbs`` are the players who count as quarterbacks: by default ``qb.quarterbacks`` in ``P``
    (a running back's trick pass doesn't make him one)."""
    g = games.assign(event_id=games["event_id"].astype(str)).drop_duplicates("event_id").set_index("event_id")
    ev = P["event_id"].astype(str)
    alias = lambda a: winprob.ABBR_ALIAS.get(a, a)      # noqa: E731
    abbr_h, abbr_a = ev.map(g["home_abbr"]).map(alias), ev.map(g["away_abbr"]).map(alias)
    is_home = (P["off"].astype(str) == ev.map(g["home_id"].astype(str))).to_numpy()
    off_abbr, def_abbr = np.where(is_home, abbr_h, abbr_a), np.where(is_home, abbr_a, abbr_h)
    who = lambda c: P[c].astype(object).where(P[c].notna(), None).to_numpy()      # noqa: E731
    flag = lambda c: P[c].fillna(False).astype(bool).to_numpy()      # noqa: E731
    passer, rusher, kind, text = who("passer_id"), who("rusher_id"), who("kind"), P["text"].fillna("").to_numpy()
    if qbs is None:
        qbs = qb.quarterbacks(P[(P["kind"] == "pass") & P["passer_id"].notna()])
    # names in the text -> athlete id, within a team's game, for plays the parser didn't tag (penalties)
    ids = {}
    for name_c, id_c in (("rusher", "rusher_id"), ("passer", "passer_id")):
        d = P.loc[P[id_c].notna(), ["event_id", "off", name_c, id_c]].drop_duplicates(["event_id", "off", name_c])
        ids.update({(str(e), str(o), n): a for e, o, n, a in d.itertuples(index=False)})
    ev, off = ev.to_numpy(), P["off"].astype(str).to_numpy()
    sack, scr, dead, no_play = flag("sack"), flag("scramble"), flag("kneel") | flag("spike"), flag("no_play")
    qb_id, job = np.full(len(P), None, dtype=object), np.full(len(P), None, dtype=object)
    for j in range(len(P)):
        if dead[j]:
            continue
        if no_play[j] or kind[j] == "penalty":
            action, foul, actor = penalty(text[j], off_abbr[j], def_abbr[j])
            if foul is not None:
                a = passer[j] or rusher[j] or ids.get((ev[j], off[j], actor))
                if foul in ("defense", "own") and a is not None and (a in qbs or action == "dropback"):
                    qb_id[j], job[j] = a, "qb_flag"
                continue
        if kind[j] == "pass" and passer[j] is not None:
            qb_id[j], job[j] = passer[j], "sack" if sack[j] else "scramble" if scr[j] else "pass"
        elif kind[j] == "rush" and rusher[j] in qbs:
            qb_id[j], job[j] = rusher[j], "qb_run"
    return pd.DataFrame({"qb_id": qb_id, "job": job}, index=P.index)


def names(snaps: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Everyone who played in each game (snap counts first, then the box score): event_id, team_id, athlete_id, and
    the first and last names as ``parse.name_key`` has them, without accents."""
    n = pd.concat([snaps[["event_id", "team_id", "athlete_id", "name"]], box[["event_id", "team_id", "athlete_id", "name"]]])
    n = n.dropna().astype(str).drop_duplicates(["event_id", "team_id", "athlete_id"])
    k = [_key(x) for x in n["name"]]
    return n.assign(first=[x[0] for x in k], last=[x[1] for x in k]).drop(columns="name")


def _key(name: str) -> tuple[str, str]:
    return parse.name_key(unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode())


def box_ids(snaps: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """The snap counts with an ESPN id for players the id table doesn't have yet (about 1 in 1,000 snaps, mostly
    rookies), by name from their team's box scores."""
    lost = snaps["athlete_id"].str.startswith("pfr:")
    b = box[["team_id", "name", "athlete_id"]].dropna().astype(str).drop_duplicates()
    ids = {(t, _key(n)): a for t, n, a in b.itertuples(index=False)}
    new = [ids.get((t, _key(n)), a) for t, n, a in snaps.loc[lost, ["team_id", "name", "athlete_id"]].itertuples(index=False)]
    return snaps.assign(athlete_id=snaps["athlete_id"].mask(lost, pd.Series(new, index=snaps.index[lost], dtype=object)))


def find(plays: pd.DataFrame, team: str, rx: str, who: pd.DataFrame, job: str) -> pd.DataFrame:
    """The player ``rx`` captures in each play's text, matched by name to the ``team`` column's players in that game.
    Without an exact match, the same initial and the end of the last name will do ("J.Romo" is John Parker Romo)."""
    a = plays["text"].str.extract(rx)[0].str.strip()
    s, a = plays.loc[a.notna(), ["event_id", "i", team]], a[a.notna()]
    k = [parse.text_key(x) if "." in x else parse.name_key(x) for x in a]
    s = s.assign(ini=[x[0] for x in k], end=[x[1] for x in k])
    s = s.merge(who, left_on=["event_id", team], right_on=["event_id", "team_id"])
    fit = [2 if n == e and f.startswith(i) else 1 if f[:1] == i[:1] and e and n and (n.endswith(e) or e.endswith(n)) else 0
           for i, e, f, n in zip(s["ini"], s["end"], s["first"], s["last"])]
    s = s.assign(fit=fit).sort_values("fit", ascending=False, kind="stable")
    s = s[s["fit"] > 0].drop_duplicates(["event_id", "i"]).sort_values(["event_id", "i"])
    return s[["event_id", "i", "team_id", "athlete_id"]].assign(job=job)


# ------------------------------------------------------------------ plays, credits, and snaps
def scrimmage(W: pd.DataFrame, P: pd.DataFrame, games: pd.DataFrame, qbs: set | None = None) -> pd.DataFrame:
    """``swings.grade``'s plays with what each was: the offense's change ``d`` (a run or pass on 4th down is measured
    from the chance of going for it), ``n`` (its leverage, in average plays), ``unit`` (a snap that counts for the
    offense and defense: not a kick, a kneel, a spike, or the last snap of a half), and the quarterback's job."""
    cols = ["event_id", "i", "season", "def", "home_id", "kind", "down", "yl100", "pts_off", "text", "target_id", "rusher_id", "sack",
            "no_play", "kneel", "spike", "pen_player", "pen_player_id", "pen_team", "pen_status"]
    p = P[cols].assign(event_id=P["event_id"].astype(str), **quarterback(P, games, qbs))
    Q = W.merge(p, on=["event_id", "i"], how="left", validate="one_to_one")
    Q["def"], Q["text"] = Q["def"].astype(str), Q["text"].fillna("").astype(str)
    for c in ("sack", "no_play", "kneel", "spike"):
        Q[c] = Q[c].fillna(False).astype(bool)
    went = Q["wp_go"].notna() & (Q["kind"].isin(["pass", "rush"]) | Q["job"].notna())
    Q["d"] = Q["wp_after"] - np.where(went, Q["wp_go"], Q["wp"])
    Q["n"] = Q["lev"] / AVG_LEV
    Q["cut"] = Q["after_kind"].isin(["half_end", "period_end", "gap"])
    Q["unit"] = Q["kind"].isin(["pass", "rush", "penalty"]) & ~Q["cut"] & ~Q["kneel"] & ~Q["spike"]
    return Q


def check_text(C: pd.DataFrame, box: pd.DataFrame, least=0.7) -> dict:
    """Sacks and passes defended (breakups and interceptions) credited from the play text, as a share of the box score's.
    Prints a warning under ``least``, since a wording change in the text can drop names without an error."""
    n = C.groupby("role")["share"].sum()
    got = {"sacks": n.get("sack", 0), "pd": n.get("pd", 0) + n.get("int", 0)}
    out = {k: got[k] / box[k].sum() for k in got if k in box and box[k].sum() > 0}
    for k, v in out.items():
        if v < least:
            print(f"  WARNING: the play text names a defender on only {v:.0%} of the box score's {k}")
    return out


def named(Q: pd.DataFrame, P: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Players named on the snaps that count: event_id, i, side, athlete_id, job, and share. When the shares on a play
    add up to more than all of it (a strip sack), they're scaled to fit."""
    u = Q[Q["unit"]]
    play = ~u["no_play"]
    parts = [("off", u[u["job"].notna()], "qb_id", None),
             ("off", u[play & (u["kind"] == "rush") & u["job"].isna()], "rusher_id", "rush"),
             ("off", u[play & (u["kind"] == "pass") & ~u["sack"]], "target_id", "target")]
    fl = u[(u["pen_status"] == "accepted") & (u["no_play"] | (u["kind"] == "penalty"))]
    parts += [(s, fl[fl["pen_team"].astype(str) == fl[s]], "pen_player_id", "flag") for s in ("off", "def")]
    out = [d.loc[d[c].notna(), ["event_id", "i"]].assign(side=s, athlete_id=d[c].astype(str), job=j or d["job"], part=1.0)
           for s, d, c, j in parts]
    C = defenders.credits(P, box)
    check_text(C, box)
    C = C[(C["role"] != "tkl") | C["made"]]
    out.append(pd.DataFrame({"event_id": C["event_id"].astype(str), "i": C["i"], "side": "def", "athlete_id": C["athlete_id"],
                             "job": "d_" + C["role"].replace("tkl", "stop"), "part": C["share"]}))
    C = pd.concat(out, ignore_index=True)
    C["share"] = C.pop("part") * C["job"].map(SHARES)
    C["share"] /= C.groupby(["event_id", "i", "side"])["share"].transform("sum").clip(lower=1.0)
    return C


def flagged(Q: pd.DataFrame, who: pd.DataFrame) -> pd.DataFrame:
    """``Q`` with an id for flagged players the box score doesn't list, mostly linemen, by name from ``names``."""
    d = Q[Q["pen_player"].notna() & Q["pen_player_id"].isna()]
    d = d.assign(text=d["pen_player"].astype(str), pen_team=d["pen_team"].astype(str))
    f = find(d, "pen_team", r"(.+)", who, "flag").set_index(["event_id", "i"])["athlete_id"]
    new = pd.Series(f.reindex(pd.MultiIndex.from_frame(Q[["event_id", "i"]])).to_numpy(), index=Q.index, dtype=object)
    return Q.assign(pen_player_id=Q["pen_player_id"].astype(object).where(Q["pen_player_id"].notna(), new))


def kicking(Q: pd.DataFrame, K: pd.DataFrame, P: pd.DataFrame, games: pd.DataFrame, who: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Special teams: the change on every kick, once from each team's side (event_id, i, team_id, x in percentage
    points, n in average plays), and the players named on them (the same rows, with athlete_id, job, and share).

    A field goal is the make (or miss) minus the usual chance from that distance, times what was riding on it; the
    defense's side isn't graded. Punts are measured against the average punt from that yard line, and kickoffs against
    the average start."""
    z = lambda yl: (yl.to_numpy(float) - 50) / 10      # noqa: E731
    live = Q[(Q["kind"] == "special") & ~Q["no_play"]]
    f = live[live["up3"].notna()]
    d10 = (f["yl100"].to_numpy(float) + 18 - 40) / 10
    p = 1 / (1 + np.exp(-(FG[0] + FG[1] * d10 + FG[2] * d10 ** 2)))
    stake = (f["up3"] - f["miss"]).clip(lower=0)
    f = f.assign(x=100 * ((f["pts_off"] >= 3) - p) * stake, n=stake / AVG_LEV)
    t = P.loc[P["text"].fillna("").str.contains("extra point is", case=False), ["event_id", "i", "off", "def", "text"]]
    t = t.assign(event_id=t["event_id"].astype(str), off=t["off"].astype(str), **{"def": t["def"].astype(str)})
    how = t["text"].str.extract(r"extra point is (good|no good|blocked)", flags=re.I)[0].str.lower()
    t = pd.merge_asof(t.assign(good=how == "good")[how.notna()].sort_values("i"), Q[["event_id", "i", "lev"]].sort_values("i"),
                      on="i", by="event_id").dropna(subset=["lev"])
    t = t.assign(x=100 * (t["good"] - XP) * t["lev"], n=t["lev"] / AVG_LEV)
    u = live[~live["cut"] & live["text"].str.contains(r"\bpunts\b")]
    v = z(u["yl100"])
    u = u.assign(x=100 * (u["d"] - u["lev"] * (PUNT[0] + PUNT[1] * v + PUNT[2] * v ** 2 + PUNT[3] * v ** 3)))
    g = games.assign(event_id=games["event_id"].astype(str)).drop_duplicates("event_id").set_index("event_id")
    k = K.merge(P[["event_id", "i", "text"]].assign(event_id=P["event_id"].astype(str)), on=["event_id", "i"])
    h, a = k["event_id"].map(g["home_id"].astype(str)), k["event_id"].map(g["away_id"].astype(str))
    k = k.assign(kicks=np.where(k["recv"] == h, a, h), x=-100 * k["d"], n=k["lev"] / AVG_LEV)

    cols = ["event_id", "i", "team_id", "x", "n"]
    rows, C = [], []
    for d, job, us, them in ((u, "punt", "off", "def"), (k, "kickoff", "kicks", "recv")):
        rows += [d.rename(columns={us: "team_id"})[cols], d.assign(x=-d["x"]).rename(columns={them: "team_id"})[cols]]
        ret = job.replace("punt", "punt_return").replace("kickoff", "kick_return")
        back = d[~d["text"].str.contains("touchback|fair catch", case=False)]
        C += [find(d, us, RE_KICKER[job], who, job), find(back, them, RE_RETURN, who, ret)]
    R = pd.concat(rows, ignore_index=True)
    C = pd.concat(C, ignore_index=True).merge(R, on=["event_id", "i", "team_id"])
    # kicks only the kicker answers for
    own = [find(d, team, RE_KICKER[job], who, job).merge(d[["event_id", "i", "x", "n"]], on=["event_id", "i"])
           for d, job, team in ((f, "fg", "off"), (t, "xp", "off"), (t, "xp", "def"))]     # a pick six is the defense's try
    C = pd.concat([C, pd.concat(own).drop_duplicates(["event_id", "i", "job"])], ignore_index=True)
    return R, C.assign(share=C["job"].map(SHARES))


def snap_counts(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """Everyone who played in each finished game of one season: event_id, team_id, athlete_id, name, grp (position
    group), spot (T, G, or C for a lineman, "edge" or "inside" for a pass rusher, "" for anyone else), snaps, and his share
    of the team's snaps on offense, defense, and special teams (off, def, st). A game whose counts aren't posted yet borrows each team's latest game."""
    from .roster import _file
    fresh = season >= current_season()
    s = pd.read_parquet(_file("snap_counts", f"snap_counts_{season}.parquet", fresh))
    who = pd.read_parquet(_file("players", "players.parquet", fresh=True), columns=["pfr_id", "espn_id", "position", "pff_position"])
    who = who.dropna(subset=["pfr_id"]).sort_values("espn_id").drop_duplicates("pfr_id").set_index("pfr_id")
    ids = who["espn_id"].dropna()
    espn = pd.to_numeric(s["pfr_player_id"].map(ids), errors="coerce").astype("Int64").astype("string")
    s["athlete_id"] = espn.fillna("pfr:" + s["pfr_player_id"].astype("string")).astype(str)
    pos = s["position"].astype("string").str.split("/").str[0].str.upper()
    s["grp"] = pos.map(GROUP).fillna("OTH").astype(str)
    # Some linemen are only "OL" in a game, and an edge rusher can be an "LB". A lineman's own game comes first, then the
    # spot he usually played that season, then the player table. For a defender, the player table knows best.
    here = pos.map(SPOT)
    usual = here.groupby(s["pfr_player_id"]).transform(lambda v: v.mode().iloc[0] if v.notna().any() else None)
    table, listed = (s["pfr_player_id"].map(who[c]).map(SPOT) for c in ("pff_position", "position"))
    ol, front = s["grp"] == "OL", s["grp"].isin(["DL", "LB"])
    s["spot"] = here.fillna(usual).fillna(table).fillna(listed).where(ol, table.fillna(usual).fillna(listed))
    s["spot"] = s["spot"].where((ol & s["spot"].isin(["T", "G", "C"])) | (front & s["spot"].isin(list(blocking.BEATEN))), "").astype(str)
    # three Super Bowls list each team's players under the other team: go by who they played for all season
    usual = s.groupby("athlete_id")["team"].agg(lambda t: t.mode().iloc[0])
    swapped = (s["athlete_id"].map(usual) == s["opponent"]).groupby([s["pfr_game_id"], s["team"]]).transform("mean") > 0.5
    s["team"] = s["team"].where(~swapped, s["opponent"])
    team = lambda a: ABBR.get(a, a)      # noqa: E731
    s["key"] = s["pfr_game_id"].str[:8] + s["team"].map(team)
    G = games[games["season"] == season]
    day = pd.to_datetime(G["date"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y%m%d")
    T = pd.concat([pd.DataFrame({"event_id": G["event_id"].astype(str), "team_id": G[f"{h}_id"].astype(str),
                                 "key": day + G[f"{h}_abbr"].map(team), "day": day}) for h in ("home", "away")])
    s = s.rename(columns={"player": "name", "offense_pct": "off", "defense_pct": "def", "st_pct": "st"})
    s["snaps"] = s[["offense_snaps", "defense_snaps", "st_snaps"]].fillna(0).sum(axis=1).astype(int)
    cols = ["athlete_id", "name", "grp", "spot", "snaps", "off", "def", "st"]
    s = s[s["snaps"] > 0]
    out = T.merge(s[["key"] + cols], on="key")
    late = T[~T["key"].isin(out["key"])]
    fill = []
    for r in late.itertuples():
        d = out[(out["team_id"] == r.team_id) & (out["day"] < r.day)]
        if len(d):
            fill.append(d[d["day"] == d["day"].max()].assign(event_id=r.event_id))
    if len(late):
        print(f"  WPA: {len(late)} of {len(T)} team games in {season} have no snap counts yet")
    return pd.concat([out] + fill, ignore_index=True)[["event_id", "team_id"] + cols].fillna({"off": 0.0, "def": 0.0, "st": 0.0})


# ------------------------------------------------------------------ one season
def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Weighted ridge, solved in the (smaller) space of the rows."""
    A = (X / pen) @ X.T + np.diag(1 / w)
    return X.T @ np.linalg.solve(A, y) / pen


def strengths(U: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Each team's offense and defense, in percentage points of win probability per average play above the league,
    from every unit's games (event_id, off, def, x, n), adjusted for who it played."""
    t = pd.Index(sorted(set(U["off"]) | set(U["def"])))
    X = np.zeros((len(U), 2 * len(t)))
    r = np.arange(len(U))
    X[r, t.get_indexer(U["off"])] = 1
    X[r, len(t) + t.get_indexer(U["def"])] = 1
    y = (U["x"] / U["n"]).to_numpy()
    w = U["n"].to_numpy()
    b = _ridge(X, y - np.average(y, weights=w), w, np.full(2 * len(t), SCHED * w.mean()))
    return pd.Series(b[:len(t)], index=t), pd.Series(b[len(t):], index=t)


def together(U: pd.DataFrame, S: pd.DataFrame, r: dict[str, pd.Series], pull: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Each player's rate after a ridge regression of every unit's game on who played in it, by share of snaps. Each
    player starts at his own steadied rate (``r``, by side), and ``pull`` average plays hold him there."""
    U = U.reset_index(drop=True)
    X = []
    for side, sg in (("off", 1.0), ("def", -1.0)):
        s = S[S["side"] == side]
        row = pd.Series(U.index, index=pd.MultiIndex.from_frame(U[["event_id", side]]))
        at = row.reindex(pd.MultiIndex.from_frame(s[["event_id", "team_id"]])).to_numpy(float)
        who = r[side].index.get_indexer(s["athlete_id"])
        ok = ~np.isnan(at) & (who >= 0)
        x = np.zeros((len(U), len(r[side])))
        x[at[ok].astype(int), who[ok]] = sg * s["sn"].to_numpy()[ok]
        X.append(x)
    X = np.concatenate(X, axis=1)
    y, w = (U["x"] / U["n"]).to_numpy(), U["n"].to_numpy()
    start = np.concatenate([r["off"], r["def"]])
    e = y - X @ start
    b = start + _ridge(X, e - np.average(e, weights=w), w, np.concatenate([pull["off"], pull["def"]]))
    k = len(r["off"])
    return {"off": pd.Series(b[:k], index=r["off"].index), "def": pd.Series(b[k:], index=r["def"].index)}


def player_games(P: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, snaps: pd.DataFrame, model=None, ep_model=None,
                 qbs: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One season's credit before any comparison. Player games: event_id, team_id, athlete_id, side ("off", "def",
    "st"), grp (the position group, or the job on special teams), sn (share of the unit's snaps), n (average plays he was
    out there for), x (his credit, in percentage points of win probability, against the opponent's usual), own (the part of x from plays that
    name him), spot, and passes (how much of the offense's game was passes). Unit games: event_id, off, def, x, n."""
    box = box.assign(event_id=box["event_id"].astype(str), team_id=box["team_id"].astype(str), athlete_id=box["athlete_id"].astype(str))
    W, K = swings.grade(P, games, model, ep_model)
    who = names(snaps, box)
    Q = flagged(scrimmage(W, P, games, qbs), who)
    u = Q[Q["unit"]].assign(x=lambda d: 100 * d["d"])
    U = u.groupby(["event_id", "off", "def"])[["x", "n"]].sum().reset_index()
    o, de = strengths(U)
    # every play from both sides, against what the opponent usually allows
    V = pd.concat([u.assign(side="off", team_id=u["off"], x=u["x"] - u["def"].map(de) * u["n"]),
                   u.assign(side="def", team_id=u["def"], x=-u["x"] + u["off"].map(o) * u["n"])])[["event_id", "i", "side", "team_id", "x", "n"]]
    C = named(Q, P, box)
    own = (C["job"] == "flag") & (C["side"] == "off") & C["athlete_id"].isin(snaps.loc[snaps["grp"] == "OL", "athlete_id"])
    C["share"] = C["share"].mask(own, SHARES["ol_flag"])
    C = C.merge(V, on=["event_id", "i", "side"])
    R, C2 = kicking(Q, K, P, games, who)
    C = pd.concat([C, C2.assign(side="st")], ignore_index=True)
    C["cr"] = C["share"] * C["x"]
    V = pd.concat([V, R.assign(side="st")], ignore_index=True)
    key = ["event_id", "team_id", "side"]
    tot = V.groupby(key).agg(X=("x", "sum"), N=("n", "sum"), plays=("i", "size")).reset_index()
    kicks = C["job"].isin(["fg", "xp"])            # these never were part of the unit's total
    tot = tot.merge(C[~kicks].groupby(key)["cr"].sum().rename("used").reset_index(), on=key, how="left").fillna({"used": 0.0})

    S = pd.concat([snaps[snaps[s] > 0].assign(side=s, sn=snaps[s])[key + ["athlete_id", "grp", "sn"]] for s in ("off", "def", "st")])
    # a named player the snap counts missed gets the share of plays he's named on
    by = C[C["side"] != "st"].groupby(key + ["athlete_id"]).agg(cr=("cr", "sum"), k=("i", "nunique")).reset_index()
    miss = by.merge(S[key + ["athlete_id"]], on=key + ["athlete_id"], how="left", indicator=True)
    miss = miss[miss["_merge"] == "left_only"].merge(tot[key + ["plays"]], on=key)
    pos = snaps.drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["grp"]
    S = pd.concat([S, miss.assign(sn=(miss["k"] / miss["plays"]).clip(upper=1), grp=miss["athlete_id"].map(pos).fillna("OTH"))[S.columns]])
    S = S.merge(tot, on=key).merge(by.drop(columns="k"), on=key + ["athlete_id"], how="left").fillna({"cr": 0.0})
    # what's left of the unit's change goes to its pool, by snaps
    w = S["sn"].where(pd.Series([g in POOL[s] for g, s in zip(S["grp"], S["side"])], index=S.index), 0.0)
    all_w = w.groupby([S[c] for c in key]).transform("sum")
    S["x"] = S["cr"] + np.where(all_w > 0, (S["X"] - S["used"]) * w / all_w.where(all_w > 0, 1.0), 0.0)
    S["n"] = S["sn"] * S["N"]
    st = S["side"] == "st"
    S = S[~st | (w > 0)].assign(grp=lambda d: d["grp"].where(d["side"] != "st", "cover"))
    J = C[C["side"] == "st"].groupby(key + ["athlete_id", "job"])[["cr", "n"]].sum().reset_index().rename(columns={"cr": "x", "job": "grp"})
    spot = snaps.drop_duplicates(["event_id", "athlete_id"]).set_index(["event_id", "athlete_id"])["spot"]
    S["spot"] = spot.reindex(pd.MultiIndex.from_frame(S[["event_id", "athlete_id"]])).fillna("").to_numpy()
    mix = u.assign(p=(u["kind"] == "pass") * u["n"]).groupby(["event_id", "off"])[["p", "n"]].sum()
    S["passes"] = (mix["p"] / mix["n"]).reindex(pd.MultiIndex.from_frame(S[["event_id", "team_id"]])).to_numpy()
    S["own"] = S["cr"]
    J = J.assign(own=J["x"], spot="", passes=np.nan)
    cols = key + ["athlete_id", "grp", "sn", "n", "x", "own", "spot", "passes"]
    return pd.concat([S[cols], J.assign(sn=0.0)[cols]], ignore_index=True), U


def linemen(S: pd.DataFrame, line: pd.DataFrame) -> pd.Series:
    """Every offensive lineman's rate, by athlete_id, in percentage points per average play: what he adds to a pass and a
    run (``line``, from blocking.ratings) in the mix his offense ran, plus his penalties and any other plays that name
    him. Both parts are against the average tackle, guard, or center."""
    d = S[(S["side"] == "off") & (S["grp"] == "OL") & (S["n"] > 0)]
    on = line.reindex(d["athlete_id"]).fillna(0.0)
    p = d["passes"].to_numpy()
    d = d.assign(block=100 * AVG_LEV * d["n"] * (p * on["pass"].to_numpy() + (1 - p) * on["run"].to_numpy()))
    g = d.groupby("athlete_id").agg(block=("block", "sum"), own=("own", "sum"), n=("n", "sum"), spot=("spot", lambda v: v.mode().iloc[0]))
    avg = g.groupby("spot")[["block", "own", "n"]].transform("sum")
    return g["block"] / g["n"] - avg["block"] / avg["n"] + (g["own"] - avg["own"] / avg["n"] * g["n"]) / (g["n"] + PAD["OL"])


def rates(S: pd.DataFrame, U: pd.DataFrame, post: set = frozenset(), line: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each player's season on each side: grp, n (average plays), raw (his credit above the average player at his
    position, in percentage points per average play), and r (after ``PAD`` and ``together``), by side and athlete_id.
    ``post``: the part of n times r that comes from those games (event ids), his own plays in them plus what
    ``together`` adds for each play. ``line``: blocking.ratings, for ``linemen``."""
    # one position a season on offense and defense; on special teams each job has its own average
    S = S.assign(grp=S["grp"].where(S["side"] == "st", S.groupby(["side", "athlete_id"])["grp"].transform("first")))
    late = S["event_id"].astype(str).isin(post)
    b = S.assign(late_x=S["x"].where(late, 0.0), late_n=S["n"].where(late, 0.0))
    b = b.groupby(["side", "athlete_id", "grp"])[["x", "n", "late_x", "late_n"]].sum().reset_index()
    g = b.groupby(["side", "grp"])
    avg = g["x"].transform("sum") / g["n"].transform("sum")
    b["over"], b["late"] = b["x"] - avg * b["n"], b["late_x"] - avg * b["late_n"]
    b["grp"] = b["grp"].where(b["side"] != "st", "st")
    b = b[b["n"] > 0].groupby(["side", "athlete_id"]).agg(grp=("grp", "first"), over=("over", "sum"), n=("n", "sum"),
                                                          late=("late", "sum"), late_n=("late_n", "sum"))
    side = b.index.get_level_values(0).to_series(index=b.index)
    as_ = b["grp"].where(b["grp"].isin(list(PAD)), side.map({"off": "WR", "def": "DB"}))     # a kicker's trick play, say
    b["raw"] = b["over"] / b["n"]
    b["r"] = b["over"] / (b["n"] + as_.map(PAD))
    own = b["r"].copy()
    if line is not None:
        ol = linemen(S, line)
        at = b.index[(side == "off") & b.index.get_level_values(1).isin(ol.index) & (b["grp"] == "OL")]
        b.loc[at, "r"] = ol.reindex(at.get_level_values(1)).to_numpy()
        own[at], b.loc[at, "late"] = 0.0, 0.0           # his rate covers the whole season: the postseason's part goes by plays
    r = together(U, S, {s: b.loc[s, "r"] for s in ("off", "def")}, {s: as_.map(PULL).loc[s] for s in ("off", "def")})
    b.loc["off", "r"], b.loc["def", "r"] = r["off"].to_numpy(), r["def"].to_numpy()
    b["post"] = b["late"] * b["n"] / (b["n"] + as_.map(PAD)) + b["late_n"] * (b["r"] - own)
    return b


COLS = ["athlete_id", "team_id", "name", "grp", "g", "snaps", "wpa", "post_g", "post_snaps", "post_wpa"]


def season_table(P: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, snaps: pd.DataFrame,
                 line: pd.DataFrame | None = None, **kw) -> pd.DataFrame:
    """One season's WPA (``COLS``): each player's position group, games, snaps, and wins above an average player, by
    team. A player traded during the season has one rate, times the plays he was out there for with each team. The
    totals cover every game, and ``post_g``, ``post_snaps``, and ``post_wpa`` are the postseason's part of them."""
    snaps = box_ids(snaps, box)
    S, U = player_games(P, games, box, snaps, **kw)
    post = set(games.loc[games["stype"] == 3, "event_id"].astype(str))
    b = rates(S, U, post, line)
    t = S.groupby(["side", "athlete_id", "team_id"])["n"].sum().reset_index()
    t["wpa"] = t["n"] * b["r"].reindex(pd.MultiIndex.from_frame(t[["side", "athlete_id"]])).to_numpy() / 100
    t = t.groupby(["athlete_id", "team_id"])["wpa"].sum().reset_index()
    who = snaps.groupby(["athlete_id", "team_id"]).agg(name=("name", "last"), grp=("grp", lambda g: g.mode().iloc[0]),
                                                       g=("event_id", "nunique"), snaps=("snaps", "sum")).reset_index()
    t = who.merge(t, on=["athlete_id", "team_id"], how="left").dropna(subset=["wpa"])
    late = snaps[snaps["event_id"].astype(str).isin(post)].groupby(["athlete_id", "team_id"]).agg(
        post_g=("event_id", "nunique"), post_snaps=("snaps", "sum")).reset_index()
    t = t.merge(late, on=["athlete_id", "team_id"], how="left")
    share = t["post_snaps"] / t.groupby("athlete_id")["post_snaps"].transform("sum")
    t["post_wpa"] = t["athlete_id"].map(b["post"].groupby("athlete_id").sum()) * share / 100
    t = t.fillna({"post_g": 0, "post_snaps": 0, "post_wpa": 0.0})
    return t.loc[~t["athlete_id"].str.startswith("pfr:"), COLS]


# ------------------------------------------------------------------ every season
def fingerprint() -> str:
    """Changes when the win probability model, the play parser, the lineups, or any rule here does, so past seasons get recomputed."""
    rules = repr((VERSION, parse.PARSE_VERSION, SHARES, POOL, AVG_LEV, PAD, PULL, SCHED, FG, XP, PUNT, swings.GO_PRIOR, blocking.RIDGE,
                  blocking.OTHER, blocking.DECAY, blocking.BEATEN, blocking.PRESSURE, blocking.PRESSURE_PAD, blocking.RUSHER_PAD))
    files = b"".join(f.read_bytes() for f in (winprob.WP_PATH, blocking.LINEUPS, blocking.PRESSURES) if f.exists())
    return hashlib.sha1(files + rules.encode()).hexdigest()[:12]


def lines(season: int, P: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, R: pd.DataFrame | None, B: pd.DataFrame | None):
    """blocking.ratings for one season, plus ``R`` (the lineups) and ``B`` (the pressures) with any season through this one
    that the files don't have yet, from snap counts."""
    R, B = ([] if d is None else [d] for d in (R, B))
    have = {int(s) for d in R for s in d["season"].unique()}
    for s in range(FIRST_SEASON, season + 1):
        p = P[P["season"] == s]
        if len(p) and s not in have:
            snaps = box_ids(snap_counts(s, games), box[box["season"] == s])
            R.append(blocking.rows(p, snaps))
            B.append(blocking.pressures(s, games, snaps, R[-1]))
    R, B = pd.concat(R, ignore_index=True), pd.concat([b for i, b in enumerate(B) if len(b) or not i], ignore_index=True)
    return blocking.ratings(R, B, season), R, B


def table(P: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """season and ``COLS`` for every season since FIRST_SEASON: past ones from history when they were built with the
    current model and rules, and this season (and any that are missing) from the plays."""
    fp, now = fingerprint(), current_season()
    cols = ["season", *COLS, "rules"]
    old = pd.read_parquet(HIST_FILE) if HIST_FILE.exists() else pd.DataFrame(columns=cols)
    old = old[old["rules"] == fp]
    qbs = qb.quarterbacks(P[(P["kind"] == "pass") & P["passer_id"].notna()])
    have = set(old["season"]) - {now}
    todo = [s for s in sorted(int(x) for x in P["season"].unique()) if FIRST_SEASON <= s <= now and s not in have]
    R, B = (pd.read_parquet(f) if f.exists() else None for f in (blocking.LINEUPS, blocking.PRESSURES))
    new = []
    for s in todo:
        snaps = snap_counts(s, games)
        line, R, B = lines(s, P, games, box, R, B)
        new.append(season_table(P[P["season"] == s], games, box[box["season"] == s], snaps, line, qbs=qbs).assign(season=s, rules=fp))
    out = pd.concat([d for d in (old, *new) if len(d)], ignore_index=True)[cols].astype(
        {"season": int, "g": int, "snaps": int, "wpa": float, "post_g": int, "post_snaps": int, "post_wpa": float})
    out[["wpa", "post_wpa"]] = out[["wpa", "post_wpa"]].round(4)
    done = out[out["season"] < now]
    if len(done) != len(old):
        done.sort_values(["season", "team_id", "athlete_id"]).to_parquet(HIST_FILE, index=False)
    return out.drop(columns="rules")
