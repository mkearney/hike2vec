"""Trades (NFL only): the data behind the Trades tab, where readers build a trade and see what it does.

A trade is judged three ways, all in the browser from trades.json plus the game model (model.json, vectors.json).

* Strength. The game model already has two inputs that a trade moves. The first is the starting quarterback's value
  (qb.py). A quarterback who comes in starts if he rates higher than the starter, and a team that sends its starter
  away starts its best remaining quarterback. The second is healthy roster value (roster.py): the top TOP cap shares
  among the non-quarterbacks on the 53-man roster, minus the shares of players listed Out or Doubtful. Each team's
  list of shares is published so the page can recompute both sides. The change in each input moves the team vector,
  and the model gives new margins against every team and projected wins over 17 games.
* Cap. The contract's cap number for this season and next. A team that trades a player away keeps the signing bonus
  it already paid: every remaining prorated bonus amount lands on its cap now (dead money). The team that gets him
  takes the rest of each year's cap number (salary and other bonuses).
* Draft picks. Each team has its own picks for the next two drafts (pick ownership after earlier trades isn't in
  the data). Next year's slot comes from projected wins, worst first; the year after uses the middle of each round.
  A pick's value is what players taken at that slot went on to earn on their second contracts, as a percent of the
  cap: drafts DRAFTS, every pick, zero for a player who never signed one, smoothed across nearby slots.

Players come from ESPN's current rosters; contracts, weekly rosters, and injury reports from nflverse (roster._file).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import roster
from .roster import CAP, MIN_SHARE, OUT, ROSTER, TOP, _file

DRAFTS = range(2011, 2021)   # draft classes old enough to have signed second contracts
PICKS = 256                  # slots valued (seven rounds of 32, plus compensatory picks at the end)
ROUNDS = 7
COLS = ["id", "name", "pos", "age", "imp", "qb", "share", "on53", "out", "apy", "yrs", "cap0", "pro0", "dead", "cap1", "pro1"]


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if np.isnan(v) else v


def contract_years(season: int, c: pd.DataFrame | None = None) -> pd.DataFrame:
    """gsis_id -> cteam, apy, yrs, cap0/pro0 (this season's cap number and its prorated bonus), cap1/pro1 (next
    season's), dead (every prorated amount from this season on), for each active contract."""
    if c is None:
        c = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True),
                            columns=["gsis_id", "team", "is_active", "year_signed", "years", "apy", "season_history", "contract_history"])
    c = c[c["is_active"].fillna(False) & c["gsis_id"].notna() & c["apy"].notna()]
    rows = []
    for r in c.itertuples():
        by = {}
        for h in (r.season_history if r.season_history is not None else []):
            y = str(h.get("year") or "")
            if y.isdigit():
                by[int(y)] = (_num(h.get("cap_number")), _num(h.get("prorated_bonus")))
        ys, yrs = int(r.year_signed), int(r.years or 1)
        act = [h for h in (r.contract_history if r.contract_history is not None else [])
               if h.get("status") == "Active" and h.get("year_signed") == ys]
        ext = bool(act) and "Extension" in str(act[-1].get("contract_type") or "")
        end = ys + ext + max(yrs, 1) - 1
        if end < season:
            continue
        cap0, pro0 = by.get(season, (0.0, 0.0))
        cap1, pro1 = by.get(season + 1, (0.0, 0.0))
        dead = sum(p for y, (_, p) in by.items() if y >= season)
        rows.append((r.gsis_id, r.team, float(r.apy), end - season + 1, cap0, pro0, cap1, pro1, dead))
    return (pd.DataFrame(rows, columns=["gsis_id", "cteam", "apy", "yrs", "cap0", "pro0", "cap1", "pro1", "dead"])
            .drop_duplicates("gsis_id", keep="last").set_index("gsis_id"))


def pick_values(c: pd.DataFrame | None = None) -> list[float]:
    """Percent of the cap that players taken at each overall slot (1..PICKS) earned per year on their best contract
    after the rookie deal, averaged over DRAFTS (zero for players who never got one), smoothed and kept non-increasing."""
    if c is None:
        c = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True),
                            columns=["draft_year", "draft_overall", "contract_history"])
    c = c[c["draft_year"].isin(list(DRAFTS)) & c["draft_overall"].notna()]
    best: dict[tuple[int, int], float] = {}
    for r in c.itertuples():
        for h in (r.contract_history if r.contract_history is not None else []):
            ys, apy = h.get("year_signed"), h.get("apy")
            if ys is None or apy is None or np.isnan(ys) or np.isnan(apy) or ys < r.draft_year + 3:
                continue
            k = (int(r.draft_year), int(r.draft_overall))
            best[k] = max(best.get(k, 0.0), apy / CAP.get(int(ys), CAP[max(CAP)]))
    raw = np.array([np.mean([best.get((y, p), 0.0) for y in DRAFTS]) for p in range(1, PICKS + 1)]) * 100
    out = np.empty(PICKS)
    for i in range(PICKS):   # wider windows deeper in the draft, where single slots are noisy
        h = int(2 + 0.12 * i)
        out[i] = raw[max(0, i - h): i + h + 1].mean()
    return [round(float(v), 3) for v in np.minimum.accumulate(out)]


def draft_slots(rows: list[dict]) -> dict[str, int]:
    """Team -> next draft's slot within each round (1 = first): fewest projected wins first, then the smaller chance
    of winning it all."""
    order = sorted(rows, key=lambda r: (r.get("proj_w") or 0.0, r.get("p_sb") or 0.0))
    return {r["team"]: i + 1 for i, r in enumerate(order)}


def build(season: int, rost: pd.DataFrame, tab: pd.DataFrame, rows: list[dict], qb_value, contracts: pd.DataFrame | None = None, weekly: pd.DataFrame | None = None,
          injuries: pd.DataFrame | None = None, ids: pd.DataFrame | None = None) -> dict:
    """trades.json. ``rost``: ESPN rosters (team, id, name, pos, age, status); ``tab``: the players table
    (athlete_id and role impacts); ``rows``: ratings rows (team, proj_w, p_sb); ``qb_value``: ESPN id -> the quarterback model's value now. The other frames default to nflverse files."""
    if contracts is None:
        contracts = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True))
    if weekly is None:
        weekly = pd.read_parquet(_file("weekly_rosters", f"roster_weekly_{season}.parquet", True),
                                 columns=["team", "week", "status", "gsis_id", "espn_id", "position"])
    if injuries is None:
        try:
            injuries = pd.read_parquet(_file("injuries", f"injuries_{season}.parquet", True),
                                       columns=["team", "week", "gsis_id", "position", "report_status"])
        except Exception as e:   # preseason: no report yet
            print(f"  trades: no injury report ({e})")
            injuries = pd.DataFrame(columns=["team", "week", "gsis_id", "position", "report_status"])
    K = contract_years(season, contracts)
    # ESPN id <-> gsis id, from the weekly rosters and the player table
    m = weekly[["gsis_id", "espn_id"]] if ids is None else pd.concat([weekly[["gsis_id", "espn_id"]], ids], ignore_index=True)
    m = m.dropna()
    m = m.assign(id=pd.to_numeric(m["espn_id"], errors="coerce")).dropna(subset=["id"])
    gsis = m.assign(id=m["id"].astype("int64").astype(str)).drop_duplicates("id", keep="first").set_index("id")["gsis_id"]
    # the model's roster: the 53-man roster in each team's latest week, and that week's injury report
    last = weekly.groupby("team")["week"].transform("max")
    W = weekly[(weekly["week"] == last) & weekly["status"].isin(ROSTER)]
    on53 = set(W["gsis_id"].dropna())
    wk = W.drop_duplicates("team").set_index("team")["week"]
    inj = injuries[injuries["report_status"].isin(OUT)]
    inj = inj[inj["week"] == inj["team"].map(wk)]
    out_ids = set(inj["gsis_id"].dropna())
    sh = roster.shares_from(contracts)
    share = sh[sh["season"] == season].set_index("gsis_id")["share"]
    imp = pd.Series(0.0, index=tab.index)
    has = pd.Series(False, index=tab.index)
    for r in ("db", "rush", "tgt", "def"):
        if f"{r}_imp" in tab:
            imp = imp + tab[f"{r}_imp"].fillna(0.0)
            has = has | tab[f"{r}_imp"].notna()
    impact = pd.Series(imp.where(has).to_numpy(), index=tab["athlete_id"].astype(str)).groupby(level=0).first()
    teams_out: dict[str, list] = {}
    for team, d in rost.groupby("team"):
        lst = []
        for p in d.drop_duplicates("id").itertuples():
            pid = str(p.id)
            g = gsis.get(pid)
            k = K.loc[g] if g is not None and g in K.index else None
            if k is not None and not ("/" in str(k["cteam"]) or k["cteam"] == team):
                k = None   # a contract with another team's name on it is out of date
            is_qb = p.pos == "QB"
            v = impact.get(pid)
            lst.append([pid, p.name, p.pos, int(p.age) if pd.notna(p.age) else None,
                        None if v is None or pd.isna(v) else round(float(v), 2),
                        round(float(qb_value(pid)), 4) if is_qb else None,
                        None if is_qb else round(float(share.get(g, MIN_SHARE)) if g is not None else MIN_SHARE, 5),
                        int(g in on53) if g is not None else 0, int(g in out_ids) if g is not None else 0,
                        *([round(float(k["apy"]), 3), int(k["yrs"]), round(float(k["cap0"]), 3), round(float(k["pro0"]), 3),
                           round(float(k["dead"]), 3), round(float(k["cap1"]), 3), round(float(k["pro1"]), 3)] if k is not None else [None] * 7)])
        lst.sort(key=lambda x: -(x[11] or 0))
        teams_out[team] = lst
    slots = draft_slots(rows)
    return {"season": season, "cap": CAP.get(season), "top": TOP, "min_share": MIN_SHARE, "cols": COLS,
            "teams": teams_out, "slots": slots, "rounds": ROUNDS, "pick_value": pick_values(contracts)}
