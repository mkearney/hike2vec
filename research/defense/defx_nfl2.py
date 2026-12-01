"""Follow-ups: honest proxies for who sits, and checks on the hindsight gain."""
import os
import sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "defx_nfl.py")).read()
src = src.split("# ================================================================== 1.")[0] + \
      "# ======" + src.split("# ================================================================== 2.")[1].split('print("\\n--- defenders absent')[0]
exec(src)
sn["pct"] = sn["defense_pct"].astype(float)
tab = {k_: set(v["pfr_player_id"]) for k_, v in sn.groupby(["event_id", "team_id"])}
prev_game = {}
for (team, season), evs in SCHED.items():
    for a, b in zip(evs[:-1], evs[1:]):
        prev_game[(b, team)] = a


def missed_last(e, t, w):
    p = prev_game.get((e, t))
    if p is None or (p, t) not in tab:
        return set()
    return {x for x in w if x not in tab[(p, t)]}


hind = missing(sn, "pct", "pfr_player_id")
for lab, fn in (("hindsight: absent from the game (again)", None),
                ("pregame: missed the team's previous game", missed_last),
                ("pregame: Out/Doubtful, or missed the previous game", lambda e, t, w: OUT.get((e, t), set()) | missed_last(e, t, w)),
                ("pregame: Out/Doubtful, or missed previous and not listed Questionable",
                 lambda e, t, w: OUT.get((e, t), set()) | (missed_last(e, t, w) - QST.get((e, t), set())))):
    m = missing(sn, "pct", "pfr_player_id", absent=fn) if fn else hind
    TT = attach(m, ["miss"])
    if fn:
        j = hind.merge(m, on=["event_id", "team"], suffixes=("_h", "_p"))
        print(f"  corr with hindsight missing: {np.corrcoef(j['miss_h'], j['miss_p'])[0, 1]:.2f}", flush=True)
    run(lab, extra=dcol(["miss"]), T=TT)

# hindsight without the last regular-season week (teams resting starters)
TT = attach(hind, ["miss"])
last_wk = TT["stype"].eq(2) & TT["wk"].eq(TT["season"].map(lambda s: 18 if s >= 2021 else 17))
TT.loc[last_wk, ["a_miss", "b_miss"]] = 0.0
run("hindsight, zeroed in the final regular-season week", extra=dcol(["miss"]), T=TT)
