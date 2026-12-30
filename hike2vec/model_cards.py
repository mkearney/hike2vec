"""Model cards: one compact card per model the site uses, shown on each league's Method page.

Every card follows one standard, shared with hoop2vec. Five sections, always in this order and with these labels:

* Purpose: one plain sentence on what the model produces.
* Performance: how the model was tested and how it did. Results are grouped by what they measure (probability:
  log loss, Brier score, calibration; classification: accuracy; regression: RMSE; ranking: AUC, rank correlation;
  betting: win rate, return). Each test names its method, period, and sample size. Benchmarks (betting lines,
  baselines, simpler models) and live tracking (forecasts locked before games) sit apart from the main results. A
  model with no out-of-sample test says so, and no model is called tested because a model built on it was.
* Method: the model type and what sets it apart (architecture, ensembles, regularization, constraints).
* Inputs: the history it learns from and its main input groups, in one line.
* Limitations: the caveat that matters most.

Version, last training run, update cadence, and version history sit outside the five sections.

Every card has a semantic version, MAJOR.MINOR.PATCH, worked out from its change log below:

* MAJOR: a new methodology, architecture, or redesign.
* MINOR: a meaningful improvement to the features, training, or modeling.
* PATCH: a bug fix or a small implementation correction.

Retraining on new data never changes a version, and neither does rewording a card. The last training run is shown on
its own: from artifacts/<league>/runs.json, which stamp() updates whenever a model is trained or backtested, or, for
models refit on every update (ratings, quarterback and player values), from the published data's own update time.

Performance numbers are read from the stored backtests when the cards are built, never typed in here. When a model
(or one of its inputs) changed after its backtest ran, the card says the results predate that version.

``python -m hike2vec site`` writes docs/<league>/data/models.json for every league (site.write). Standard library
only: the Pages deploy runs it without numpy or pandas.

To change a model: add a line to its change log (bump, date, leagues, what changed) and update the card's text if the
method changed. The version follows from the log.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAGUES = ("nfl", "cfb")
NFL, CFB, ALL = ("nfl",), ("cfb",), LEAGUES
RUNS = "runs.json"
LOCK_HOURS = 48   # hoop2vec bets.WINDOW_H for football: picks lock this long before kickoff

VERSIONING = ("MAJOR.MINOR.PATCH. Major: new method. Minor: better features or training. Patch: bug fix. "
              "Retraining doesn't change it.")
TESTING = ("Out-of-sample: scored on games the model never saw. Season-ahead: each season predicted by models trained "
           "on earlier seasons only, from data available the week before. Forward-chained: the same, one draft or class "
           "at a time. Live tracking: forecasts locked before each game.")

GROUPS = {"game": "Game forecasts", "ratings": "Team ratings", "players": "Quarterbacks and players",
          "post": {"nfl": "Playoffs", "cfb": "College Football Playoff"}, "prospects": "NFL draft prospects",
          "style": "Team style", "market": "Betting lines"}


# ------------------------------------------------------------------------ helpers
def by(lg: str, v):
    """Text that differs by league: a dict keyed by league or "*" (anything else is as is)."""
    if not isinstance(v, dict):
        return v
    for k in (lg, "*"):
        if k in v:
            return v[k]
    return None


def f4(x):
    return f"{x:.4f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def num(x):
    return f"{int(round(x)):,}"


def sgn(x, d=4):
    return f"{x:+.{d}f}".replace("-", "−")


def spct(x, d=1):
    return f"{100 * x:+.{d}f}%".replace("-", "−")


def span(a, b):
    return f"{a}–{b}" if a != b else f"{a}"


def seasons(a, b):
    return f"seasons {a}–{b}" if a != b else f"season {a}"


MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def stamp(*keys: str, when: dt.date | None = None):
    """Record today's date as the last run of ``keys`` (e.g. "game_models") in artifacts/<league>/runs.json.
    Called by the training and backtest steps; the daily and retrain workflows commit artifacts/<league>/."""
    from .config import ARTIFACTS, today
    f = ARTIFACTS / RUNS
    d = json.loads(f.read_text()) if f.exists() else {}
    for k in keys:
        d[k] = str(when or today())
    f.write_text(json.dumps(dict(sorted(d.items())), indent=1) + "\n")


class Ctx:
    """Everything a league's cards read: artifacts/<league>/ and the published docs/<league>/data/."""

    def __init__(self, lg: str, root: Path = ROOT):
        self.lg = lg
        self.art = root / "artifacts" / lg
        self.data = root / "docs" / lg / "data"
        self.root = root
        self._cache = {}

    def _load(self, p: Path):
        if p not in self._cache:
            try:
                self._cache[p] = json.loads(p.read_text())
            except (OSError, ValueError):
                self._cache[p] = None
        return self._cache[p]

    def A(self, name):
        return self._load(self.art / name)

    def D(self, name):
        return self._load(self.data / name)

    def run(self, key):
        return (self.A(RUNS) or {}).get(key)

    def updated(self):
        u = (self.D("meta.json") or {}).get("updated")
        return u[:10] if u else None

    def bt(self, sub="all"):
        """Game backtest subset: {model: metrics} (artifacts/<league>/backtest.json)."""
        return ((self.A("backtest.json") or {}).get("subsets") or {}).get(sub) or {}


# ------------------------------------------------------------------------ performance building blocks
# A card's "perf" is {"kind", "groups", "eval", "text", "also", "bench", "live"}:
#   kind    oos (out-of-sample), partial (part of the output tested out of sample), insample, or none
#   groups  the main results, grouped by what they measure: [{"g": "Probability", "tiles": [{"k", "v", "h"}]}]
#   eval    how they were tested: {"method", "period", "n", "run"}
#   text    one line on what was or wasn't tested, when the kind needs it
#   also    other results from the same test
#   bench   benchmarks, apart from the results: {"metric", "rows": [{"k", "v", "ours", "x"}]}
#   live    live tracking: forecasts locked before each game
H_LL = "Lower is better. A coin flip scores 0.6931."
H_BRIER = "Squared error of the win probability. Lower is better. A coin flip scores 0.25."
H_ACC = "Share of games the favorite won (ties left out)."
H_RMSE = "Root mean squared error of the predicted margin, in points."
H_ECE = "Average gap between predicted and actual win rates, in percentage points. Lower is better."
H_AUC = "1 is perfect, 0.5 is chance."
BREAK_EVEN = 110 / 210   # win rate that breaks even at −110


def T(k, v, h=None):
    return {"k": k, "v": v, **({"h": h} if h else {})}


def G(g, *tiles):
    return {"g": g, "tiles": list(tiles)}


def B(k, v, ours=None, x=None):
    """A benchmark row: its value, ours on the same games when they aren't the main result's games, and a note in
    parentheses (sample size, or the difference with its interval)."""
    return {"k": k, "v": v, **({"ours": ours} if ours else {}), **({"x": x} if x else {})}


def ci(d, lo, hi):
    """Difference with its 95 percent interval, model minus benchmark."""
    return f"{sgn(d)}, 95% CI {sgn(lo)} to {sgn(hi)}"


def bench(metric, rows):
    return {"metric": metric, "rows": rows} if rows else None


def game_groups(m: dict, rmse=True) -> list[dict]:
    out = [G("Probability", T("Log loss", f4(m["log_loss"]), H_LL), T("Brier score", f4(m["brier"]), H_BRIER)),
           G("Classification", T("Accuracy", pct(m["accuracy"]), H_ACC))]
    if rmse and m.get("rmse") is not None:
        out.append(G("Regression", T("Margin RMSE", f"{m['rmse']:.1f}", H_RMSE)))
    return out


def game_eval(c: Ctx, key: str, method="Season-ahead backtest") -> dict | None:
    allm = c.bt("all").get(key)
    if not allm:
        return None
    s = (c.A("backtest.json") or {}).get("seasons")
    return {"method": method, "period": seasons(*s) if s else None, "n": f"{num(allm['n'])} games",
            "run": c.run("game_backtest")}


def vs_linear(c: Ctx, key: str) -> list[dict]:
    m, ref = c.bt("all").get(key) or {}, c.bt("all").get("linear")
    v = m.get("vs_ref")
    if key == "linear" or not v or not ref:
        return []
    return [B("Linear game model", f4(ref["log_loss"]), x=ci(v["delta"], v["lo"], v["hi"]))]


def _track(c: Ctx):
    """This league's entry in the copy of hoop2vec's track.json that the deploy puts in docs/data/."""
    t = ((c._load(c.root / "docs" / "data" / "track.json") or {}).get("leagues") or {}).get(c.lg) or {}
    since = ""
    if t.get("since"):
        _, mo, d = t["since"][:10].split("-")
        since = f"Since {MONTHS[int(mo) - 1]} {int(d)}, "
    return t.get("summary") or {}, f"{since}locked {LOCK_HOURS} hours before kickoff"


def track(c: Ctx) -> list[str]:
    """Live tracking: the Track record page's headline."""
    s, head = _track(c)
    if not s.get("n") or s.get("miss_model") is None:
        return []
    return [f"{head}: closer to the final margin than the line {pct(s['closer'], 0)} of the time. Average miss "
            f"{s['miss_model']:.1f} points, line {s['miss_line']:.1f} ({num(s['n'])} game{'' if s['n'] == 1 else 's'})."]


# ------------------------------------------------------------------------ performance per card
def perf_blend(c: Ctx):
    m = c.bt("all").get("blend")
    if not m:
        return None
    rows, also = [], []
    ln = c.bt("lines")
    if ln.get("line") and ln.get("blend"):
        rows.append(B("Closing line", f4(ln["line"]["log_loss"]), f4(ln["blend"]["log_loss"]),
                      f"{num(ln['blend']['n'])} games"))
    s = (c.D("games.json") or {}).get("summary") or {}
    if s.get("n"):
        season = (c.D("meta.json") or {}).get("season") or "This season"
        also.append(f"{season} so far, same method: log loss {f4(s['log_loss'])}, accuracy {pct(s['accuracy'])} "
                    f"({num(s['n'])} games).")
        line = s.get("lines") or {}
        if line.get("n") and line.get("line") is not None:
            rows.append(B(f"Betting line, {season}", f4(line["line"]), f4(line["model"]), f"{num(line['n'])} games"))
    return {"kind": "oos", "groups": game_groups(m), "also": also, "bench": bench("Log loss", rows), "live": track(c)}


def limits_blend(c: Ctx):
    ln = c.bt("lines")
    if ln.get("line") and ln.get("blend") and ln["blend"]["log_loss"] > ln["line"]["log_loss"]:
        return "Closing lines still beat it: they price injuries, weather, and news it can't see."
    return "Doesn't see weather, late injury news, or market moves."


def perf_backtest(key):
    def f(c: Ctx):
        m = c.bt("all").get(key)
        if not m:
            return None
        return {"kind": "oos", "groups": game_groups(m), "bench": bench("Log loss", vs_linear(c, key))}
    return f


def limits_net(c: Ctx):
    v = (c.bt("all").get("net") or {}).get("vs_ref")
    w = (c.A("blend.json") or {}).get("w_net")
    if v and v["delta"] >= 0:
        return ("Hard to interpret, and no better than the linear model in the backtest"
                + (", so the game forecast leans on the linear model." if w is not None and w < 0.5 else "."))
    if v and v["delta"] > -0.005:
        return "Hard to interpret, for a small edge over the linear model."
    return "Hard to interpret."


def _edge(c: Ctx, market="spread"):
    return (c.A("edge.json") or {}).get(market) or {}


def perf_total(c: Ctx):
    r = (c.A("backtest.json") or {}).get("total_rmse")
    if r is None:
        return {"kind": "none"}
    e = _edge(c, "total")
    rows = [B("Betting totals", f"{100 * e['b']:.0f}% of our gap showed up in results", x=f"{num(e['n'])} games, {span(*e['seasons'])}")] if e.get("n") else []
    s, head = _track(c)
    t = s.get("total") or {}
    live = [f"{head}: over/under picks {num(t['w'])}-{num(t['l'])}" + (f"-{num(t['push'])}" if t.get("push") else "") + "."] \
        if t.get("w", 0) + t.get("l", 0) else []
    return {"kind": "oos", "groups": [G("Regression", T("Total RMSE", f"{r:.1f}",
                                                       "Root mean squared error of the combined score, in points."))],
            "text": "Graded on the total only, not each team's score.",
            "bench": bench(None, rows), "live": live}


def edge_method(c: Ctx):
    s, t = _edge(c), _edge(c, "total")
    if not s:
        return "Not fit yet."
    caps = f"{s['cap']:g} points" + (f" ({t['cap']:g} for totals)" if t and t["cap"] != s["cap"] else "")
    return ("Regression through zero, one slope per market: result minus line = b × (our forecast minus line). "
            f"b is {s['b']:.2f} for spreads" + (f" and {t['b']:.2f} for totals" if t else "") + f", with gaps capped at "
            f"{caps}. A pick is a bet when Φ(b × gap ÷ sd), with sd {s['sd']:.1f} points"
            + (f" ({t['sd']:.1f} for totals)" if t else "") + ", gives it a positive expected return.")


def edge_inputs(c: Ctx):
    s, t = _edge(c), _edge(c, "total")
    if not s:
        return "The season-ahead backtest's games with a sportsbook line."
    out = (f"Season-ahead forecasts for {num(s['n'])} games with a closing spread, {span(*s['seasons'])}")
    if t:
        out += f", and {num(t['n'])} with a closing total, {span(*t['seasons'])}"
    return out + ": our forecast minus the line."


def _record(x):
    return f"{num(x['w'])}-{num(x['l'])}, {pct(x['win'])} won, {spct(x['roi'])} per bet"


def perf_edge(c: Ctx):
    r = _edge(c).get("replay")
    if not r:
        return {"kind": "none"}
    b, p = r["bets"], r["picks"]
    also = []
    rt = _edge(c, "total").get("replay")
    if rt:
        also.append(f"Totals, {span(*rt['seasons'])}: " + (f"bets {_record(rt['bets'])}; " if rt["bets"]["n"]
                                                          else "no picks flagged as bets; ")
                    + f"every pick {_record(rt['picks'])}.")
    return {"kind": "oos", "groups": [G(
        "Betting", T("Bets won", pct(b["win"]), "Share of flagged spread bets that covered the closing spread."),
        T("Return per bet", spct(b["roi"]), "Profit per unit risked, at −110."))],
        "also": also,
        "bench": bench(None, [B("Break-even at −110", f"{pct(BREAK_EVEN)} won"),
                              B("Every spread pick, not just bets", f"{pct(p['win'])} won, {spct(p['roi'])} per bet",
                                x=f"{num(p['w'])}-{num(p['l'])}")])}


def eval_edge(c: Ctx):
    r = _edge(c).get("replay")
    if not r:
        return None
    return {"method": "Season-by-season replay, b fit on earlier seasons", "period": seasons(*r["seasons"]),
            "n": f"{num(r['picks']['n'])} games, {num(r['bets']['n'])} spread bets", "run": c.run("edge")}


def limits_edge(c: Ctx):
    weak = []
    for m, label in (("spread", "spreads"), ("total", "totals")):
        e = _edge(c, m)
        if e.get("b_se") and e["b"] - 1.96 * e["b_se"] <= 0:
            lo, hi = (f"{x:.2f}".replace("-", "−") for x in (e["b"] - 1.96 * e["b_se"], e["b"] + 1.96 * e["b_se"]))
            weak.append(f"{label} {lo} to {hi}")
    out = f"Fit on closing lines, but picks lock {LOCK_HOURS} hours early."
    return (f"b could be zero (95% CI {', '.join(weak)}). " + out) if weak else out


def perf_rest(c: Ctx):
    r = c.A("rest.json")
    if not r:
        return {"kind": "none"}
    f = r["forward"]
    return {"kind": "oos", "groups": [G("Probability", T("Log loss", f4(f["after"]), "Those teams' last-week games. " + H_LL))],
            "also": [f"Without the flag, these teams fell {abs(r['actual'] - r['forecast']):.1f} points short of the "
                     "forecast."],
            "bench": bench("Log loss", [B("Same games without the flag", f4(f["before"]),
                                          x=ci(f["after"] - f["before"], f["lo"], f["hi"])),
                                        B("Closing lines", "already priced it in")])}


def eval_rest(c: Ctx):
    r = c.A("rest.json")
    if not r:
        return None
    return {"method": "Season-ahead, shift fit on earlier seasons", "period": seasons(*r["seasons"]),
            "n": f"{num(r['teams'])} teams with a locked seed", "run": c.run("rest")}


def perf_fourth(c: Ctx):
    b = c.A("fourth_backtest.json")
    if not b:
        return {"kind": "none"}
    pc = lambda x: f"{100 * x:.1f}%"      # noqa: E731
    h = "How often teams that did this went on to win. We said "
    return {"kind": "oos", "groups": [
        G("Probability", T("Log loss", f4(b["log_loss"]), "Who won, from the price of the choice each team made. " + H_LL), T("Calibration gap", pc(b["ece"]), H_ECE),
          *[T(k, pc(b[x]["won"]), f"{h}{pc(b[x]['said'])}.") for k, x in (("Went for it", "go"), ("Field goal", "fg"), ("Punted", "punt"))])],
        "bench": bench("Log loss", [B("Win probability before the snap", f4(b["log_loss_wp"]))])}


def eval_fourth(c: Ctx):
    b = c.A("fourth_backtest.json")
    if not b:
        return None
    return {"method": "Season-ahead", "period": seasons(*b["seasons"]), "n": f"{num(b['n'])} 4th downs in {num(b['games'])} games", "run": c.run("fourth_backtest")}


def perf_none(text=None):
    return lambda c: {"kind": "none", **({"text": text} if text else {})}


def perf_part(key: str, label: str, itself: str):
    """For a model that feeds the linear game model: that model's log loss with these inputs and without them."""
    def f(c: Ctx):
        a = (c.A("ablation.json") or {}).get(key)
        if not a:
            return {"kind": "none"}
        return {"kind": "partial", "groups": [G(
            "Probability", T("Log loss", f4(a["with"]), f"The linear game model with {label}. " + H_LL))],
            "text": f"Tested by what it adds to game forecasts; {itself} no direct test.",
            "bench": bench("Log loss", [B(f"Same model without {label}", f4(a["without"]),
                                          x=ci(a["with"] - a["without"], -a["hi"], -a["lo"]))])}
    return f


def eval_part(key: str):
    def f(c: Ctx):
        a = (c.A("ablation.json") or {}).get(key)
        s = (c.A("backtest.json") or {}).get("seasons")
        if not a:
            return None
        return {"method": "Season-ahead backtest, linear model with and without it", "period": seasons(*s) if s else None,
                "n": f"{num(a['n'])} games", "run": c.run("game_backtest")}
    return f


def cfp_sel_method(c: Ctx):
    p = c.D("playoffs.json") or {}
    if p.get("loss_pts") is None:
        return ("Resume score = Power minus a fixed penalty per loss, fit each day to the committee's latest top 25 "
                "by rank correlation.")
    fit = ("the penalty that best matches the committee's latest top 25 by rank correlation, refit each day"
           if p.get("ranking") else "the default until the committee's first top 25 comes out")
    return f"Resume score = Power minus {p['loss_pts']:g} points per loss: {fit}."


def _pb(c: Ctx):
    return c.A("prospects_backtest.json") or {}


def perf_draft(c: Ctx):
    d = _pb(c).get("draft")
    if not d:
        return {"kind": "none"}
    m, b = d["model"], d["baseline"]
    rows = [B("Baseline on position, weight, seasons played, and team strength",
              f"AUC {b['auc_drafted']:.3f}, ρ {b['spearman_pick']:.2f}")]
    ve = d.get("vs_espn") or {}
    if ve.get("espn") is not None:
        rows.append(B("Expert final big board, after the combine", f"ρ {ve['espn']:.2f}", f"ρ {ve['model']:.2f}",
                      f"{num(ve['n'])} listed players"))
    bl = ve.get("blend") or {}
    if bl.get("drafts"):
        rows.append(B("This model blended into that board", f"helped in {bl['wins']} of {bl['drafts']} drafts"))
    return {"kind": "oos", "groups": [G(
        "Ranking", T("AUC, drafted", f"{m['auc_drafted']:.3f}", "Ranks drafted above undrafted players. " + H_AUC),
        T("AUC, 1st round", f"{m['auc_first']:.3f}", "Ranks first-round picks above everyone else. " + H_AUC),
        T("Pick order (ρ)", f"{m['spearman_pick']:.2f}", "Rank correlation of board order with actual picks, among drafted players."))],
        "bench": bench(None, rows)}


def eval_draft(c: Ctx):
    d = _pb(c).get("draft")
    if not d:
        return None
    return {"method": "Forward-chained by draft", "period": f"drafts {span(*d['years'])}",
            "n": f"{num(d['n_rows'])} player-seasons, {num(d['n_drafted'])} drafted", "run": c.run("prospects_backtest")}


def perf_regular(c: Ctx):
    s = _pb(c).get("success")
    if not s:
        return {"kind": "none"}
    m, b, ds = s["model"], s["baseline"], s.get("draft_slot") or {}
    rows = [B("Baseline logistic model", f"AUC {b['auc_all']:.3f} all, {b['auc_drafted']:.3f} drafted")]
    if ds.get("auc_drafted"):
        rows.append(B("Actual draft slot", f"AUC {ds['auc_drafted']:.3f} drafted"))
    return {"kind": "oos", "groups": [G(
        "Ranking", T("AUC, all players", f"{m['auc_all']:.3f}", "Ranks future regulars above everyone else. " + H_AUC),
        T("AUC, drafted", f"{m['auc_drafted']:.3f}", "The same, among drafted players only."))],
        "bench": bench(None, rows)}


def eval_regular(c: Ctx):
    s = _pb(c).get("success")
    if not s:
        return None
    return {"method": "Forward-chained by class", "period": f"classes {span(*s['years'])}",
            "n": f"{num(s['n'])} players, {num(s['n_success'])} regulars", "run": c.run("prospects_backtest")}


def limits_regular(c: Ctx):
    s = _pb(c).get("success") or {}
    m, ds = s.get("model", {}), s.get("draft_slot", {})
    if ds.get("auc_drafted") and m.get("auc_drafted") and ds["auc_drafted"] > m["auc_drafted"]:
        return "The actual draft slot ranks drafted players better than it does."
    return "Box-score stats only: no measurements beyond height and weight."


def _wp(c: Ctx):
    return c.A("wp_backtest.json") or {}


def perf_wp(c: Ctx):
    b = _wp(c)
    if not b.get("full"):
        return {"kind": "none"}
    m, q = b["full"], b.get("by_quarter") or {}
    also = []
    if q.get("Q1") and q.get("Q4"):
        pre = f" (pregame forecast alone {f4(q['Q1']['pre'])})" if q["Q1"].get("pre") is not None else ""
        also.append(f"Log loss in the first quarter {f4(q['Q1']['full'])}{pre}, fourth {f4(q['Q4']['full'])}.")
    return {"kind": "oos", "groups": [G(
        "Probability", T("Log loss", f4(m["log_loss"]), "Per play. " + H_LL),
        T("Brier score", f4(m["brier"]), "Per play. " + H_BRIER),
        T("Calibration gap", f"{100 * b['ece']:.1f}%", H_ECE))],
        "also": also,
        "bench": bench("Log loss", [B(k, f4(b[m]["log_loss"])) for k, m in (
            ("The trees alone", "trees"), ("The formula alone", "formula"), ("Pregame forecast alone, held all game", "pre"),
            ("This model without the pregame forecast", "bare")) if m in b])}


def eval_wp(c: Ctx):
    b = _wp(c)
    if not b.get("full"):
        return None
    return {"method": "Season-ahead backtest", "period": seasons(*b["seasons"]),
            "n": f"{num(b['plays'])} plays in {num(b['games'])} games", "run": c.run("wp_backtest")}


def perf_wpa(c: Ctx):
    b = c.A("wpa_backtest.json")
    if not b:
        return {"kind": "none"}
    r = b["r2"]
    h = "Correlation between a player's rate one season and their credit per play the next, "
    return {"kind": "oos", "groups": [
        G("Regression", T("R²", f"{r['site']:.1f}%", "How much of an offense's or defense's result in one game last season's "
                          "WPA rates explain. One game is mostly noise, so small numbers are normal.")),
        G("Year to year", T("Offense", f"{b['off']:.2f}", h + "with 300 or more average plays in both."),
          T("Defense", f"{b['def']:.2f}", h + "with 300 or more average plays in both."))],
        "bench": bench("R²", [B("Games start from the real pregame forecast", f"{r['forecast']:.1f}%"),
                              B("Nothing pulled toward average", f"{r['raw']:.1f}%")])}


def eval_wpa(c: Ctx):
    b = c.A("wpa_backtest.json")
    if not b:
        return None
    return {"method": "Each season's rates against the next season's games", "period": seasons(*b["seasons"]),
            "n": f"{num(b['games'])} games", "run": c.run("wpa_backtest")}


# ------------------------------------------------------------------------ dynamic text
def blend_method(c: Ctx):
    b = c.A("blend.json") or {}
    sigma = f"σ = {b['sigma']:.1f} points from out-of-sample errors" if "sigma" in b else "σ from out-of-sample errors"
    if "w_net" not in b:
        mix = "A weighted average of the network's and linear model's margins."
    elif b["w_net"] == 0:
        mix = "The linear model's margin: the network's weight, picked on earlier seasons, is 0 for now."
    else:
        w = round(100 * b["w_net"])
        mix = f"A weighted average of the two game models' margins, {w} percent network and {100 - w} percent linear."
    return f"{mix} Win probability = Φ(margin ÷ σ), {sigma}."


def plays(c: Ctx):
    n = (c.D("meta.json") or {}).get("n_plays")
    return f" ({num(n)} plays)" if n else ""


def style_feats(c: Ctx):
    m = c.A("style/style_model.json") or {}
    no = len((m.get("offense") or {}).get("features", []))
    nd = len((m.get("defense") or {}).get("features", []))
    base = {"nfl": ("pass rate over expected, deep shots, shotgun and no-huddle rates, pace, edge runs, scrambles, sacks, "
                    "fourth-down calls, explosive plays, and success rates"),
            "cfb": ("pass rate over expected, pace, sacks, fourth-down calls, explosive plays, success rates, and third "
                    "downs")}[c.lg]
    return (f"Play-by-play, team-seasons since 2009: {no} offensive and {nd} defensive tendencies ({base})." if no
            else f"Play-by-play, team-seasons since 2009: {base}.")


GAMES = {"nfl": "Every NFL game since 2009", "cfb": "Every Division I game (FBS and FCS) since 2009"}
RATINGS = {"nfl": "Every NFL game since 2008", "cfb": "Every Division I game since 2008"}
REF = {"nfl": "NFL", "cfb": "FBS"}
NEW_NFL, NEW_CFB = ("new", "2026-11-26", NFL, "First release."), ("new", "2026-11-27", CFB, "First release.")
RECENT = ("minor", "2026-11-27", NFL, "Recent seasons count more in training (0.8 per season back).")
WX_FORECAST_CFB = ("minor", "2026-12-08", CFB, "Past games use the day-before weather forecast instead of the weather "
                   "that happened, which no forecast made before kickoff could know.")
LEVEL_FIX = ("patch", "2026-12-08", CFB, "A team that moved up from FCS starts each of its FCS seasons at the FCS "
             "level. It used to get its current level in every season, which the backtest couldn't have known.")

MOVED_NFL = ("patch", "2026-12-24", NFL, "19 games moved away from the home team's city now count as neutral-site games, and "
             "the 2008 season's Super Bowl, which was missing, counts.")
SPRING_CFB = ("patch", "2026-12-24", CFB, "The FCS season played in spring 2021, 243 games, now counts. It was missing.")

WP_METHOD = ("The average of two models, 60 percent a formula and 40 percent trees. The formula treats the rest of the game "
             "as a random walk. It expects the lead to grow by the drive's expected points and what's left of the pregame "
             "forecast, with a spread that shrinks as time runs out. The trees are 200 gradient-boosted trees with monotonic "
             "constraints: more points, better field position, a better pregame forecast, or more timeouts can only raise a "
             "team's chance.")
WP_INPUTS = (", with each game's season-ahead pregame forecast: score (also scaled by time left), pregame margin, expected "
             "points, time left in the game and half, down, distance, yard line, timeouts, home field, second-half kickoff, "
             "and overtime. The formula also uses each offense's success rate so far.")

CARDS = [
    # ------------------------------------------------------------- game forecasts
    {"id": "blend", "group": "game", "leagues": ALL, "name": "Game forecast",
     "purpose": "Each game's predicted margin and win probability.",
     "method": blend_method,
     "inputs": "The network's and linear model's margins. The weight and σ are picked on earlier seasons' forecasts.",
     "perf": perf_blend,
     "eval": lambda c: game_eval(c, "blend"),
     "limits": limits_blend,
     "deps": ["network", "linear"],
     "trained": ("run", "game_models", "weight and σ re-picked monthly"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("patch", "2026-12-08", ALL, "A game's stored forecast is the last one made before kickoff. Runs "
                  "during a game used to replace it, so a finished game often showed the season-ahead forecast."),
                 ("minor", "2026-12-08", ALL, "A refresh about an hour before kickoff stores each game's forecast after "
                  "the last injury news."),
                 ("patch", "2026-12-24", ALL, "The network gets a share only if it would have improved past seasons' forecasts by "
                  "0.0001 or more in log loss. Smaller gains are noise.")]},

    {"id": "network", "group": "game", "leagues": ALL, "name": "Matchup network",
     "purpose": "A game's predicted margin from both teams' full profiles.",
     "method": ("L2-regularized neural network with two hidden layers (24 and 12), trained on both orientations of "
                "every game. Antisymmetric (swapping the teams flips the margin), 5-seed ensemble."),
     "inputs": lambda c: (f"{GAMES[c.lg]}: 15 inputs per team (adjusted points and EPA this season and last, games "
                          "played, Elo, Kalman, quarterback value and gap to recent starters, rest, travel), plus home, "
                          "playoff, and week. The live model sees completed seasons only."),
     "perf": perf_backtest("net"),
     "eval": lambda c: game_eval(c, "net"),
     "limits": limits_net,
     "deps": ["adjusted", "elo", "kalman", "qb", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT]},

    {"id": "linear", "group": "game", "leagues": ALL, "name": "Linear game model",
     "purpose": "A game's predicted margin from the gaps between the two teams.",
     "method": ("Ridge regression with no intercept, so swapping the teams flips the forecast. The penalty is chosen "
                "by cross-validation."),
     "inputs": lambda c: (f"{GAMES[c.lg]}: the dynamic rating, the play grade, "
                          + ("experience, last season's net EPA, this season's Elo, quarterback value, gap, and inexperience"
                             if c.lg == "cfb" else "Elo, quarterback value and gap")
                          + ", rest, travel, and home field"
                          + ("; two weather terms (how far the game's temperature is from each team's home normal, and "
                             "wind times each side's passing and running edges); and recruiting talent over the last "
                             "four classes. The live model sees completed seasons only." if c.lg == "cfb" else
                             "; healthy roster value (the cap share of non-quarterbacks not listed out); and, in the "
                             "last regular-season week, whether a team's seed is settled. The live model sees completed "
                             "seasons only.")),
     "perf": perf_backtest("linear"),
     "eval": lambda c: game_eval(c, "linear"),
     "limits": {"cfb": ("Effects add in straight lines, so the wind terms are its only style matchups. Games more than a "
                        "week out use the venue's normal weather."),
                "nfl": ("Effects add in straight lines, so no style matchups. Roster value starts in 2016; earlier "
                        "seasons get the league average.")},
     "deps": ["adjusted", "elo", "kalman", "grade", "experience", "qb", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT,
                 ("minor", "2026-12-05", CFB, "A team playing far colder than its home normal loses about a point per 10 "
                  "degrees, and in the wind a passing edge counts for less and a running edge for more."),
                 ("minor", "2026-12-07", NFL, "Two inputs: healthy roster value, and in the final regular-season week "
                  "whether a team's seed is settled (those teams did about 7 points worse than forecast)."),
                 ("minor", "2026-12-07", CFB, "Recruiting talent over the last four classes is an input."),
                 ("patch", "2026-12-08", NFL, "Roster value counts the last year of each contract extension. It used "
                  "to drop it, so about 15 well-paid players a season counted at a minimum salary."),
                 WX_FORECAST_CFB,
                 ("minor", "2026-12-22", NFL, "The play grade is an input. The points and EPA ratings came out, since the "
                  "dynamic rating and the play grade already cover them."),
                 ("minor", "2026-12-22", CFB, "Two new inputs: the play grade and experience."),
                 ("minor", "2026-12-24", CFB, "Last season's EPA rating replaces eight points and EPA ratings, this season's and "
                  "last season's. They said nearly the same thing, and one alone forecasts just as well."),
                 ("minor", "2026-12-24", CFB, "How unproven each starting quarterback is counts, and Elo starts over every season. "
                  "With the dynamic rating's new settings, the typical miss fell from 15.69 to 15.60 points."),
                 ("patch", "2026-12-24", NFL, "Roster value counts a player's old contract in the season an extension is signed. "
                  "It used to count the minimum salary, for about 15 players a season.")]},

    {"id": "total", "group": "game", "leagues": ALL, "name": "Projected score",
     "purpose": "Each game's predicted score and total.",
     "method": "Ridge regression on the combined score, penalty chosen by cross-validation. The forecast margin splits the total.",
     "inputs": lambda c: (f"{GAMES[c.lg]}: how many more points and plays than average each team's games have (rated with the "
                          "dynamic rating's filter), both teams' EPA this season, both starting quarterbacks' values, the gap "
                          "between the two teams, last season's league scoring, and the conditions (roof, temperature, "
                          "wind, rain, snow, and elevation; past games use the day-before weather forecast)."),
     "perf": perf_total,
     "eval": lambda c: game_eval(c, "linear"),
     "limits": ("Pace is a count of plays, not how fast a team snaps the ball. Games more than a week out use the venue's "
                "normal weather."),
     "deps": ["kalman", "adjusted", "qb", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT,
                 ("minor", "2026-12-05", ALL, "Roof, temperature, wind, rain, snow, and elevation are inputs."),
                 ("minor", "2026-12-08", ALL, "Past games use the day-before weather forecast instead of the weather "
                  "that happened, which no forecast made before kickoff could know."),
                 ("minor", "2026-12-15", NFL, "Both starting quarterbacks' values are an input. The typical miss on "
                  "the total fell from 13.59 to 13.49 points."),
                 ("minor", "2026-12-22", NFL, "Scoring and pace ratings replace the adjusted points ratings, and the gap "
                  "between the two teams counts. The typical miss fell from 13.49 to 13.42 points."),
                 ("minor", "2026-12-22", CFB, "Scoring and pace ratings replace the adjusted points ratings. The gap between "
                  "the two teams and both starting quarterbacks count. The typical miss fell from 16.82 to 16.60 points.")]},

    {"id": "rest", "group": "game", "leagues": NFL, "name": "Locked-seed rest flag",
     "purpose": "Flags teams whose playoff seed is settled before the last regular-season week, since they often rest starters.",
     "method": ("Runs the playoff seeding rules on every win-loss outcome of the last week's games; a team with the same "
                "seed in all of them is locked. The linear game model prices the flag at about 8 points, and the "
                "playoff odds use the same margins."),
     "inputs": ("Every result so far this season and the last week's schedule. The shift's size comes from every last "
                "week since 2012."),
     "perf": perf_rest,
     "eval": eval_rest,
     "limits": "Only 32 teams to learn from, and it can't see how much a coach plans to rest.",
     "trained": ("run", "rest", "checked against past seasons once"),
     "changes": [("new", "2026-12-07", NFL, "First release."),
                 ("minor", "2026-12-29", NFL, "Uses the full tiebreakers, which finds 32 locked teams since 2012, up from 27.")]},

    {"id": "wp", "group": "game", "leagues": ALL, "name": "In-game win probability",
     "purpose": {"cfb": ("Each team's win probability before every play, in games with a ranked team, conference title "
                         "games, bowls, and the playoffs."),
                 "*": "Each team's win probability before every play."},
     "method": {"cfb": WP_METHOD + " Overtime has its own small logistic regression, since each team starts at the 25.",
                "*": WP_METHOD},
     "inputs": {"cfb": "Every Division I play with a down since 2012" + WP_INPUTS, "*": "Every NFL play with a down since 2012" + WP_INPUTS},
     "perf": perf_wp,
     "eval": eval_wp,
     "limits": {"cfb": ("Doesn't see in-game injuries, weather, or who's kicking. Overtime learns from about 700 games, "
                        "and the first-down clock rule changed in 2023."),
                "*": ("Doesn't see in-game injuries, weather, or who's kicking. Overtime has only a few dozen games to "
                      "learn from, and its rules changed in 2022 and 2024.")},
     "deps": ["blend", "ep"],
     "trained": ("run", "wp", "retrained monthly"),
     "changes": [("new", "2026-12-04", NFL, "First release."), ("new", "2026-12-08", CFB, "First release."),
                 ("major", "2026-12-22", ALL, "The trees are averaged with a formula that treats the rest of the game as a "
                  "random walk. The formula also counts how often each offense's plays have worked so far."),
                 ("patch", "2026-12-24", NFL, "Field position comes from the yard line, which is right where the listed distance "
                  "to the end zone wasn't."),
                 ("patch", "2026-12-24", CFB, "The model knows who really got the opening kickoff, so it's right about who gets "
                  "the ball after halftime.")]},

    {"id": "fourth", "group": "game", "leagues": NFL, "name": "4th-down calls",
     "purpose": "The chance to win after going for it, kicking a field goal, and punting on every 4th down.",
     "method": ("Averages the in-game win probability after each choice's likely results. Conversions depend on the distance "
                "and the spot, field goals on the distance, and punts on the yard line. The rates come from the last five "
                "seasons, and each game starts from its own forecast. A gap under 2 points is a toss-up. A team's season "
                "adds up what its choices gave up on the rest."),
     "inputs": "The in-game win probability model, and every 4th down in the last five seasons.",
     "perf": perf_fourth,
     "eval": eval_fourth,
     "limits": ("Every team gets the league's rates, so it doesn't know who's kicking, who's good in short yardage, or the "
                "weather. It skips overtime, and it doesn't judge one kick against the other."),
     "deps": ["wp", "ep"],
     "trained": ("run", "wp", "retrained monthly"),
     "changes": [("new", "2026-12-29", NFL, "First release.")]},

    # ------------------------------------------------------------- team ratings
    {"id": "power", "group": "ratings", "leagues": ALL, "name": "Power",
     "purpose": lambda c: f"Points better than an average {REF[c.lg]} team on a neutral field.",
     "method": lambda c: ("A neutral-field round robin through the game forecast: each team's average predicted margin "
                          f"against every {REF[c.lg]} team."),
     "inputs": "Today's game forecast for every matchup.",
     "perf": perf_none(),
     "eval": None,
     "limits": "A gap in Power isn't a head-to-head forecast: it averages out site and matchup effects.",
     "deps": ["blend"],
     "trained": ("data", "recomputed with every update"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("patch", "2026-12-22", NFL, "Past weeks' Power counts healthy roster value, as today's does. It used to "
                  "leave it out."),
                 ("patch", "2026-12-22", CFB, "Past weeks' Power counts recruiting talent, as today's does. It used to leave "
                  "it out.")]},

    {"id": "ep", "group": "ratings", "leagues": ALL, "name": "Expected points (EPA)",
     "purpose": "The value of every play: the average next score in the half, given down, distance, field position, and time.",
     "method": {"cfb": "Gradient-boosted regression on the next score in the half (+7 to −7), fit on college plays, with "
                       "overtime left out.",
                "*": "Gradient-boosted regression on the next score in the half (+7 to −7)."},
     "inputs": lambda c: (f"Every play since 2008{plays(c)}: down, distance, yard line, time left in the half, "
                          "goal-to-go, and the two-minute warning."),
     "perf": perf_none(),
     "eval": None,
     "limits": "Ignores the score, timeouts, and team strength, like most public expected points models.",
     "trained": ("run", "ep", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("patch", "2026-12-08", ALL, "Touchdowns count on the play that scored them. A 0-0 score shown on a "
                  "timeout late in a game no longer wipes out the points before it (10 NFL games in 2026). Points the "
                  "running score shows a play early or late move to the scoring play."),
                 ("patch", "2026-12-22", CFB, "Some games list the same plays more than once. Each one now counts once. About "
                  "1 percent of plays before 2014 were repeats."),
                 ("patch", "2026-12-23", ALL, "A touchdown's points now find their play from anywhere in the half, and one "
                  "low reading of the score no longer wipes out the points before it."),
                 ("patch", "2026-12-24", NFL, "Field position comes from the yard line. The listed distance to the end zone was "
                  "wrong on 8 percent of plays, including most incompletions from 2021 to 2023."),
                 ("patch", "2026-12-24", CFB, "Kickoffs no longer count as first and ten, and goal to go is no longer read as "
                  "0 yards to go.")]},

    {"id": "adjusted", "group": "ratings", "leagues": ALL, "name": "Adjusted ratings",
     "purpose": "Each team's opponent-adjusted offense and defense: points, EPA per play, pass and run EPA, and success rate.",
     "method": {"nfl": ("Weighted ridge regressions solved before every week on the season so far; a game's weight "
                        "halves every 4 weeks. The end-of-season fit is next season's prior."),
                "cfb": ("Weighted ridge regressions solved before every week on the season so far, with a shared FCS "
                        "level term that pulls FCS teams toward the FCS average. The end-of-season fit is next season's "
                        "prior.")},
     "inputs": lambda c: (f"{RATINGS[c.lg]}, with play-by-play: points, EPA per play, pass and run EPA, success rate, "
                          "opponent, and home field."),
     "perf": perf_backtest("points"),
     "eval": lambda c: game_eval(c, "points", "Season-ahead backtest, adjusted points alone"),
     "limits": "Early in a season it leans on last season's prior.",
     "deps": ["ep"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, ("minor", "2026-11-27", NFL, "A game's weight halves every 4 weeks, so ratings follow form."),
                 ("minor", "2026-12-08", CFB, "FCS teams are pulled toward the FCS average instead of the FBS one."),
                 ("patch", "2026-12-24", CFB, "An FCS team with no plays on record is rated an average FCS team, not an average "
                  "FBS one. So is a team new to Division I. The FCS season played in spring 2021 counts.")]},

    {"id": "kalman", "group": "ratings", "leagues": ALL, "name": "Dynamic rating (Kalman)",
     "purpose": "Each team's strength after every game, with its uncertainty.",
     "method": {"nfl": ("Kalman filter on game margins: weekly drift 0.9 points, 65 percent carried over between "
                        "seasons, home edge 2.0 points. A result also moves the ratings of both teams' past opponents."),
                "cfb": ("Kalman filter on game margins: weekly drift 0.6 points, and all of a rating carries over between "
                        "seasons. Home field isn't taken out, since teams that host more games are a little better than "
                        "their results say. A result also moves the ratings of both teams' past opponents. FCS teams start "
                        "25 points below an average FBS team.")},
     "inputs": lambda c: f"{RATINGS[c.lg]}: margins and sites, plus last season's rating.",
     "perf": perf_backtest("kalman"),
     "eval": lambda c: game_eval(c, "kalman", "Season-ahead backtest, rating alone"),
     "limits": "Sees only margins, not who played or how.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, LEVEL_FIX,
                 ("minor", "2026-12-22", NFL, "A result also moves the ratings of both teams' past opponents, since it says "
                  "something about them too."),
                 ("minor", "2026-12-22", CFB, "A result also moves the ratings of both teams' past opponents, since it says "
                  "something about them too. And 90 percent of a rating carries over between seasons, up from 70."),
                 MOVED_NFL, SPRING_CFB,
                 ("minor", "2026-12-24", CFB, "It has a longer memory. All of a rating carries over between seasons, it drifts half as "
                  "much in a week, and home field stays in. A search that only saw earlier seasons picked these settings.")]},

    {"id": "grade", "group": "ratings", "leagues": ALL, "name": "Play grade",
     "purpose": "How well each team's plays have gone, apart from the final score, in points.",
     "method": ("Each game gets a grade from four gaps between the teams: yards per run (long runs are capped), the share of "
                "first-down plays that add expected points, the share of plays that go for 20 yards passing or 12 running, "
                "and the share of possessions that reach the opponent's 40. The dynamic rating's filter then turns the "
                "grades into a team rating."),
     "inputs": lambda c: (f"{RATINGS[c.lg]}, with play-by-play. Plays after a game is out of hand don't count, except toward "
                          "possessions."),
     "perf": perf_part("play", "the play grade", "the grade itself has"),
     "eval": eval_part("play"),
     "limits": "A turnover counts as one more failed play, and kicks and penalties don't count at all.",
     "deps": ["ep", "kalman"],
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-12-22", ALL, "First release."),
                 ("patch", "2026-12-24", ALL, "The scale that turns each gap into points is refit on the corrected plays.")]},

    {"id": "experience", "group": "ratings", "leagues": CFB, "name": "Experience",
     "purpose": "How much a team's current players produced in past seasons.",
     "method": ("Adds up the past rushing and receiving yards of everyone who has played for the team this season, at any "
                "school, transfers included. Last season counts in full, and each season before it counts half as much as "
                "the next. Quarterbacks are left out, since they have their own rating. A square root makes the first "
                "returning starter worth more than the fifth."),
     "inputs": "Division I box scores since 2008, through the day before each game.",
     "perf": perf_part("exp", "experience", "the number itself has"),
     "eval": eval_part("exp"),
     "limits": "Blank until a team's first game, and blind to linemen, defenders, and a transfer who hasn't played yet.",
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-12-22", CFB, "First release.")]},

    {"id": "elo", "group": "ratings", "leagues": ALL, "name": "Elo",
     "purpose": {"nfl": "A simple baseline rating, and an input to both game models.",
                 "cfb": "A simple baseline rating, and a second one that only knows this season."},
     "method": {"nfl": "Margin-of-victory Elo: K 20, home edge 48 Elo points, 67 percent carried over between seasons.",
                "cfb": ("Margin-of-victory Elo: K 25, home edge 62 Elo points, 70 percent carried over between seasons (toward "
                        "the level's average). The linear game model uses a second Elo, which moves faster (K 45) and starts "
                        "every season at the level's average.")},
     "inputs": lambda c: f"{RATINGS[c.lg]}: winner, margin, and site.",
     "perf": perf_backtest("elo"),
     "eval": lambda c: game_eval(c, "elo", "Season-ahead backtest, rating alone"),
     "limits": "Knows nothing about quarterbacks, injuries, or how a team won.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, LEVEL_FIX, MOVED_NFL, SPRING_CFB,
                 ("minor", "2026-12-24", CFB, "A second Elo starts over every season, and the linear game model uses it. The first "
                  "one said nearly the same thing as the dynamic rating.")]},

    # ------------------------------------------------------------- players
    {"id": "qb", "group": "players", "leagues": ALL, "name": "Quarterback value",
     "purpose": {"nfl": ("Each quarterback's value per play above average before every game, the projected starter's gap "
                         "to the usual one, and, when a Questionable listing decides it, each one's chance to start."),
                 "cfb": ("Each quarterback's value per play above average before every game, the projected starter's gap "
                         "to the usual one, and how unproven the starter is.")},
     "method": {"nfl": ("Half EPA per play (dropbacks and designed runs), half Total QBR on the same scale, each shrunk "
                        "toward a prior worth 250 plays set by draft slot: −0.10 first round, −0.20 rounds 2–3, −0.30 "
                        "later. Last season counts 60 percent, the one before 36 percent. A starter listed Questionable "
                        "starts 61 percent of the time; a regular returning with that listing, 41 percent. How much "
                        "they practiced moves that: 86 and 62 percent after a full practice, 55 and 31 after a limited "
                        "one, 51 and 30 after none."),
                "cfb": ("Half EPA per play (dropbacks and quarterback runs), half Total QBR on the same scale where it "
                        "exists, each shrunk toward a flat −0.08 prior worth 250 plays. Last season counts 60 percent, "
                        "the one before 36 percent. How unproven a starter is runs from 1, for someone who has never "
                        "played, to a half after 120 plays, and toward 0 from there.")},
     "inputs": {"nfl": ("Play-by-play and box scores since 2008, draft records, injury reports (the Questionable odds "
                        "come from 2016–2026), practice reports, and depth charts: dropbacks, designed runs, EPA, Total QBR, draft slot, "
                        "who started, and injury status."),
                "cfb": ("Play-by-play and box scores since 2008 (Total QBR for FBS games) and depth charts where "
                        "available: dropbacks, quarterback runs, EPA, Total QBR, and who started.")},
     "perf": perf_part("qb", "the quarterback inputs", "the quarterback values themselves have"),
     "eval": eval_part("qb"),
     "limits": {"nfl": ("QBR's opponent adjustment may use opponents' full seasons, so older games can carry a little "
                        "hindsight. The Questionable odds come from only 254 cases, so they're rough."),
                "cfb": ("Scrambles count as runs, since the play text doesn't flag them. FCS quarterbacks have no QBR, "
                        "so they're valued on EPA alone.")},
     "deps": ["ep"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("minor", "2026-11-27", NFL, "Prior by draft slot (was a flat −0.08)."),
                 ("patch", "2026-11-27", NFL, "A quarterback no longer on the roster is never the projected starter."),
                 ("minor", "2026-12-01", ALL, "Quarterback runs count, half the value comes from Total QBR, and the "
                                              "baseline covers the last 12 starts."),
                 ("minor", "2026-12-01", NFL, "A starter listed Questionable gets the historical chance to start, and "
                                              "the next game is priced with both quarterbacks."),
                 ("patch", "2026-12-07", ALL, "In the backtest, the starter is the quarterback who took the first "
                                              "dropback. It used to be whoever threw the most, which is only known "
                                              "after the game."),
                 ("patch", "2026-12-23", NFL, "About 3,800 dropbacks since 2009 had no passer, mostly touchdown passes "
                  "and pick sixes, and now they count. A center who botched a dozen snaps is no longer taken for a "
                  "starter."),
                 ("patch", "2026-12-23", CFB, "An interception returned for a touchdown now counts against the passer."),
                 ("patch", "2026-12-24", ALL, "Plays are compared with the league's average so far that season, not the whole "
                  "season's, which wasn't known yet."),
                 ("patch", "2026-12-24", NFL, "The starter is now known for every game since 2009. 40 were missing, because the "
                  "play text wrote their names some other way."),
                 ("minor", "2026-12-24", CFB, "How unproven a starter is counts on its own. Teams with a new quarterback were "
                  "doing about 2.5 points worse than we forecast. The usual starter is now a plain average of the last 12 "
                  "starts, not one that favors the latest."),
                 ("patch", "2026-12-24", CFB, "Quarterbacks who go by initials, like C.J. Stroud, get credit for their plays. "
                  "Their names never matched the box score's. That finds the starter in 581 more games since 2009, and corrects "
                  "413 that had a backup."),
                 ("minor", "2026-12-29", NFL, "The odds for a Questionable quarterback depend on how much the player "
                                              "practiced that week.")]},

    {"id": "qb_return", "group": "players", "leagues": NFL, "name": "Quarterback return odds",
     "purpose": "The chance an injured regular starter is back by a given week, for the playoff odds.",
     "method": ("Kaplan-Meier survival curve over every absence of an above-average regular since 2008, conditioned on "
                "weeks already missed. Injured reserve means at least four weeks."),
     "inputs": "Game starters since 2008 and the current injury report: weeks missed, injured-reserve status, and season-ending reports.",
     "perf": perf_none("Not a stored test. In a research check, each season's absences were forecast from earlier ones. We "
                       "expected 57 percent of starters back within two weeks, and 55 percent were. Within four weeks it "
                       "was 67 and 70."),
     "eval": None,
     "limits": "One curve for every injury: a sprain and a fracture look the same.",
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-11-30", NFL, "First release.")]},

    {"id": "player_epa", "group": "players", "leagues": ALL, "name": "Player EPA",
     "purpose": "Each passer's, runner's, and receiver's production in context, in EPA per play and points per game.",
     "method": {"nfl": ("EPA per play by role, compared with what an average offense gets from the same defenses, and shrunk "
                        "toward a little below average (prior weight of 140 dropbacks, 140 rushes, 100 targets). Impact is "
                        "points per game above a typical backup."),
                "cfb": ("EPA per play by role, compared with what an average team at the same level gets from the same "
                        "defenses, and shrunk toward a little below average (prior weight of 100 dropbacks, 80 rushes, 60 "
                        "targets). Impact is points per game above a typical backup.")},
     "inputs": ("Play-by-play and box scores since 2008, and the adjusted team ratings: dropbacks, designed runs, targets, the "
                "EPA of each, and what each defense usually allows."),
     "perf": perf_none("A measure of production, not a forecast. The prior weights are the ones that best predict a player's "
                       "other games of the same season."),
     "eval": None,
     "limits": {"nfl": "Passers and receivers share credit, and offensive linemen get box-score lines only.",
                "cfb": ("The FBS and FCS each have their own average, so a number in one doesn't mean the same in the other. "
                        "Passers and receivers share credit.")},
     "deps": ["ep", "adjusted"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("minor", "2026-12-23", NFL, "The regular season and postseason are separate. A postseason Value starts "
                  "from the player's regular-season one instead of a backup's."),
                 ("patch", "2026-12-23", NFL, "Receivers are charged for interceptions thrown to them, as on any other "
                  "target. About 3,800 dropbacks, 8,200 runs, and 25,000 targets since 2009 had no name on them, and now "
                  "they count."),
                 ("patch", "2026-12-23", CFB, "An interception returned for a touchdown now counts against the passer."),
                 ("patch", "2026-12-24", CFB, "Plays find their player when the play text and the box score write a name "
                  "differently: initials, middle names, two last names, and nicknames. About 2 percent of plays since 2014 had "
                  "nobody."),
                 ("minor", "2026-12-24", NFL, "The opponent comes out. Each play is compared with what that defense usually "
                  "allows. The prior weights are now fit to the data, and Impact is measured from what backups have really "
                  "averaged. That raises it for passers and receivers, and lowers it for runners."),
                 ("minor", "2026-12-24", CFB, "The opponent comes out. Each play is compared with what that defense usually "
                  "allows, and each level has its own average. The FCS had 10 of the top 25 passers before. The prior weights "
                  "are now fit to the data, and Impact is measured from what backups have really averaged."),
                 ("patch", "2026-12-24", CFB, "Before 2025, the play text left the receiver off many incompletions, 68 percent of "
                  "them in 2024. They counted for nobody. Now they're shared among the receivers thrown to in that game.")]},

    {"id": "wpa", "group": "players", "leagues": NFL, "name": "Win probability added (WPA)",
     "purpose": "How many wins every player's plays and snaps were worth, compared with an average player at the same position.",
     "method": ("The change in win probability on each play, with every game scored as if the teams were even at kickoff, "
                "and measured against what the opponent usually allows. Players named on a play get a set share: a "
                "passer half, the receiver a quarter, a runner half, a quarterback who keeps the ball three quarters, "
                "a sacker all of it. On defense, the rest is split by snaps. An offensive lineman's comes from "
                "how passes and runs go with and without them, over several seasons, with the team, the quarterback, and "
                "the defense held apart. Pressures by the rushers they face and their own penalties count too. Small "
                "samples are pulled toward average, and a ridge regression on who played together sorts out teammates."),
     "inputs": ("Every NFL play since 2013, the in-game win probability model, game-by-game snap counts, who was on the "
                "field for each play from 2016 through 2022, and pressures by defender since 2018."),
     "perf": perf_wpa,
     "eval": eval_wpa,
     "limits": ("Most defenders share their unit's credit. An offensive lineman's number leans on past seasons, and it's "
                "least sure for one who rarely misses a game or changes teams. "
                "Rates of offensive players who change teams barely carry over."),
     "deps": ["wp", "ep"],
     "trained": ("data", "recomputed with every update"),
     "changes": [("new", "2026-12-21", NFL, "First release, as qbWPA for quarterbacks and receiving WPA."),
                 ("major", "2026-12-22", NFL, "One WPA for every player. It replaces qbWPA, receiving WPA, and the "
                  "steadied rate. Games start even, credit is shared, and small samples are pulled toward average, so "
                  "totals are smaller than before."),
                 ("patch", "2026-12-23", NFL, "The regular season and postseason are separate. The Super Bowls of the "
                  "2014, 2015, and 2018 seasons no longer list each team's players under the other."),
                 ("patch", "2026-12-23", NFL, "Every play goes to the players on it. About 1,450 touchdown passes since "
                  "2013 and every pick six were missing the passer, and most interceptions were missing the receiver."),
                 ("patch", "2026-12-23", NFL, "Every touchdown's points are on its own play. About 300 touchdowns since "
                  "2013 had the score posted on another play, nearly half of them in 2013."),
                 ("minor", "2026-12-23", NFL, "A quarterback gets three quarters of their own scrambles and runs, the "
                  "same as a sack. It used to be half, and tests on past seasons showed that was too low."),
                 ("minor", "2026-12-24", NFL, "Built on the new win probability model. A player's season typically moves by "
                  "0.02 wins."),
                 ("patch", "2026-12-24", NFL, "Field position is right on every play now, so win probability is too. A "
                  "quarterback's season typically moves by 0.1 wins."),
                 ("minor", "2026-12-28", NFL, "Linemen are told apart by sacks and penalties. They used to split "
                  "everything evenly by snaps. A lineman's season typically moves by 0.02 wins."),
                 ("patch", "2026-12-29", NFL, "Defenders get credit for passes they broke up. The play text names about 1,900 a "
                  "season, and nearly all were missed before. When two players split a sack, both get half. It used to go "
                  "to the second one named. A defensive back's season typically moves by 0.01 wins."),
                 ("major", "2026-12-30", NFL, "Offensive linemen are rated by how the offense does with and without them. They "
                  "used to split the line's credit, so their numbers mostly followed the team. A lineman's season typically "
                  "moves by 0.05 wins."),
                 ("minor", "2026-12-30", NFL, "A bad offense no longer counts against the linemen who stay on it for years, and a "
                  "good one no longer helps them. A lineman's season typically moves by 0.04 wins.")]},

    {"id": "defender_epa", "group": "players", "leagues": ALL, "name": "Defender EPA",
     "purpose": "Which defenders make the most valuable plays, in EPA per game and points per game above replacement.",
     "method": ("Each play's value against what this offense usually gets on that kind of play, split among the "
                "defenders the play text names (sacks, interceptions, forced fumbles, QB hits, tackles on failed plays "
                "at a quarter share), plus box-score pass breakups. Shrunk toward a below-average regular (6 games of "
                "prior weight); Impact is points per game above replacement in the position group."),
     "inputs": ("Play-by-play and box scores: NFL since 2009, college since 2025 (the first season its play text names "
                "tacklers again)."),
     "perf": perf_none("Not a forecast. A research check, not a stored test, found that team sums of last season's "
                       "values tracked this season's NFL team defense better than box-score counts. The tackle weight hardly "
                       "matters: anything from zero to half tracks about as well."),
     "eval": None,
     "limits": {"nfl": "Play-by-play doesn't show coverage or blocking, so rarely targeted corners and double-teamed linemen are undersold.",
                "cfb": ("Play-by-play doesn't show coverage or blocking, so rarely targeted corners and double-teamed linemen are "
                        "undersold. In 2025, the play text named tacklers in only 45 percent of games.")},
     "deps": ["ep", "adjusted"],
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-12-01", ALL, "First release."),
                 ("patch", "2026-12-04", ALL, "Teammates who share an initial and last name, like Quinnen and Quincy "
                  "Williams, get their own plays. They used to get none."),
                 ("minor", "2026-12-23", NFL, "The regular season and postseason are separate. A postseason Value starts "
                  "from the player's regular-season one."),
                 ("patch", "2026-12-23", NFL, "An interception returned for a touchdown now counts for the defender who "
                  "caught it."),
                 ("patch", "2026-12-29", NFL, "When two players split a sack, both get half. It used to go to the second one "
                  "named, about 130 times a season. Sacks out of bounds and in the end zone count now too.")]},

    # ------------------------------------------------------------- playoffs
    {"id": "playoffs", "group": "post", "leagues": NFL, "name": "Playoff odds",
     "purpose": "Each team's division, seed, and round-by-round odds.",
     "method": ("10,000 simulated seasons with the game forecast, each shifting team strength by its Kalman "
                "uncertainty, with NFL seeding and tiebreakers. Injured starters come back on drawn dates."),
     "inputs": ("The game forecast, standings, schedule, and injury report: every remaining game's win probability at "
                "its site, records, and quarterback return odds."),
     "perf": perf_none(),
     "eval": None,
     "limits": "Skips the last tiebreakers, which compare points. It flips a coin there, and that's rare.",
     "deps": ["blend", "qb_return", "rest"],
     "trained": ("data", "recomputed with every update"),
     "changes": [NEW_NFL, ("minor", "2026-11-30", NFL, "Injured regular quarterbacks come back on dates drawn from the return curve."),
                 ("minor", "2026-12-07", NFL, "Teams with a locked seed are priced for resting starters in the last week."),
                 ("minor", "2026-12-29", NFL, "Ties use common games, strength of victory, and strength of schedule. They used to go "
                  "from conference record to a coin flip.")]},

    {"id": "cfp", "group": "post", "leagues": CFB, "name": "CFP odds",
     "purpose": "Each FBS team's conference title, playoff, and round-by-round odds.",
     "method": ("10,000 simulated seasons with the game forecast and Kalman-sized strength shifts, then the title "
                "games, the committee stand-in, and the 12-team bracket."),
     "inputs": ("The game forecast, standings, and schedule, and the bracket once it's announced: every remaining "
                "game's win probability, records, and conference title game slots."),
     "perf": perf_none(),
     "eval": None,
     "limits": "Only as good as the committee stand-in on the bubble. FCS playoffs aren't simulated.",
     "deps": ["blend", "cfp_selection"],
     "trained": ("data", "recomputed with every update"),
     "changes": [NEW_CFB, ("patch", "2026-12-08", CFB, "Conference title games are priced as regular-season games, "
                                                     "not bowls.")]},

    {"id": "cfp_selection", "group": "post", "leagues": CFB, "name": "Committee stand-in",
     "purpose": "An estimate of how the selection committee ranks teams.",
     "method": cfp_sel_method,
     "inputs": "Power ratings, records, and the committee's latest ranking.",
     "perf": perf_none("Never checked against past committee rankings."),
     "eval": None,
     "limits": "Can't see head-to-head results, quality wins, or the eye test.",
     "deps": ["power"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_CFB]},

    # ------------------------------------------------------------- prospects
    {"id": "draft", "group": "prospects", "leagues": CFB, "name": "Draft model",
     "purpose": "Each player's chance of being drafted next spring, and of going top 10, in the first round, or top 100.",
     "method": ("Two stages, each 70 percent gradient boosting and 30 percent ridge regression: the chance of being drafted, "
                "scaled so a season adds up to a usual draft, then the pick for drafted players."),
     "inputs": ("College stats, play-by-play, and bios since 2008, with NFL drafts 2009–2026: size, years since high school, "
                "seasons played, team and conference strength, per-game stats and shares of team production, EPA by role, and "
                "last season."),
     "perf": perf_draft,
     "eval": eval_draft,
     "limits": ("No offensive linemen (they have no individual stats), no combine or interviews, and no ages (birth dates are "
                "mostly on file for players who turned pro). First-round chances run low for the best players."),
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release."),
                 ("minor", "2026-12-24", CFB, "Age and class are gone. Birth dates are mostly on file for players who turned "
                  "pro, so they gave the answer away in testing. Current players have none, so the model expected 57 draft picks "
                  "this spring. Now it expects 199. A usual draft takes 200 of the players it ranks."),
                 ("patch", "2026-12-24", CFB, "Defenders get credit for every game. Box scores didn't list them all until 2024, and "
                  "that kept a third of drafted defenders out of training, Nick Bosa included."),
                 ("minor", "2026-12-24", CFB, "Each stage mixes in a ridge regression, with settings picked on earlier drafts only. "
                  "Picks are modeled on a bell curve, so the chances of going in the top 10 add up to 7 players a draft instead "
                  "of 3. The real number is 8.")]},

    {"id": "nfl_regular", "group": "prospects", "leagues": CFB, "name": "NFL regular model",
     "purpose": ("Each player's chance of becoming an NFL regular (a box-score line in 34+ games of the first four seasons), if "
                 "the player leaves college after this season."),
     "method": "Half gradient boosting and half ridge regression, for the chance and for expected NFL games.",
     "inputs": "College seasons since 2008 linked to NFL box scores, with the draft model's inputs at a player's final college season.",
     "perf": perf_regular,
     "eval": eval_regular,
     "limits": limits_regular,
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release."),
                 ("patch", "2026-12-24", CFB, "The table was missing 107 NFL regulars and counted 315 as busts, like J.J. Watt and "
                  "Ja'Marr Chase. Their last college season wasn't counted, or they sat out a year or went undrafted."),
                 ("minor", "2026-12-24", CFB, "Half the model is now gradient boosting. Its test only trains on classes whose four "
                  "NFL seasons were already over. It used to learn from careers nobody could have known about yet, which made "
                  "the results look better than they were.")]},

    {"id": "comps", "group": "prospects", "leagues": CFB, "name": "Drafted comps",
     "purpose": "The three past drafted players at the same position most like each prospect.",
     "method": "Nearest neighbors on standardized final-season features, within the position group.",
     "inputs": ("Every drafted player's final college season since 2008: height, weight, seasons played, team strength, "
                "conference, shares of team production, and best EPA impact."),
     "perf": perf_none(),
     "eval": None,
     "limits": "Raw similarity: every feature counts the same.",
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release."),
                 ("patch", "2026-12-24", CFB, "Compares seasons played instead of age and class. Current players have no birth date "
                  "on file, so age never counted for them.")]},

    # ------------------------------------------------------------- style
    {"id": "proe", "group": "style", "leagues": ALL, "name": "Expected pass rate",
     "purpose": "The chance of a pass on each neutral-situation play, to measure pass rate over expected.",
     "method": "Logistic regression, fit separately for each season.",
     "inputs": ("Play-by-play since 2008, downs 1 to 3 with the score within 10 in the first three quarters: down, "
                "distance, field position, time left in the half, score margin, and the two-minute warning."),
     "perf": perf_none("Descriptive: fit and used within the same season."),
     "eval": None,
     "limits": "No personnel, formation, or weather.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB]},

    {"id": "style", "group": "style", "leagues": ALL, "name": "Team style",
     "purpose": "How a team plays, apart from how good it is.",
     "method": ("Tendencies shrunk by play count and compared within each season, then varimax factor analysis (three "
                "dimensions per side) and k-means (five archetypes), named by hand."),
     "inputs": style_feats,
     "perf": perf_none("Descriptive, and not an input to the game models."),
     "eval": None,
     "limits": "Dimension and archetype names are readings, not facts.",
     "deps": ["proe"],
     "trained": ("run", "style", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB]},

    # ------------------------------------------------------------- betting lines
    {"id": "edge", "group": "market", "leagues": ALL, "name": "Edge model",
     "purpose": "How much of our gap from the betting line shows up in results; it picks which forecasts become simulated bets.",
     "method": edge_method,
     "inputs": edge_inputs,
     "perf": perf_edge,
     "eval": eval_edge,
     "limits": limits_edge,
     "deps": ["blend", "total"],
     "trained": ("run", "edge", "refit by hand after a backtest"),
     "changes": [("new", "2026-12-07", ALL, "First release."),
                 ("patch", "2026-12-08", ALL, "The season-by-season replay takes its cap from earlier seasons too, "
                  "like b and sd."),
                 ("minor", "2026-12-15", NFL, "A market-aware total: the current total line, moved b of the way "
                  "toward ours. It's graded on games with an opening and a closing total."),
                 ("patch", "2026-12-24", ALL, "Closing spreads and totals now cover every season through 2025. Most of 2024 and "
                  "2025 had none."),
                 ("patch", "2026-12-24", NFL, "Lines for 2012 and 2013 are the real closes. The ones we had named the wrong "
                  "favorite in 86 of 534 games, so those seasons were left out.")]},
]


# ------------------------------------------------------------------------ versions
def history(card: dict, lg: str) -> list[dict]:
    """The card's change log for one league, oldest first, each entry with the version it produced."""
    v, out = None, []
    for bump, date, leagues, note in card["changes"]:
        if lg not in leagues:
            continue
        if bump == "new":
            v = [1, 0, 0]
        elif v is None:
            raise ValueError(f"{card['id']}/{lg}: '{bump}' before 'new'")
        elif bump == "major":
            v = [v[0] + 1, 0, 0]
        elif bump == "minor":
            v = [v[0], v[1] + 1, 0]
        elif bump == "patch":
            v = [v[0], v[1], v[2] + 1]
        else:
            raise ValueError(f"{card['id']}: unknown bump {bump!r}")
        out.append({"v": ".".join(map(str, v)), "date": date, "note": note})
    return out


def cards_for(lg: str) -> list[dict]:
    return [c for c in CARDS if lg in c["leagues"]]


def upstream(card_id: str) -> list[str]:
    """The card and every model it's built on, through its dependencies' dependencies."""
    seen, todo = [], [card_id]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.append(i)
            todo += next((x.get("deps", []) for x in CARDS if x["id"] == i), [])
    return seen


# ------------------------------------------------------------------------ build
def _val(v, c: Ctx):
    v = by(c.lg, v)
    return v(c) if callable(v) else v


def name_of(card_id: str, lg: str, c: Ctx) -> str:
    return _val(next(x for x in CARDS if x["id"] == card_id)["name"], c)


def build(lg: str, root: Path = ROOT) -> dict:
    c = Ctx(lg, root)
    hist = {k["id"]: history(k, lg) for k in cards_for(lg)}
    out = []
    for k in cards_for(lg):
        h = hist[k["id"]]
        ev = _val(k.get("eval"), c)
        perf = dict(_val(k["perf"], c) or {"kind": "none"})
        perf["eval"] = ev
        trained = k["trained"]
        if trained[0] == "run":
            tr = {"label": "Last trained", "date": c.run(trained[1]), "cadence": trained[2]}
        else:
            tr = {"label": "Last refit" if "refit" in trained[1] else "Last run", "date": c.updated(), "cadence": trained[1]}
        if ev and ev.get("run"):  # results older than the model, or than anything it's built on
            newer = [(hist[i][-1]["date"], i == k["id"], i) for i in upstream(k["id"])
                     if i in hist and hist[i][-1]["date"] > ev["run"]]
            if newer:
                d, _, i = max(newer)  # the newest change; on a tie, the model's own
                perf["stale"] = {"name": None if i == k["id"] else name_of(i, lg, c), "v": hist[i][-1]["v"], "date": d}
        out.append({"id": k["id"], "group": by(lg, GROUPS[k["group"]]), "name": _val(k["name"], c),
                    "version": h[-1]["v"], "released": h[-1]["date"],
                    "purpose": _val(k["purpose"], c), "perf": perf, "method": _val(k["method"], c),
                    "inputs": _val(k["inputs"], c), "limits": _val(k["limits"], c),
                    "trained": tr, "changelog": list(reversed(h))})
    return {"league": lg, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "versioning": VERSIONING, "testing": TESTING, "groups": list(dict.fromkeys(x["group"] for x in out)),
            "models": out}


def write_all(root: Path = ROOT):
    """docs/<league>/data/models.json for every league with published data."""
    for lg in LEAGUES:
        d = root / "docs" / lg / "data"
        if d.is_dir():
            (d / "models.json").write_text(json.dumps(build(lg, root), ensure_ascii=False, separators=(",", ":")))
