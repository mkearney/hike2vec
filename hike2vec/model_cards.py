"""Model cards: one compact card per model the site uses, shown on each league's Method page.

Every card has a semantic version, MAJOR.MINOR.PATCH, worked out from its change log below:

* MAJOR: a new methodology, architecture, or redesign.
* MINOR: a meaningful improvement to the features, training, or modeling.
* PATCH: a bug fix or a small implementation correction.

Retraining on new data never changes a version. The last training run is shown on its own: from
artifacts/<league>/runs.json, which stamp() updates whenever a model is trained or backtested, or, for models refit
on every update (ratings, quarterback and player values), from the published data's own update time.

Performance numbers are read from the stored backtests when the cards are built, never typed in here. A card whose
model has no out-of-sample test says so. When a model (or one of its inputs) changed after its backtest ran, the card
says the results predate that version.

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

VERSIONING = ("Versions are MAJOR.MINOR.PATCH. Major: a new method or architecture. Minor: a meaningful feature, "
              "training, or modeling improvement. Patch: a bug fix. Retraining on new data doesn't change a version; "
              "each card shows its last training run separately.")
TESTING = ("Out-of-sample means scored on games the model never saw. A season-ahead backtest predicts each season with "
           "models trained only on earlier seasons, from data available the week before; forward-chained tests do the "
           "same one draft or class at a time. When a model changes after its backtest, its card says so until the "
           "next monthly rerun.")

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


def tiles(m: dict, rmse=True) -> list[dict]:
    out = [{"k": "Log loss", "v": f4(m["log_loss"]), "h": "Lower is better. A coin flip scores 0.6931."},
           {"k": "Picked right", "v": pct(m["accuracy"]), "h": "Share of games where the favorite won (ties left out)."},
           {"k": "Brier", "v": f4(m["brier"]), "h": "Mean squared error of the win probability. Lower is better."}]
    if rmse and m.get("rmse") is not None:
        out.append({"k": "Margin RMSE", "v": f"{m['rmse']:.1f}", "h": "Root mean squared error of the predicted margin, in points."})
    return out


SEASON_AHEAD = "Season-ahead backtest"


def game_eval(c: Ctx, key: str, what: str) -> dict | None:
    allm = c.bt("all").get(key)
    if not allm:
        return None
    seasons = (c.A("backtest.json") or {}).get("seasons")
    return {"method": what, "period": f"seasons {span(*seasons)}" if seasons else None,
            "n": f"{num(allm['n'])} games", "run": c.run("game_backtest")}


# ------------------------------------------------------------------------ performance per card
def season_label(lg, s):
    return str(s) if s else "this season"


def perf_blend(c: Ctx):
    m = c.bt("all").get("blend")
    if not m:
        return None
    notes = []
    ln = c.bt("lines")
    if ln.get("line") and ln.get("blend"):
        notes.append(f"Closing lines: {f4(ln['line']['log_loss'])} on {num(ln['blend']['n'])} games "
                     f"(this model {f4(ln['blend']['log_loss'])}).")
    s = (c.D("games.json") or {}).get("summary") or {}
    if s.get("n"):
        season = (c.D("meta.json") or {}).get("season")
        line = s.get("lines") or {}
        extra = f"; closing line {f4(line['line'])}" if line.get("n") and line.get("line") is not None else ""
        notes.append(f"Live, {season_label(c.lg, season)}: {num(s['n'])} games, {pct(s['accuracy'])} right, "
                     f"log loss {f4(s['log_loss'])}{extra}.")
    if (t := track_note(c)):
        notes.append(t)
    return {"kind": "oos", "tiles": tiles(m), "notes": notes}


MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def track_note(c: Ctx, hours=48):
    """The Track record tab's headline, from the copy of hoop2vec's track.json the deploy puts in docs/data/."""
    t = ((c._load(c.root / "docs" / "data" / "track.json") or {}).get("leagues") or {}).get(c.lg) or {}
    s = t.get("summary") or {}
    if not s.get("n") or s.get("miss_model") is None:
        return None
    since = ""
    if t.get("since"):
        _, mo, d = t["since"][:10].split("-")
        since = f" since {MONTHS[int(mo) - 1]} {int(d)}"
    out = (f"Track record{since}: {num(s['n'])} forecast{'' if s['n'] == 1 else 's'} locked {hours} hours before kickoff, next to the line "
           f"posted then. Ours was closer to the final margin {pct(s['closer'], 0)} of the time. Its average miss "
           f"was {s['miss_model']:.1f} points; the line's was {s['miss_line']:.1f}.")
    return out + (" That's too few games to say much yet." if s["n"] < 500 else "")


def limits_blend(c: Ctx):
    ln = c.bt("lines")
    if ln.get("line") and ln.get("blend"):
        gap = ln["blend"]["log_loss"] - ln["line"]["log_loss"]
        if gap > 0:
            return f"Closing lines still beat it, by {gap:.4f} log loss: they see injuries, weather, and news it doesn't."
    return "Doesn't see weather, late injury news, or market moves."


def perf_backtest(key):
    def f(c: Ctx):
        m = c.bt("all").get(key)
        if not m:
            return None
        notes = []
        v = m.get("vs_ref")
        if v and key != "linear":
            notes.append(f"vs the linear model, same games: {sgn(v['delta'])} log loss "
                         f"(95% CI {sgn(v['lo'])} to {sgn(v['hi'])}).")
        return {"kind": "oos", "tiles": tiles(m), "notes": notes}
    return f


def limits_net(c: Ctx):
    v = (c.bt("all").get("net") or {}).get("vs_ref")
    if v and v["delta"] > 0:
        return "Hard to interpret, and no better than the linear model in the backtest, so the blend leans on the linear model."
    return "Hard to interpret: the Matchups page shows a forecast's parts, not its reasons."


def perf_total(c: Ctx):
    r = (c.A("backtest.json") or {}).get("total_rmse")
    if r is None:
        return {"kind": "none", "text": "Not backtested yet."}
    e = _edge(c, "total")
    text = "Only the error of the predicted total is stored."
    if e.get("n"):
        text = (f"Against betting totals: about {round(100 * e['b'])} percent of the gap between our total and the "
                f"line showed up in results, over {num(e['n'])} games ({span(*e['seasons'])}). The Edge model card "
                "has the replay.")
    return {"kind": "oos", "tiles": [{"k": "Total RMSE", "v": f"{r:.1f}", "h": "Root mean squared error of the combined score, in points."}],
            "text": text}


def _edge(c: Ctx, market="spread"):
    return (c.A("edge.json") or {}).get(market) or {}


BREAK_EVEN = "At −110 a bet has to win 52.4 percent of the time to break even."


def edge_approach(c: Ctx):
    s, t = _edge(c), _edge(c, "total")
    if not s:
        return "Not fit yet."
    out = ("One slope per market, fit through zero: result minus line = b × (our forecast minus line). For spreads b "
           f"is {s['b']:.2f}, so about {round(100 * s['b'])} percent of the gap between our margin and the line shows "
           "up in results.")
    if t:
        out += f" For totals it's {t['b']:.2f}."
    out += (f" The chance our side wins is Φ(b × gap ÷ sd), where sd is {s['sd']:.1f} points for spreads"
            + (f" and {t['sd']:.1f} for totals" if t else "") + f". Gaps past {s['cap']:g} points"
            + (f" ({t['cap']:g} for totals)" if t and t["cap"] != s["cap"] else "") + " count as that size, since a bigger gap more often means "
            "news the forecast missed. A pick is a bet when its expected return at the posted price is above zero. "
            "The game models never see a line.")
    return out


def edge_data(c: Ctx):
    s, t = _edge(c), _edge(c, "total")
    if not s:
        return "The season-ahead backtest's games with a sportsbook line."
    out = (f"The season-ahead backtest's forecasts for {num(s['n'])} games with a sportsbook's closing spread "
           f"({span(*s['seasons'])}): the books' median close through 2023, one book's after that.")
    if t:
        out += (f" Totals: {num(t['n'])} games ({span(*t['seasons'])}). Before 2025 they use a consensus total, which "
                "is sometimes the opening number.")
    return out


def _record(x):
    return f"{num(x['w'])}-{num(x['l'])}, {pct(x['win'])} right, {spct(x['roi'])} per bet"


def perf_edge(c: Ctx):
    r = _edge(c).get("replay")
    if not r:
        return {"kind": "none", "text": "Not tested yet."}
    b, p = r["bets"], r["picks"]
    notes = [f"Our side of every spread: {_record(p)}."]
    rt = _edge(c, "total").get("replay")
    if rt:
        notes.append(f"Totals, {span(*rt['seasons'])}: " + (f"bets {_record(rt['bets'])}; " if rt["bets"]["n"]
                                                              else "no picks flagged as bets; ")
                     + f"every pick {_record(rt['picks'])}.")
    return {"kind": "oos", "tiles": [
        {"k": "Spread bets won", "v": pct(b["win"]), "h": "Share of flagged bets that covered the closing spread. " + BREAK_EVEN},
        {"k": "Return per bet", "v": spct(b["roi"]), "h": "Profit per unit risked, at −110."},
        {"k": "Spread bets", "v": num(b["n"]), "h": "Picks the replay flagged as bets."}],
        "text": "Each season replayed with b fit on earlier seasons only, graded against the closing line. " + BREAK_EVEN,
        "notes": notes}


def eval_edge(c: Ctx):
    r = _edge(c).get("replay")
    if not r:
        return None
    return {"method": "Season-by-season replay, b fit on earlier seasons only, at −110",
            "period": f"seasons {span(*r['seasons'])}",
            "n": f"{num(r['picks']['n'])} games, {num(r['bets']['n'])} spread bets", "run": c.run("edge")}


def limits_edge(c: Ctx):
    weak = []
    for m, label in (("spread", "spreads"), ("total", "totals")):
        e = _edge(c, m)
        if e.get("b_se") and e["b"] - 1.96 * e["b_se"] <= 0:
            lo, hi = (f"{x:.2f}".replace("-", "−") for x in (e["b"] - 1.96 * e["b_se"], e["b"] + 1.96 * e["b_se"]))
            weak.append(f"{label} {lo} to {hi}")
    out = ("It's fit on closing lines, but picks lock 48 hours before kickoff at the line posted then. The bets are "
           "simulated; no money is involved.")
    if weak:
        out = (f"The 95 percent interval for b includes zero: {', '.join(weak)}. " if len(weak) == 1 else
               f"The 95 percent intervals for b include zero: {', '.join(weak)}. ") + out
    return out


def perf_rest(c: Ctx):
    r = c.A("rest.json")
    if not r:
        return {"kind": "none", "text": "Not tested yet."}
    f = r["forward"]
    return {"kind": "oos", "tiles": [
        {"k": "Teams", "v": num(r["teams"]), "h": "Teams with a locked seed going into the last week."},
        {"k": "Off by", "v": f"{r['actual'] - r['forecast']:+.1f}".replace("-", "−"),
         "h": "How far their margins fell short of the forecast without the flag, in points."},
        {"k": "Log loss", "v": f4(f["after"]), "h": f"Those games, with the shift fit on earlier seasons. Without it: {f4(f['before'])}."}],
        "text": (f"With the shift fit on earlier seasons only, log loss on those games falls from {f4(f['before'])} to "
                 f"{f4(f['after'])} (95% CI {sgn(f['lo'])} to {sgn(f['hi'])}). Closing lines had already priced it in.")}


def eval_rest(c: Ctx):
    r = c.A("rest.json")
    if not r:
        return None
    return {"method": "Season-ahead forecasts of last-week games, shifted for teams with a locked seed",
            "period": f"seasons {span(*r['seasons'])}", "n": f"{num(r['teams'])} teams", "run": c.run("rest")}


def perf_none(text):
    return lambda c: {"kind": "none", "text": text}


def perf_qb(c: Ctx):
    a = c.A("ablation.json")
    if not a:
        return {"kind": "none", "text": "Not tested yet."}
    return {"kind": "oos", "tiles": [
        {"k": "Log loss, with QB", "v": f4(a["with_qb"]), "h": "Linear game model with the quarterback inputs."},
        {"k": "Without QB", "v": f4(a["without_qb"]), "h": "The same model refit without them."},
        {"k": "Gain", "v": sgn(a["without_qb"] - a["with_qb"]), "h": "How much worse the forecast gets without quarterbacks."}],
        "text": (f"Tested by what it adds to game forecasts (95% CI {sgn(a['lo'])} to {sgn(a['hi'])}). "
                 "Quarterback values themselves have no direct test.")}


def eval_qb(c: Ctx):
    a = c.A("ablation.json")
    seasons = (c.A("backtest.json") or {}).get("seasons")
    if not a:
        return None
    return {"method": "Season-ahead backtest of the linear model with and without quarterback inputs",
            "period": f"seasons {span(*seasons)}" if seasons else None, "n": f"{num(a['n'])} games",
            "run": c.run("game_backtest")}


def perf_cfp_sel(c: Ctx):
    p = c.D("playoffs.json") or {}
    out = {"kind": "none", "text": "Not backtested against past committee rankings."}
    if p.get("loss_pts") is not None:
        out["tiles"] = [{"k": "Points per loss", "v": f"{p['loss_pts']:g}", "h": "Today's penalty in the resume score."}]
        out["text"] += (" Fit today to the committee's latest top 25." if p.get("ranking")
                        else " No committee ranking to fit yet, so the default penalty is in use.")
    return out


def _pb(c: Ctx):
    return c.A("prospects_backtest.json") or {}


def perf_draft(c: Ctx):
    d = _pb(c).get("draft")
    if not d:
        return {"kind": "none", "text": "Not backtested yet."}
    m, b = d["model"], d["baseline"]
    notes = [f"Baseline logistic model on position, weight, class, and team strength: AUC {b['auc_drafted']:.3f}, "
             f"pick order {b['spearman_pick']:.2f}."]
    ve = d.get("vs_espn") or {}
    if ve.get("espn") is not None:
        notes.append(f"An expert final big board, after the combine, orders its {num(ve['n'])} listed players at "
                     f"{ve['espn']:.2f} (this model {ve['model']:.2f}).")
    return {"kind": "oos", "tiles": [
        {"k": "AUC, drafted", "v": f"{m['auc_drafted']:.3f}", "h": "Ranks drafted above undrafted players. 1 is perfect, 0.5 is chance."},
        {"k": "AUC, 1st round", "v": f"{m['auc_first']:.3f}", "h": "Ranks first-round picks above everyone else."},
        {"k": "Pick order (ρ)", "v": f"{m['spearman_pick']:.2f}", "h": "Spearman correlation of board rank with actual pick, among drafted players."}],
        "notes": notes}


def eval_draft(c: Ctx):
    d = _pb(c).get("draft")
    if not d:
        return None
    return {"method": "Forward-chained by draft", "period": f"drafts {span(*d['years'])}",
            "n": f"{num(d['n_rows'])} player-seasons, {num(d['n_drafted'])} drafted", "run": c.run("prospects_backtest")}


def limits_draft(c: Ctx):
    bl = ((_pb(c).get("draft") or {}).get("vs_espn") or {}).get("blend") or {}
    base = "No offensive linemen (no individual stats), and no combine or interviews."
    if bl.get("drafts"):
        return (f"{base} Blending it into an expert final board helped in {bl['wins']} of {bl['drafts']} drafts: "
                "its job is the early-season board.")
    return base


def perf_regular(c: Ctx):
    s = _pb(c).get("success")
    if not s:
        return {"kind": "none", "text": "Not backtested yet."}
    m, b, ds = s["model"], s["baseline"], s.get("draft_slot") or {}
    notes = [f"Baseline logistic model: AUC {b['auc_all']:.3f} overall, {b['auc_drafted']:.3f} among drafted players."]
    if ds.get("auc_drafted"):
        notes.append(f"Actual draft slot alone, among drafted players: AUC {ds['auc_drafted']:.3f}.")
    return {"kind": "oos", "tiles": [
        {"k": "AUC, all players", "v": f"{m['auc_all']:.3f}", "h": "Ranks future regulars above everyone else. 1 is perfect."},
        {"k": "AUC, drafted", "v": f"{m['auc_drafted']:.3f}", "h": "The same, among drafted players only: the hard part."},
        {"k": "Regulars", "v": num(s["n_success"]), "h": "Players in the test classes who became NFL regulars."}], "notes": notes}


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
        return (f"Among drafted players, the real draft slot ranks them better (AUC {ds['auc_drafted']:.3f} vs "
                f"{m['auc_drafted']:.3f}).")
    return "Box-score stats only: no measurements beyond height and weight."


def _wp(c: Ctx):
    return c.A("wp_backtest.json") or {}


def perf_wp(c: Ctx):
    b = _wp(c)
    if not b.get("full"):
        return {"kind": "none", "text": "Not backtested yet."}
    m, q = b["full"], b.get("by_quarter") or {}
    worst = max(b.get("calibration") or [], key=lambda x: abs(x["pred"] - x["obs"]), default=None)
    notes = [f"The pregame forecast alone, held all game: {f4(b['pre']['log_loss'])}. The same model without the "
             f"pregame forecast: {f4(b['bare']['log_loss'])}."]
    if q.get("Q1") and q.get("Q4"):
        notes.append(f"By quarter: {f4(q['Q1']['full'])} in the first (pregame forecast alone "
                     f"{f4(q['Q1']['pre'])}), {f4(q['Q4']['full'])} in the fourth.")
    if worst:
        notes.append(f"Its widest miss: plays given {round(100 * worst['pred'])} percent were won "
                     f"{round(100 * worst['obs'])} percent of the time.")
    return {"kind": "oos", "tiles": [
        {"k": "Log loss", "v": f4(m["log_loss"]), "h": "Per play. Lower is better. A coin flip scores 0.6931."},
        {"k": "Brier", "v": f4(m["brier"]), "h": "Mean squared error of the win probability, per play. Lower is better."},
        {"k": "Calibration gap", "v": f"{100 * b['ece']:.1f}%", "h": (
            "Plays grouped by their win probability in tenths: the average gap between the predicted and actual win "
            "rate, in percentage points.")}], "notes": notes}


def eval_wp(c: Ctx):
    b = _wp(c)
    if not b.get("full"):
        return None
    return {"method": "Season-ahead backtest, play by play", "period": f"seasons {span(*b['seasons'])}",
            "n": f"{num(b['plays'])} plays in {num(b['games'])} games", "run": c.run("wp_backtest")}


# ------------------------------------------------------------------------ dynamic text
def w_net(c: Ctx):
    b = c.A("blend.json") or {}
    return f"{round(100 * b['w_net'])}%" if "w_net" in b else "a backtest-chosen share"


def sigma(c: Ctx):
    b = c.A("blend.json") or {}
    return f"{b['sigma']:.1f} points" if "sigma" in b else "a σ"


def plays(c: Ctx):
    n = (c.D("meta.json") or {}).get("n_plays")
    return f" ({num(n)} plays)" if n else ""


def style_feats(c: Ctx):
    m = c.A("style/style_model.json") or {}
    no = len((m.get("offense") or {}).get("features", []))
    nd = len((m.get("defense") or {}).get("features", []))
    base = {"nfl": ("Pass rate over expected, deep shots, shotgun and no-huddle rates, pace, edge runs, scrambles, sacks, "
                    "fourth-down calls, explosive plays, success rates"),
            "cfb": "Pass rate over expected, pace, sacks, fourth-down calls, explosive plays, success rates, third downs"}[c.lg]
    return f"{base} ({no} offensive and {nd} defensive)." if no else base + "."


GAMES = {"nfl": "Every NFL game since 2009", "cfb": "Every Division I game (FBS and FCS) since 2009"}
RATINGS = {"nfl": "Every NFL game since 2008", "cfb": "Every Division I game since 2008"}
NEW_NFL, NEW_CFB = ("new", "2026-11-26", NFL, "First release."), ("new", "2026-11-27", CFB, "First release.")
RECENT = ("minor", "2026-11-27", NFL, "Recent seasons count more in training (0.8 per season back).")
WX_FORECAST_CFB = ("minor", "2026-12-08", CFB, "Past games use the day-before weather forecast instead of the weather "
                   "that happened, which no forecast made before kickoff could know.")
LEVEL_FIX = ("patch", "2026-12-08", CFB, "A team that moved up from FCS starts each of its FCS seasons at the FCS "
             "level. It used to get its current level in every season, which the backtest couldn't have known.")

CARDS = [
    # ------------------------------------------------------------- game forecasts
    {"id": "blend", "group": "game", "leagues": ALL, "name": "Game forecast",
     "purpose": "The live forecast: every game's predicted margin and win probability, and the Power ratings.",
     "approach": lambda c: (f"Weighted average of the network and linear margins ({w_net(c)} network, chosen by "
                            f"backtest). Win probability = Φ(margin ÷ σ), σ = {sigma(c)} from out-of-sample errors."),
     "data": "Both models' season-ahead forecasts, to pick the weight and σ.",
     "features": "The network's and the linear model's margins.",
     "perf": perf_blend,
     "eval": lambda c: game_eval(c, "blend", SEASON_AHEAD + "; each season's weight and σ picked on earlier seasons"),
     "limits": limits_blend,
     "inputs": ["network", "linear"],
     "trained": ("run", "game_models", "weight and σ re-picked at the monthly retrain"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("patch", "2026-12-08", ALL, "A game's stored forecast is the last one made before kickoff. Runs "
                  "during a game used to replace it, so a finished game often showed the season-ahead forecast."),
                 ("minor", "2026-12-08", ALL, "A refresh about an hour before kickoff stores each game's forecast after "
                  "the last injury news.")]},

    {"id": "network", "group": "game", "leagues": ALL, "name": "Matchup network",
     "purpose": "Predicts the margin from both teams' full feature vectors, so it can find interactions.",
     "approach": ("Small neural network (scikit-learn, two hidden layers of 24 and 12), trained on both orientations "
                  "of every game and averaged so it's antisymmetric. 5-seed ensemble."),
     "data": lambda c: f"{GAMES[c.lg]}. The live model sees completed seasons only.",
     "features": ("15 per team: adjusted points and EPA (this season and last), games played, Elo, Kalman, quarterback "
                  "value and gap to recent starters, rest, travel. Plus home, playoff, and week."),
     "perf": perf_backtest("net"),
     "eval": lambda c: game_eval(c, "net", SEASON_AHEAD),
     "limits": limits_net,
     "inputs": ["adjusted", "elo", "kalman", "qb", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT]},

    {"id": "linear", "group": "game", "leagues": ALL, "name": "Linear game model",
     "purpose": "Predicts the home margin from the gaps between the two teams.",
     "approach": "Ridge regression with no intercept, so swapping the teams flips the forecast. Penalty chosen by cross-validation.",
     "data": lambda c: f"{GAMES[c.lg]}. The live model sees completed seasons only.",
     "features": lambda c: ("Net points and EPA, this season and last (also scaled by games played), Elo, Kalman, "
                            "quarterback value and gap, rest, travel, home field."
                            + (" Two weather inputs: how much colder or warmer the game is than each team's home "
                               "normal, and the wind times each side's passing and running edges. Recruiting talent: "
                               "the grades of each team's best signees over its last four classes, which counts most "
                               "early in the season." if c.lg == "cfb" else
                               " Healthy roster value: the share of the salary cap a team pays the non-quarterbacks "
                               "on its roster that week, minus players listed out. In the last week of the regular "
                               "season, whether a team's playoff seed is already settled.")),
     "perf": perf_backtest("linear"),
     "eval": lambda c: game_eval(c, "linear", SEASON_AHEAD),
     "limits": lambda c: ("Effects add in straight lines, so style matchups are limited to the wind terms. Past games "
                          "use the weather forecast from the day before; games more than a week out use the venue's "
                          "normal weather."
                          if c.lg == "cfb" else
                          "Effects add in straight lines, so no style matchups. Weather, roofs, altitude, and how far a "
                          "team is from its home climate were tested as inputs and didn't make forecasts better. "
                          "Neither did coach, team, or quarterback records against the spread, or a home-built DVOA. "
                          "Roster value starts in 2016; earlier seasons get the league average."),
     "inputs": ["adjusted", "elo", "kalman", "qb", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT,
                 ("minor", "2026-12-05", CFB, "A team playing far colder than its home normal loses about a point per 10 "
                  "degrees, and in the wind a passing edge counts for less and a running edge for more."),
                 ("minor", "2026-12-07", NFL, "Two inputs: healthy roster value, and in the final regular-season week "
                  "whether a team's seed is settled (those teams did about 7 points worse than forecast)."),
                 ("minor", "2026-12-07", CFB, "Recruiting talent over the last four classes is an input."),
                 ("patch", "2026-12-08", NFL, "Roster value counts the last year of each contract extension. It used "
                  "to drop it, so about 15 well-paid players a season counted at a minimum salary."),
                 WX_FORECAST_CFB]},

    {"id": "total", "group": "game", "leagues": ALL, "name": "Total points model",
     "purpose": "Predicts the combined score, which turns the margin into predicted final scores.",
     "approach": "Ridge regression, penalty chosen by cross-validation.",
     "data": lambda c: f"{GAMES[c.lg]}.",
     "features": ("Both teams' adjusted points scored and allowed (this season and last, scaled by games played), "
                  "their EPA, last season's league scoring, and the conditions: roof, temperature, wind, rain, snow, "
                  "and elevation."),
     "perf": perf_total,
     "eval": lambda c: game_eval(c, "linear", SEASON_AHEAD),
     "limits": ("No pace or betting total as inputs. Past games use what the weather service forecast the day before "
                "for the nearest airport, so the backtest knows no more than a forecast could. Games in the coming week "
                "use the current forecast, and later games the venue's normal weather for that date."),
     "inputs": ["adjusted", "ep"],
     "trained": ("run", "game_models", "retrained monthly"),
     "changes": [NEW_NFL, NEW_CFB, RECENT,
                 ("minor", "2026-12-05", ALL, "Roof, temperature, wind, rain, snow, and elevation are inputs."),
                 ("minor", "2026-12-08", ALL, "Past games use the day-before weather forecast instead of the weather "
                  "that happened, which no forecast made before kickoff could know.")]},

    {"id": "rest", "group": "game", "leagues": NFL, "name": "Locked-seed rest flag",
     "purpose": "Marks teams with nothing left to play for in the last regular-season week, since they often rest starters.",
     "approach": ("Once only the last week is left, the playoff odds' seeding rules run on every win/loss "
                  "combination of the remaining games. A team that gets the same seed in all of them is locked. The "
                  "flag is an input to the linear game model, which prices it at about 8 points, and the playoff odds "
                  "use the same margins."),
     "data": "Standings and the last week's schedule. The size of the shift comes from every last week since 2012.",
     "features": "Records, head-to-head, division and conference records, and the remaining games.",
     "perf": perf_rest,
     "eval": eval_rest,
     "limits": ("Only 27 teams to learn from, so the size of the shift is rough. Coaches decide how much to rest, and "
                "the flag can't see that. Only the last week is flagged, though a team locked earlier sometimes rests "
                "a week sooner."),
     "trained": ("run", "rest", "checked against past seasons once"),
     "changes": [("new", "2026-12-07", NFL, "First release.")]},

    {"id": "wp", "group": "game", "leagues": ALL, "name": "In-game win probability",
     "purpose": {"cfb": ("The live game pages for games with a ranked team, conference title games, bowls, and the "
                         "playoffs: before every play, the chance that the team with the ball wins."),
                 "*": "The live game page: before every play, the chance that the team with the ball wins."},
     "approach": {"cfb": ("Gradient-boosted classifier (scikit-learn HistGradientBoosting, 200 trees), fit on college "
                          "plays only. More points, better field position, a better pregame forecast, and more timeouts "
                          "can only raise a team's chance. Overtime gets a small logistic regression of its own, since "
                          "each team gets the ball at the 25 in turn and a lead there is far from safe. Both run in the "
                          "reader's browser, on the same plays the page shows."),
                  "*": ("Gradient-boosted classifier (scikit-learn HistGradientBoosting, 200 trees). More points, better field "
                        "position, a better pregame forecast, and more timeouts can only raise a team's chance. It runs in "
                        "the reader's browser, on the same plays the page shows.")},
     "data": {"cfb": ("Every play with a down in a Division I game since 2012, each with that game's pregame forecast "
                      "from the season-ahead backtest."),
              "*": "Every NFL play with a down since 2012, each with that game's pregame forecast from the season-ahead backtest."},
     "features": ("Score difference (also scaled up as the clock runs down), the pregame predicted margin, expected "
                  "points, seconds left in the game and the half, down, distance, yard line, both teams' timeouts, "
                  "home field, who gets the second-half kickoff, and overtime."),
     "perf": perf_wp,
     "eval": eval_wp,
     "limits": {"cfb": ("Doesn't see injuries during the game, weather, or who's kicking. The overtime model learns "
                        "from about 700 games and sees only the score, expected points, and the pregame forecast, so "
                        "its numbers are rough. The clock rule on first downs changed in 2023, and the model learns "
                        "from seasons on both sides of it."),
                "*": ("Doesn't see injuries during the game, weather, or who's kicking. Overtime has only a few dozen games "
                      "to learn from, and its rules changed in 2022 and 2024.")},
     "inputs": ["blend", "ep"],
     "trained": ("run", "wp", "retrained monthly"),
     "changes": [("new", "2026-12-04", NFL, "First release."), ("new", "2026-12-08", CFB, "First release.")]},

    # ------------------------------------------------------------- team ratings
    {"id": "ep", "group": "ratings", "leagues": ALL, "name": "Expected points (EPA)",
     "purpose": "Values every play: the average next score in the half, given down, distance, field position, and time.",
     "approach": {"cfb": ("Gradient-boosted regression (scikit-learn HistGradientBoosting) on the next score in the half "
                          "(+7 to −7). College gets its own model; overtime is left out."),
                  "*": "Gradient-boosted regression (scikit-learn HistGradientBoosting) on the next score in the half (+7 to −7)."},
     "data": lambda c: f"Play-by-play, every play since 2008{plays(c)}.",
     "features": "Down, distance, yard line, seconds left in the half, goal-to-go, two-minute warning.",
     "perf": perf_none("No out-of-sample test stored. Its value shows up through the ratings and forecasts built on it."),
     "eval": None,
     "limits": "Ignores the score, timeouts, and team strength, like most public EP models.",
     "trained": ("run", "ep", "refit at the monthly retrain"),
     "changes": [NEW_NFL, NEW_CFB,
                 ("patch", "2026-12-08", ALL, "Touchdowns count on the play that scored them. A 0-0 score shown on a "
                  "timeout late in a game no longer wipes out the points before it (10 NFL games in 2026). Points the "
                  "running score shows a play early or late move to the scoring play.")]},

    {"id": "adjusted", "group": "ratings", "leagues": ALL, "name": "Adjusted ratings",
     "purpose": "Opponent-adjusted offense and defense: points, EPA per play, pass and run EPA, success rate.",
     "approach": {"nfl": ("Weighted ridge regressions solved before every week from the season so far; a game's weight "
                          "halves every 4 weeks. The end-of-season fit is next season's prior."),
                  "cfb": ("Weighted ridge regressions solved before every week from the season so far. FCS teams share "
                          "an offense and a defense level term, so each one is pulled toward the FCS average. The "
                          "end-of-season fit is next season's prior.")},
     "data": lambda c: f"{RATINGS[c.lg]}, with play-by-play.",
     "features": "Points, EPA per play, pass and run EPA, success rate, opponent, home field.",
     "perf": perf_backtest("points"),
     "eval": lambda c: game_eval(c, "points", SEASON_AHEAD + " of adjusted points alone"),
     "limits": "In the first weeks of a season it leans on last season's prior.",
     "inputs": ["ep"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, ("minor", "2026-11-27", NFL, "A game's weight halves every 4 weeks, so ratings follow form."),
                 ("minor", "2026-12-08", CFB, "FCS teams are pulled toward the FCS average instead of the FBS one.")]},

    {"id": "kalman", "group": "ratings", "leagues": ALL, "name": "Dynamic rating (Kalman)",
     "purpose": "One strength number per team that drifts a little each week and a lot between seasons.",
     "approach": {"nfl": "Kalman filter on game margins: weekly drift 0.9 points, 65% carried between seasons, home edge 2.0.",
                  "cfb": ("Kalman filter on game margins: weekly drift 1.2 points, 70% carried between seasons, home edge "
                          "2.5. FCS teams start 25 points below an average FBS team.")},
     "data": lambda c: f"{RATINGS[c.lg]}: scores and sites.",
     "features": "Margin, home or neutral site, last season's rating.",
     "perf": perf_backtest("kalman"),
     "eval": lambda c: game_eval(c, "kalman", SEASON_AHEAD + " of the rating alone"),
     "limits": "Sees only margins: not who played or how.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, LEVEL_FIX]},

    {"id": "elo", "group": "ratings", "leagues": ALL, "name": "Elo",
     "purpose": "The classic football rating: a simple baseline and one input to the game models.",
     "approach": {"nfl": "Elo with a margin-of-victory multiplier: K 20, home edge 48, a third of the way back to average between seasons.",
                  "cfb": ("Elo with a margin-of-victory multiplier: K 25, home edge 62, 30% of the way back to the level's "
                          "average between seasons.")},
     "data": lambda c: f"{RATINGS[c.lg]}: winners, margins, and sites.",
     "features": "Winner, margin, site.",
     "perf": perf_backtest("elo"),
     "eval": lambda c: game_eval(c, "elo", SEASON_AHEAD + " of the rating alone"),
     "limits": "Knows nothing about quarterbacks, injuries, or how a team won.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB, LEVEL_FIX]},

    # ------------------------------------------------------------- players
    {"id": "qb", "group": "players", "leagues": ALL, "name": "Quarterback value",
     "purpose": ("Each passer's value per play above league average before every game, the projected starter's gap to "
                 "the usual one, and, when the call hangs on a Questionable listing, each quarterback's chance to start."),
     "approach": {"nfl": ("Half EPA per play (dropbacks and designed runs), half Total QBR on the same scale, each "
                          "shrunk toward a prior worth 250 plays, set by draft slot: −0.10 first round, −0.20 rounds 2–3, "
                          "−0.30 otherwise. Last season counts 60%, the one before 36%. A starter listed Questionable "
                          "starts 61% of the time, a regular coming back with that listing 41%."),
                  "cfb": ("Half EPA per play (dropbacks and quarterback runs), half Total QBR on the same scale "
                          "where it exists, each shrunk toward a flat −0.08 prior worth 250 plays. Last season counts "
                          "60%, the one before 36%.")},
     "data": {"nfl": ("Play-by-play and box scores (Total QBR) since 2008, NFL draft records, the injury report, "
                      "depth charts. The Questionable odds come from archived injury reports, 2016–2025."),
              "cfb": ("Play-by-play and box scores since 2008 (Total QBR for FBS games); depth charts where "
                      "available.")},
     "features": {"nfl": ("Dropbacks (passes, sacks, scrambles), designed runs, EPA, Total QBR, draft slot, who started, "
                          "injury-report status."),
                  "cfb": "Dropbacks (passes and sacks), quarterback runs, EPA, Total QBR, who started."},
     "perf": perf_qb,
     "eval": eval_qb,
     "limits": {"nfl": ("QBR is an outside model, and its opponent adjustment may use opponents' full seasons, so older "
                        "box scores can carry a little hindsight. The Questionable odds are fixed, not read from "
                        "practice reports."),
                "cfb": ("College text doesn't flag scrambles, so they count as runs, not dropbacks. There's no QBR "
                        "for FCS games, so those quarterbacks are valued on EPA alone.")},
     "inputs": ["ep"],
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
                                              "after the game.")]},

    {"id": "qb_return", "group": "players", "leagues": NFL, "name": "Quarterback return odds",
     "purpose": "The chance an injured regular starter is back by a given week, for playoff odds.",
     "approach": ("Kaplan-Meier curve on every absence of an above-average regular since 2008, conditioned on weeks "
                  "already missed. Injured reserve means at least four weeks."),
     "data": "Game starters since 2008 and the current injury report.",
     "features": "Weeks missed so far, injured-reserve status, season-ending reports.",
     "perf": perf_none("Not backtested."),
     "eval": None,
     "limits": "One curve for every injury: a sprain and a fracture look the same.",
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-11-30", NFL, "First release.")]},

    {"id": "player_epa", "group": "players", "leagues": ALL, "name": "Player EPA",
     "purpose": "Production in context for passers, runners, and receivers, in EPA per play and points per game.",
     "approach": ("EPA per play by role, shrunk toward a typical backup (250 dropbacks, 120 rushes, 80 targets of prior "
                  "weight). Impact is points per game above that backup."),
     "data": "Play-by-play and box scores since 2008.",
     "features": "Dropbacks, designed runs, targets, and the EPA of each.",
     "perf": perf_none("Not evaluated: a measure of production, not a forecast."),
     "eval": None,
     "limits": "Offensive linemen get box-score lines only (defenders have their own card), and passers and receivers share credit.",
     "inputs": ["ep"],
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB]},

    {"id": "defender_epa", "group": "players", "leagues": ALL, "name": "Defender EPA",
     "purpose": "Which defenders make the most valuable plays, in EPA per game and points per game above replacement.",
     "approach": ("The play text names who made each play: sackers, interceptors, forced fumbles, QB hits, and tacklers. "
                  "Each play is worth what this offense usually gets on that kind of play (league average plus its "
                  "adjusted EPA per play) minus what it got, split among the defenders named. Tackles count only on "
                  "failed plays, at a quarter of their share. Pass breakups come from the box score at the average value "
                  "of an incompletion. Value is EPA per game, shrunk toward a below-average regular (6 games of prior "
                  "weight); Impact is points per game above a replacement-level player in the same position group."),
     "data": "Play-by-play and box scores. NFL since 2009; college since 2025, the first season its play text names tacklers again.",
     "features": "Sacks, interceptions, forced fumbles, QB hits, stops, and pass breakups, each with the EPA of its play.",
     "perf": perf_none("Not a forecast. Summed over a team's defenders, last season's values predict this season's team "
                       "defense better than box-score counts do (research/defense.md)."),
     "eval": None,
     "limits": ("Play-by-play doesn't show coverage or blocking, so cornerbacks who are rarely targeted and "
                "linemen who draw double teams are undersold, and the tackle weight was chosen on the same NFL seasons."),
     "inputs": ["ep", "adjusted"],
     "trained": ("data", "refit with every update"),
     "changes": [("new", "2026-12-01", ALL, "First release."),
                 ("patch", "2026-12-04", ALL, "Teammates who share an initial and last name, like Quinnen and Quincy "
                  "Williams, get their own plays. They used to get none.")]},

    # ------------------------------------------------------------- playoffs
    {"id": "playoffs", "group": "post", "leagues": NFL, "name": "Playoff odds",
     "purpose": "Division, seed, and round-by-round odds from 10,000 simulated seasons.",
     "approach": ("Plays out the season with the game forecast, shifting each team's strength by its Kalman uncertainty "
                  "each run. NFL seeding and tiebreakers; injured starters come back on drawn dates."),
     "data": "The game forecast, standings, schedule, injury report.",
     "features": "Every remaining game's win probability at its site, records, quarterback return odds.",
     "perf": perf_none("Not backtested."),
     "eval": None,
     "limits": "Simplified tiebreakers: no common games or strength of victory.",
     "inputs": ["blend", "qb_return", "rest"],
     "trained": ("data", "recomputed with every update"),
     "changes": [NEW_NFL, ("minor", "2026-11-30", NFL, "Injured regular quarterbacks come back on dates drawn from the return curve."),
                 ("minor", "2026-12-07", NFL, "Teams with a locked seed are priced for resting starters in the last week.")]},

    {"id": "cfp", "group": "post", "leagues": CFB, "name": "CFP odds",
     "purpose": "Conference title, playoff, and round-by-round odds for FBS teams from 10,000 simulated seasons.",
     "approach": ("Plays out the season with the game forecast and Kalman-sized strength shifts, then title games, "
                  "the committee stand-in, and the 12-team bracket."),
     "data": "The game forecast, standings, schedule, and the bracket once it's announced.",
     "features": "Every remaining game's win probability, records, conference title game slots.",
     "perf": perf_none("Not backtested."),
     "eval": None,
     "limits": "Only as good as the committee stand-in on the bubble. FCS playoffs aren't simulated.",
     "inputs": ["blend", "cfp_selection"],
     "trained": ("data", "recomputed with every update"),
     "changes": [NEW_CFB, ("patch", "2026-12-08", CFB, "Conference title games are priced as regular-season games, "
                                                     "not bowls.")]},

    {"id": "cfp_selection", "group": "post", "leagues": CFB, "name": "Committee stand-in",
     "purpose": "Approximates how the selection committee ranks teams.",
     "approach": "Resume score = Power minus a fixed penalty per loss. The penalty is fit each day to the committee's latest top 25 (Spearman).",
     "data": "Power ratings, records, and the committee's latest ranking.",
     "features": "Power, losses.",
     "perf": perf_cfp_sel,
     "eval": None,
     "limits": "Can't see head-to-head, quality wins, or the eye test.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_CFB]},

    # ------------------------------------------------------------- prospects
    {"id": "draft", "group": "prospects", "leagues": CFB, "name": "Draft model",
     "purpose": "Each player's chance of being drafted next spring, and where: top 10, first round, top 100.",
     "approach": "Two stages of gradient boosting: the chance of being drafted, then the pick for drafted players.",
     "data": "College stats, play-by-play, and player bios since 2008; NFL drafts 2009–2026.",
     "features": ("Age, size, class, team and conference strength, per-game stats and shares of the team's production, "
                  "EPA by role, last season."),
     "perf": perf_draft,
     "eval": eval_draft,
     "limits": limits_draft,
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release.")]},

    {"id": "nfl_regular", "group": "prospects", "leagues": CFB, "name": "NFL regular model",
     "purpose": "Chance a player becomes an NFL regular: a box-score line in 34+ games of the first four seasons.",
     "approach": "Ridge logistic regression for the chance, Poisson regression for expected NFL games.",
     "data": "College seasons since 2008 linked to NFL box scores by athlete id.",
     "features": "The draft model's college features, at a player's final college season.",
     "perf": perf_regular,
     "eval": eval_regular,
     "limits": limits_regular,
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release.")]},

    {"id": "comps", "group": "prospects", "leagues": CFB, "name": "Drafted comps",
     "purpose": "The three past drafted players at the same position most like each prospect.",
     "approach": "Nearest neighbors on standardized final-season features, within the position group.",
     "data": "Every drafted player's final college season since 2008.",
     "features": "Height, weight, age, class, team strength, conference, shares of team production, best EPA impact.",
     "perf": perf_none("Not evaluated."),
     "eval": None,
     "limits": "Raw similarity: every feature counts the same.",
     "trained": ("run", "prospects", "retrained monthly"),
     "changes": [("new", "2026-11-27", CFB, "First release.")]},

    # ------------------------------------------------------------- style
    {"id": "proe", "group": "style", "leagues": ALL, "name": "Expected pass rate",
     "purpose": "The chance of a pass on each neutral-situation play, so pass rate over expected can be measured.",
     "approach": "Logistic regression, fit separately for each season.",
     "data": "Play-by-play since 2008: downs 1 to 3, score within 10, first three quarters.",
     "features": "Down, distance, field position, time left in the half, score margin, two-minute warning.",
     "perf": perf_none("Not evaluated: fit and used within the same season, to describe tendencies."),
     "eval": None,
     "limits": "No personnel, formation, or weather.",
     "trained": ("data", "refit with every update"),
     "changes": [NEW_NFL, NEW_CFB]},

    {"id": "style", "group": "style", "leagues": ALL, "name": "Team style",
     "purpose": "Describes how a team plays, separate from how good it is.",
     "approach": ("Tendencies shrunk by play count and compared within each season, varimax factor analysis into three "
                  "dimensions per side, k-means into five archetypes. Names written by hand."),
     "data": "Play-by-play, team-seasons since 2009.",
     "features": style_feats,
     "perf": perf_none("Descriptive, not predictive: no out-of-sample test, and not an input to the game models."),
     "eval": None,
     "limits": "Dimension and archetype names are readings of statistical factors, not facts.",
     "inputs": ["proe"],
     "trained": ("run", "style", "refit at the monthly retrain"),
     "changes": [NEW_NFL, NEW_CFB]},

    # ------------------------------------------------------------- betting lines
    {"id": "edge", "group": "market", "leagues": ALL, "name": "Edge model",
     "purpose": ("How much of the gap between our forecast and the betting line shows up in results. The simulated "
                 "bets use it to decide which picks count as bets."),
     "approach": edge_approach,
     "data": edge_data,
     "features": "Our predicted margin minus the closing spread, and our predicted total minus the betting total.",
     "perf": perf_edge,
     "eval": eval_edge,
     "limits": limits_edge,
     "inputs": ["blend", "total"],
     "trained": ("run", "edge", "refit by hand after a backtest"),
     "changes": [("new", "2026-12-07", ALL, "First release."),
                 ("patch", "2026-12-08", ALL, "The season-by-season replay takes its cap from earlier seasons too, "
                  "like b and sd.")]},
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
    """The card and every model it's built on, through its inputs' inputs."""
    seen, todo = [], [card_id]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.append(i)
            todo += next((x.get("inputs", []) for x in CARDS if x["id"] == i), [])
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
        trained = k["trained"]
        if trained[0] == "run":
            tr = {"label": "Last trained", "date": c.run(trained[1]), "cadence": trained[2]}
        else:
            tr = {"label": "Last refit" if "refit" in trained[1] else "Last run", "date": c.updated(), "cadence": trained[1]}
        card = {"id": k["id"], "group": by(lg, GROUPS[k["group"]]), "name": _val(k["name"], c),
                "version": h[-1]["v"], "released": h[-1]["date"],
                "purpose": _val(k["purpose"], c), "approach": _val(k["approach"], c), "data": _val(k["data"], c),
                "features": _val(k["features"], c), "perf": _val(k["perf"], c), "eval": ev,
                "limits": _val(k["limits"], c), "trained": tr, "changelog": list(reversed(h))}
        if ev and ev.get("run"):  # results older than the model, or than anything it's built on
            newer = [(hist[i][-1]["date"], i == k["id"], i) for i in upstream(k["id"])
                     if i in hist and hist[i][-1]["date"] > ev["run"]]
            if newer:
                d, _, i = max(newer)  # the newest change; on a tie, the model's own
                card["stale"] = {"name": None if i == k["id"] else name_of(i, lg, c), "v": hist[i][-1]["v"], "date": d}
        out.append(card)
    return {"league": lg, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "versioning": VERSIONING, "testing": TESTING, "groups": list(dict.fromkeys(x["group"] for x in out)),
            "models": out}


def write_all(root: Path = ROOT):
    """docs/<league>/data/models.json for every league with published data."""
    for lg in LEAGUES:
        d = root / "docs" / lg / "data"
        if d.is_dir():
            (d / "models.json").write_text(json.dumps(build(lg, root), ensure_ascii=False, separators=(",", ":")))
