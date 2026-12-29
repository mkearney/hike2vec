# NFL roster value and final-week rest

Written 2026-12-07. Two inputs came out of a survey of other public NFL models and open data. The first is what a
team pays the non-quarterbacks who can play this week. The second flags teams in the last regular-season week whose
playoff seed can't change. Both went into the NFL linear game model. The code is in `hike2vec/roster.py` and
`hike2vec/playoffs.py` (`locked_seeds`, `final_week_locks`).

## Healthy roster value

A contract's average per year, as a share of the salary cap the year it was signed, is a team's own price on a
player. The contracts come from nflverse's copy of a contract history site's data. For every team and week, the
input sums the 30 largest shares among the non-quarterbacks on the 53-man roster, then subtracts the shares of
players listed Out or Doubtful on that week's injury report. Quarterbacks already have their own value. A typical
team comes to about 65 percent of the cap, and the spread between teams is about 14 points of cap.

Two details mattered more than the rest. The first is timing. The contracts carry the year signed but not the date.
Teams extend players who are playing well, often during the season, so an extension counted from the year it was
signed leaks results into the backtest. Extensions count from the next season. Free-agent and rookie contracts count
the year they're signed, since those come in the spring. The second is the roster itself. From 2019 on, nflverse's
weekly rosters split game-day actives from inactives, and inactives are named 90 minutes before kickoff, after a
forecast goes out. Counting only the game-day actives looked better in a first test (0.0027 log loss) than counting
the 53-man roster (0.0018), and most of that gap was the leak. The input uses the 53-man roster. Before 2016 the
files list only game-day actives, so the input starts in 2016 and earlier seasons get the league average.

Two fixes came on 2026-12-24 (`research/model_audit.md`). In the season an extension is signed, the contract before it
counts now. The file ends that contract a year early, so about 15 players a season had none and counted at the minimum
salary. And 2016's first two weekly files list everyone since the summer, up to 94 names a team. A team with more than 60
names gets no value that week.

## Final week: seeds that can't change

Before the last regular-season week, every win/loss combination of the final-week games is seeded with the site's own
tiebreakers (`playoffs.settled`; this first used 2,000 coin-flip runs, which found the same teams). A team is locked
when it gets the same seed every time. From 2012 to 2025 that happened 27 times, one to four teams a season. (The full
tiebreakers, added 2026-12-29, find 32: see `research/rest.md`.) Against the season-ahead forecast, locked teams did
about 7.5 points worse (standard error 2.5). Teams already eliminated did no worse than forecast. The roster value
catches some of this when a team lists its resting starters as Out, but the lock still adds about as much on top of it
as it does alone.

## Backtest

Season-ahead backtest, 2012 to 2025, 3,816 games, rerun through the full pipeline. Log loss of the blend; negative
is better.

| Change | Log loss change | 95% interval (by season) | Seasons better |
|---|---|---|---|
| Roster value alone | −0.0010 | −0.0026 to +0.0006 | 6 of 14 |
| Final-week lock alone | −0.0010 | −0.0020 to 0.0000 | 12 of 14 |
| Both | −0.0019 | −0.0039 to 0.0000 | 11 of 14 |
| Both, 2016 to 2025 only (2,751 games) | −0.0028 | −0.0052 to −0.0002 | 8 of 10 |

With both, the blend goes from 0.6177 to 0.6158 on all games. On the 3,080 games with a closing line, it goes from
0.6194 to 0.6177, against 0.6158 for the line, so the gap to the line is about half what it was. The gain is
largest in weeks 1 and 2 (−0.0048) and from week 14 on (−0.0033).

## Tried and dropped

The same survey suggested more ideas, and none of these made forecasts better. The first was points per drive as a
sixth adjusted rating, in the ratings and the linear model: with roster value and the lock in, it scored 0.0002
worse. The second was contract value of depth-chart starters only, instead of the top 30 on the roster: 0.0011
against 0.0015 for the roster on the same seasons, and nflverse changed its depth chart format in 2025. A scratch
test against the stored backtest's misses found nothing in these either: preseason coaching changes, referee crews
(margins or totals), team-specific home field, Thursday games, division games, rematches, a team's last three
misses, night games across time zones, 1 p.m. Eastern kickoffs for West Coast teams, fumble recoveries, and
interceptions compared with pass breakups. Preseason win totals did help early in the season, but they're a betting
market, so they can't be an input.
