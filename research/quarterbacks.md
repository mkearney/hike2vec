# Quarterbacks: who plays, how good, and matchups

Written 2026-12-01. NFL first; college has its own section near the end.

The numbers come from a scratch rebuild of the NFL inputs from the ESPN cache, then the season-ahead backtest
(2012 to 2025, 3,829 games) run the way `model.backtest` runs it. The rebuild reproduces the published linear model
(0.6184 log loss), so every experiment starts from the same place as the live model. Most tests use the linear model
alone, since it is 90 percent of the blend. The final change was rerun through the full pipeline.

## How much is on the table

Before trying fixes, I measured what perfect knowledge would be worth, in log loss on the backtest.

| What the model knows | Log loss | vs now |
|---|---|---|
| Now: the actual starter, valued before the game | 0.6184 | |
| Only last week's starter (no idea who actually starts) | 0.6278 | +0.0095 |
| The actual starter's quality over the rest of the season (hindsight) | 0.6128 | −0.0055 |

Who starts matters most. Assuming last week's starter plays again costs 0.0095 overall and 0.037 in the 857 games
where a team changed quarterbacks. The backtest always uses the quarterback who actually started, so it measures
"how good" with "who" solved. The live site has to guess "who", and only the injury report helps it.

Hindsight on quality is worth 0.0055. That's a ceiling, and part of it is really the team's future form leaking in
through its quarterback's numbers. Where that gain sits says where to look:

| Less-known starter's track record (effective dropbacks) | Games | Gain per game | Share of total gain |
|---|---|---|---|
| Under 50 | 318 | −0.0102 | 15% |
| 50 to 300 | 997 | −0.0083 | 39% |
| 300 to 800 | 1,589 | −0.0045 | 34% |
| 800 or more | 925 | −0.0026 | 11% |

Rookies and backups are where the model is most wrong per game.

## How good: what was tried

Each row changes one thing in the quarterback value and reruns the backtest. Negative is better.

| Change | vs now | 95% CI | QB-change games |
|---|---|---|---|
| Count designed runs | −0.0003 | −0.0007 to 0.0001 | −0.0005 |
| Half Total QBR, half EPA | −0.0005 | −0.0013 to 0.0002 | −0.0023 |
| Total QBR alone | −0.0003 | −0.0017 to 0.0011 | −0.0030 |
| Baseline of 12 starts (decay 0.85) instead of 8 (0.8) | −0.0002 | −0.0005 to 0.0002 | −0.0005 |
| Garbage time at half weight | −0.0001 | −0.0004 to 0.0001 | −0.0007 |
| Sacks at half weight | −0.0001 | −0.0003 to 0.0001 | −0.0001 |
| Interceptions at half or quarter weight | 0.0000 | | |
| Fumbles lost at half weight | 0.0000 | | |
| EPA adjusted for the opponent's pass defense | +0.0001 | −0.0003 to 0.0004 | |
| More weight on recent games (half-life 16 or 32 games) | +0.0003 to +0.0008 | | |
| Season decay 0.5 or 0.7 instead of 0.6 | 0.0000 to +0.0002 | | |
| Prior weight 150 or 400 plays instead of 250 | +0.0001 to +0.0002 | | |
| Draft-slot prior spread 1.5 times wider | +0.0010 | 0.0001 to 0.0019 | |
| Rookie and second-year flags | +0.0001 | | |
| Preseason dropbacks, all season | 0.0000 to +0.0002 | | |
| Preseason dropbacks, through week 4 only | −0.0004 | −0.0009 to 0.0001 | |
| CPOE from nflverse (four settings) | +0.0007 to +0.0009 | | |
| EPA plus CPOE composite | −0.0001 | −0.0005 to 0.0003 | |

Total QBR is the one new signal that helps, and it's already in the ESPN box scores the site downloads. It covers
every NFL game since 2008. QBR and EPA agree at the season level (r = 0.87), but QBR charts drops, throwaways, and
pressure, so it separates a quarterback from the receivers a bit better. That shows up where it should: in games
where a team changed quarterbacks.

One caution. QBR adjusts for opponent strength, and ESPN may compute that adjustment with opponents' full seasons, so
older box scores could carry a little hindsight. Adjusting EPA for opponents with point-in-time ratings didn't help at
all (+0.0001), so the gain probably isn't coming from the opponent adjustment.

Preseason games (2013 on; ESPN has no passers in preseason play-by-play before that) help the first four weeks, about
0.001 there, then go stale. The shipped changes plus preseason scored −0.0009 against −0.0007 without it. That
wasn't worth a second set of games to fetch and parse.

## How good: what shipped

Designed runs, half QBR, and the 12-start baseline. Through the full pipeline (new expected-points fit for both):

| | Before | After |
|---|---|---|
| Blend, all games (3,829) | 0.6190 | 0.6182 |
| Linear model | 0.6184 | 0.6177 |
| Blend, games with a closing line (3,095) | 0.6204 | 0.6197 |
| Closing line | 0.6173 | 0.6173 |
| Quarterback inputs' worth in the linear model | 0.0131 | 0.0138 |

The blend improves by 0.0007 (95% CI −0.0016 to 0.0002), in 12 of 14 seasons. On the held-out 2026 games (179 so
far) it scores 0.5949 against 0.5964 before and picks 73.0 percent against 70.8.

## Who plays: Questionable listings

The live model treated a Questionable starter as a sure starter and gave the job to the fill-in when the regular coming
back was Questionable. nflverse's injury reports (2016 to 2025), matched to ESPN's starts, say otherwise:

| Listed quarterback | Status | Cases | Started |
|---|---|---|---|
| Started the team's previous game | Questionable | 158 | 61% |
| Started the team's previous game | Doubtful | 24 | 0% |
| Regular who missed the latest game | Questionable | 69 | 41% |
| Regular who missed the latest game | Doubtful | 23 | 0% |

Practice participation matters a lot (in 2009 to 2025, Questionable starters who practiced fully started 86 percent of
the time, limited 57, did not practice 33), but ESPN's feed doesn't carry it in a structured way, so the model used
the overall rates until 2026-12-29. Now it reads nflverse's injury file, which lists each player's last practice before
the game. These are the counts from 2016 to December 2026, playoffs included:

| Practice | Starters started | Odds used | Regulars coming back started | Odds used |
|---|---|---|---|---|
| Full | 32 of 35 | 86% | 11 of 15 | 62% |
| Limited | 70 of 129 | 55% | 15 of 51 | 31% |
| None | 10 of 21 | 51% | 0 of 3 | 30% |

The odds are pulled toward the overall rate (61 and 41 percent) with eight cases of weight, since some rows are small.
With odds fit only on earlier seasons, log loss on who started fell from 0.693 to 0.659 over 216 cases since 2018. The
gain is 0.034, with a standard error of 0.015. When the file has no row for a player that week, the overall rate is used.

The next game is now priced with both quarterbacks: the margin is the average of the two quarterbacks' margins,
weighted by those odds. Scored on those 227 games with the season-ahead model:

| Case | Games | All-or-nothing | Both quarterbacks | Difference |
|---|---|---|---|---|
| Starter listed Questionable | 159 | 0.6399 | 0.6287 | −0.0111 (−0.026 to 0.004) |
| Regular coming back, Questionable | 68 | 0.6904 | 0.6849 | −0.0056 (−0.037 to 0.023) |
| All | 227 | 0.6550 | 0.6455 | −0.0095 (−0.023 to 0.004) |

That's about two dozen games a season, so roughly 0.0008 spread over every game. Stored forecasts now carry the
projected starters and their odds (`history/nfl/forecasts.parquet`), so these calls can be graded on real games.

## Matchups

Two interaction terms, the quarterback's value times the opponent's pass defense and the quarterback change times the
team's passing offense, moved the backtest by 0.0001 and 0.0002. The README already lists pass/run splits as tried and
left out. The market looks mostly additive here too.

## College

The same three changes, tested the same way on the college backtest (20,425 games, linear model):

| Change | vs now | 95% CI | Seasons better |
|---|---|---|---|
| Count quarterback runs | −0.0016 | −0.0020 to −0.0012 | 14 of 14 |
| Half Total QBR | −0.0003 | −0.0006 to 0.0001 | 10 of 14 |
| Baseline of 12 starts | −0.0002 | −0.0004 to 0.0000 | 9 of 14 |
| All three (what shipped) | −0.0016 | −0.0022 to −0.0010 | 14 of 14 |

Through the full pipeline the college blend goes from 0.4986 to 0.4970 log loss, better in all 14 seasons, and the
gap to the closing line shrinks from 0.0096 to 0.0077.

Runs matter far more in college. College quarterbacks run more, and college play text doesn't flag scrambles, so the
old value left out every scramble as well as every designed run. ESPN has college QBR for FBS games only (55 percent of
passers with 10 or more attempts), so FCS quarterbacks are valued on EPA alone. College has no league-wide injury
report, so the Questionable odds don't apply there.

## What's next

1. Grade "who starts" from the stored forecasts once a few weeks of games have both a projection and a result.
2. Playoff odds for a starter listed Questionable. The next game's forecast prices both quarterbacks, but the season
   simulation still plays that game with the listed starter. Only the regular coming back gets drawn odds there.
3. Rookies and backups. They carry about half of the remaining hindsight gain. College production for drafted
   rookies (the prospects pipeline already has it) is the obvious next prior to try.

## Reproducing

The scripts are in `research/qb/`. They read scratch inputs from `$WORK` (default `work/`, not committed) and the
local data cache under `data/nfl/`.

1. `python -m hike2vec daily` once, to fill the ESPN cache.
2. `python research/qb/build.py $WORK/base.pkl` rebuilds the inputs (on the commit before these changes, daf1915,
   for the old baseline).
3. Download nflverse's `games.csv` (nfldata), `players.parquet`, and `injuries_<year>.parquet` into `$WORK/nflverse/`.
4. `python research/qb/preseason.py $WORK/pre` fetches and parses preseason games.
5. `python research/qb/qbx.py $WORK/base.pkl results.jsonl all ceiling qbr pre2 combo` runs the backtest
   experiments; `inj.py` and `inj_eval.py` give the Questionable numbers; `cfb_qb.py` runs the college check.
