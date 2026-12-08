# Our quarterback EPA next to a public table

Written 2026-12-08. Kevin Cole's Unexpected Points posted a table of quarterback EPA for weeks 1 to 13 of 2026, built
from nflverse. Brock Purdy led at 0.35 EPA per play, and Daniel Jones was last at -0.14. Our numbers ranked the same
quarterbacks in a similar order (rank correlation 0.95), but some passers were far apart. This note explains the gaps,
asks which version forecasts better, and fixes the bug the comparison turned up. The code is in `research/qb_epa/`.

## Their table, rebuilt

The table comes straight out of nflverse. Its "plays" are every snap where the quarterback is the listed passer or
runner: dropbacks (passes, sacks, and scrambles), designed runs, and snaps wiped out by a penalty. EPA is nflverse's
`qb_epa`, which credits the passer with a completion even when the receiver fumbles afterward. Grouped that way, the
play counts match the table exactly (Purdy 400, Dak Prescott 575), and total EPA lands within a few points.

## Why ours differed

There were four reasons. The first was a bug. In 10 of the 192 games this season, a timeout or two-minute-warning row
late in the game showed the score as 0-0. The score cleanup in `epa.prepare` takes each side's lowest score from that
row on, so that one row erased every point before it. Touchdowns in those games scored zero, and the play that scored
was graded like a turnover, about -6 EPA instead of about +2. That hit 45 touchdowns. Bryce Young lost five, Josh
Allen and Caleb Williams four each.

The second is the expected-points model. Ours is steeper. On 1st-and-10 at the opponent's 10, ours says 4.6 points
and nflverse's says 3.8. On the 13,915 dropbacks matched between the two sources, our EPA is 19 percent more spread
out (correlation 0.98 after the fix). The real scoring this season sides with ours. From inside the opponent's 20,
drives went on to score 4.68 points on average. Ours predicted 4.44 and nflverse 3.60. Ours is fit on every season
through this one, so this is a friendly test, but the gap is large.

The third is which plays count. Designed runs and penalty snaps are about 9 percent of their plays. Penalty snaps add
a lot for a few passers: 23 EPA for Bo Nix, 20 for Prescott, and 18 for Kirk Cousins. The site's dropback numbers
leave both out. The model counts designed runs, at their own league average.

The fourth is scale. The site's player Value is EPA per dropback minus the league average, pulled toward a typical
backup with 250 plays of weight. Purdy's raw 0.33 shows as 0.14. The game model's quarterback value also counts last
season at 60 percent and takes half its weight from Total QBR.

## Which forecasts better

`predict.py` uses nflverse 2019 to 2026. Each quarterback's first half of the season predicts the team's EPA per play
and points per drive over the second half, in that quarterback's starts. With 168 quarterback-seasons of 150 or more
dropbacks in each half, the definitions barely differ:

| Definition | Split-half r | r with team EPA/play | r with points per drive |
|---|---|---|---|
| Theirs: dropbacks, runs, penalty snaps (`qb_epa`) | 0.502 | 0.531 | 0.509 |
| Dropbacks only | 0.479 | 0.540 | 0.510 |
| Dropbacks and designed runs | 0.514 | 0.551 | 0.522 |
| Dropbacks only, win probability 10 to 90 percent | 0.451 | 0.503 | 0.475 |

Penalty snaps don't help, and neither does dropping garbage time. Designed runs help a little (+0.011, 95 percent
interval -0.004 to 0.027).

Shrinkage and last season matter more, and only where samples are small. Counting every quarterback who played in the
first half (192), the raw rate correlates 0.44 with the second half. Shrunk toward a backup, it's 0.55. Adding last
season brings it to 0.57. For the 36 quarterbacks with fewer than 150 first-half plays, it goes from 0.19 to 0.39.
That's the job the game model's quarterback value does, and the repo's backtests already chose it.

So their table is a fair description of a season, and ours is built to forecast. Before the fix, theirs was also the
more accurate description of 2026.

## The fix

`epa.prepare` now does two things before it takes points from the running score. A 0-0 score on a row that isn't a
play, between two real scores, counts as missing. Then points that land on a row the feed doesn't mark as a scoring
play move to one that is, up to two rows away in the same half. Older feeds often change the score a row early, on
the play before the touchdown, or a row late, on the try.

Scrimmage plays marked as scoring that got no points, before and after:

| Seasons | NFL before | NFL after | College before | College after |
|---|---|---|---|---|
| 2008-2013 | 938 | 338 | 19,019 | 14,768 |
| 2014-2022 | 73 | 24 | 4,123 | 1,425 |
| 2023-2025 | 32 | 14 | 3,105 | 803 |
| 2026 | 47 | 0 | 579 | 91 |

Non-scoring plays that got points fell from 1,265 to 256 in the NFL. College still has misplaced scores in its oldest
seasons, where the running score is often off by more than two rows.

The expected-points models were refit on the fixed plays, and so were the in-game win probability models that use them.

Game forecasts, season-ahead backtest, before and after (log loss, lower is better):

| | Games | Before | After | Change (95% interval) |
|---|---|---|---|---|
| NFL linear, 2012-2025 | 3,829 | 0.6187 | 0.6186 | -0.0001 (-0.0005 to 0.0003) |
| NFL blend, 2012-2025 | 3,829 | 0.6193 | 0.6193 | 0.0000 (-0.0004 to 0.0003) |
| NFL linear, 2026 so far | 192 | 0.5963 | 0.5953 | -0.0010 (-0.0020 to -0.0001) |
| NFL blend, 2026 so far | 192 | 0.6049 | 0.6045 | -0.0004 (-0.0021 to 0.0013) |
| College blend, 2012-2025 | 20,425 | 0.4952 | 0.4952 | 0.0000 (-0.0003 to 0.0002) |
| College blend, 2026 so far | 1,569 | 0.5072 | 0.5077 | +0.0005 (-0.0002 to 0.0012) |

The backtest barely moves because the bad seasons were mostly 2008 to 2013, which only feed the first test years as
priors. This season is where it counted. League EPA per play in 2026 goes from 0.009 to 0.028. Quarterbacks with
lost touchdowns move the most: Caleb Williams +0.10 EPA per dropback, Bryce Young +0.09, Josh Allen and Purdy +0.08.
The in-game win probability models, refit on the new expected points, score the same either way: 0.4547 and 0.4548
log loss in the NFL, 0.3631 in college.

## Reproducing

1. `scripts/s3_data.sh pull nfl` (and `cfb`), then `python research/dvoa/build.py base.pkl` on the commit before the
   fix and after it, with the expected-points model refit after.
2. Download nflverse's `play_by_play_<year>.parquet` for 2019 to 2026 into one folder.
3. `compare.py` rebuilds their table next to the site's `players.json`. `predict.py` runs the forecasting test.
   `ep_match.py` matches the two sources' dropbacks. `scores.py` counts the misplaced scores.
4. `python research/dvoa/baseline.py base.pkl bt.pkl` gives each build's backtest.
