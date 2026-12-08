# The edge model: is there anything in our forecast the line doesn't know

Written 2026-12-07. Football here; `design/market.md` in the hoop2vec repository has basketball.

The game models never see a betting line. That stays true. This note tests a separate layer on top of them: take
the gap between our forecast and the line, and ask how much of it shows up in the result.

## The test

For every backtest game with a sportsbook line, compute two numbers. The gap is our forecast minus the line. The
residual is the result minus the line. Then fit one slope through the origin:

    residual = b * gap

If b were 1, our forecast would be right and the line would add nothing. If b were 0, the line would already hold
everything our forecast knows. A bet at −110 needs to win 52.4 percent of the time to break even. With the residual's
spread at 13 points, that takes b times the gap to reach about 0.8 points.

The forecasts come from the season-ahead backtest, so each season is predicted by models trained only on earlier
ones. Spreads use the median close of the sportsbooks for 2014 to 2023 and a single book's close in 2025. Totals
have no multi-book close. Before 2025 they use a stored consensus total, which is sometimes the opener, so the
totals results are softer.

The replay is the number to trust. It walks forward one season at a time, fits b on earlier seasons only, and counts
wins and losses. "Bets" are picks whose expected return at −110 is above zero. "Every pick" is our side of every
line.

## What it found

| | b | Games | Replay bets | Win rate | Return per bet | Every pick |
|---|---|---|---|---|---|---|
| NFL spread | 0.12 ± 0.11 | 2,827 | 182-188 | 49.2% | −6.1% | 48.2% |
| NFL total | 0.07 ± 0.10 | 1,738 | none | | | 48.5% |
| College spread | 0.15 ± 0.04 | 11,439 | 594-554 | 51.7% | −1.2% | 50.7% |
| College total | 0.16 ± 0.05 | 5,968 | 446-388 | 53.5% | +2.1% | 49.9% |

The NFL has nothing. The spread slope is one standard error from zero, and the replay loses at the same rate as a
coin flip paying −110. The totals slope is so small that no gap ever clears the break-even bar.

College spreads come closer. The slope is four standard errors from zero, so the forecast knows a little that
the line doesn't. It isn't enough: the replay's bets won 51.7 percent.

College totals are the one market above break-even, at 53.5 percent on 834 bets. Two things soften that. The
totals backtest uses the weather that happened, and the total line before 2025 is sometimes an opener. Our side of
every college total wins 49.9 percent.

The weather part can be measured. The December 2026 review reran the totals backtest with each venue's normal
weather for that date in place of what was recorded, keeping models trained on recorded weather. That's the worst
case, since a forecast a day out beats the normals. On a slightly wider set of games than the table's, the totals
slope fell from 0.15 to 0.11 in college and from 0.09 to 0 in the NFL. So part of the college totals edge is hindsight
the line never had.

The replay's cap (the gap past which a bigger gap stops counting) used to come from every season, including the
one being replayed. It now comes from earlier seasons only, like b and sd. That moved the NFL spread bets from
182-192 to 182-188 and left college unchanged.

Richer versions didn't help. A slope for each input, a ridge regression, and boosted trees only beat the single
slope through the quarterback term, and the next section explains that one.

## The quarterback leak this turned up

The first run looked better than that. The NFL slope was 0.28, and a version with a separate slope for each input
hit 55 percent against college spreads. The signal sat almost entirely in the quarterback term, which was
suspicious: the market knows who's starting.

The backtest picked each team's starter as the passer with the most dropbacks in the game. That's only known
afterward. When a starter got hurt in the first quarter, the backtest handed the model his backup before kickoff.
The two definitions disagree in 2.7 percent of NFL team-games, and those games carried most of the apparent edge.

`qb.starters()` now uses the quarterback who took the team's first dropback for the game's own inputs. The team's
history going into later games still uses whoever played the most. The published backtest moved with it:

| NFL, 3,829 games | Before | After |
|---|---|---|
| Blend log loss | 0.6162 | 0.6194 |
| Winner picked | 65.3% | 64.7% |
| Edge slope vs the spread | 0.28 | 0.12 |
| Replay bets | 375-356 (51.3%) | 182-192 (48.7%) |

College moved the same way, by less. Over 20,425 games the blend's log loss went from 0.4938 to 0.4952. The spread
slope fell from 0.19 to 0.15, and the replay's bets from 52.0 percent to 51.7.

A slope against the closing line turns out to be a sharp hindsight detector. Any input that knows something about
the game itself shows up as edge, because the line is the one benchmark that can't know it either.

## What ships

`hike2vec/edge.py` refits after every backtest and writes `artifacts/<league>/edge.json`: b, the residual's spread,
a cap on the gap at its 99th percentile, and the replay. The simulated-bet record in hoop2vec reads that file. It
logs one pick per game and market, flags the ones with positive expected return as bets, and grades them. With these
slopes the NFL will flag few bets: a spread needs a gap near 7 points at −110, and a total only qualifies at a
better price than that. A college bet needs a gap of about 6 points.

The backtest slope is a starting point. It grades forecasts against closing lines, and the live record bets hours
earlier against lines that are still moving. Once the market snapshots hold a few thousand graded games, b should be
refit on those.
