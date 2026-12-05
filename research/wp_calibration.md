# Is the NFL win probability too sure of itself?

Written 2026-12-05. The code is `research/wp_calibration.py`. It rebuilds the season-ahead backtest of
`hike2vec/winprob.py` and keeps every play's prediction: 405,155 plays in 2,751 games, 2016 to 2025. Each season is
predicted by trees trained only on earlier seasons. The rebuild matches the published backtest exactly (0.4548 log
loss).

Every interval below is a 95 percent bootstrap over games, not plays. Plays in one game move together, so treating
them as independent would make every interval far too narrow. The same study of the NBA model found it too extreme
in every phase, and flattening it helped (hoop2vec, `research/wp_calibration.md`). The NFL model is a different case.

## Calibration is close, except in the last minute

Grouped by predicted chance in tenths, every bin's win rate lands within its interval. The largest gaps are about 1.3
percentage points: plays given 10 to 20 percent averaged 15.0 percent and were won 16.3 percent of the time.

A calibration slope puts one number on the spread. You regress the result on the forecast's log-odds (the forecast on
the scale the trees add up on). A slope of 1 means the forecasts are as spread out as they should be; below 1, too
extreme; above 1, too timid. The NFL model's slope is 0.96 (0.91 to 1.02).

| Phase | Slope | 95% interval |
|---|---|---|
| First quarter | 0.93 | 0.84 to 1.02 |
| Second quarter | 0.96 | 0.88 to 1.04 |
| Third quarter | 0.98 | 0.90 to 1.04 |
| Fourth, over 5 minutes left | 0.95 | 0.89 to 1.00 |
| Last 5 minutes | 0.98 | 0.93 to 1.07 |
| Last minute | 1.34 | 1.24 to 1.52 |
| Overtime | 0.68 | 0.35 to 1.08 |

The last minute is the one clear miss, and it runs the other way: the model is too timid. Plays it gave 80 to 100
percent in the last minute averaged 95.7 percent and were won 98.8 percent of the time. These are mostly a team with
the lead and the ball, about to run out the clock.

The slope also swings from season to season, from 0.76 in 2022 to 1.26 in 2017. That swing is bigger than the
average's distance from 1.

## The moves are a little jumpy

A calibrated win probability can't predict its own next move. If it could, you'd fold that into the forecast. So
one test is to sample every game once a minute and regress each minute's move on the one before. A negative slope
means it overreacts and gives some back.

The NFL model gives back 9 percent of each minute's move in the first half, and 7 percent after that. Over 5- and
12-minute blocks, the squared move is 86 and 80 percent of the sum of the squared one-minute moves inside it. A
perfect martingale gives 100 percent.

Play by play, the pattern is sharper. When the last move came inside a drive, the next play gives back 18 percent of
it. That's 9 percent on first down, 32 percent on second, 31 percent on third, and 17 percent on fourth. Moves at
changes of possession hardly reverse. So the model overrates a good first- or second-down play and then takes part of
it back.

## Nothing fixes it by much

Each fix was fitted on earlier seasons only and graded on the next. Lower log loss is better.

| Fix | Change in log loss | 95% interval |
|---|---|---|
| Damp each play's move inside a drive, no temperature | -0.00006 | -0.00008 to -0.00003 |
| Games weighted equally | -0.00029 | -0.00070 to 0.00020 |
| Stiffer trees (6,000 plays per leaf) | +0.00018 | -0.00056 to 0.00079 |
| Recent seasons weighted more (half-life 3 seasons) | +0.00041 | -0.00078 to 0.00169 |
| One temperature with an intercept | +0.00064 | 0.00011 to 0.00112 |
| Damp each move toward a minute earlier, with a temperature | +0.00064 | 0.00014 to 0.00123 |
| A temperature for each phase | +0.00067 | 0.00011 to 0.00128 |
| Fewer rounds (100) | +0.00172 | 0.00031 to 0.00318 |

A temperature is one number that multiplies the log-odds; below 1 it pulls every forecast toward 50-50. Every version
of it made the forecasts worse. The best number for one season is a poor guess for the next, because the slope swings
so much from season to season.

The phase temperatures hurt in every phase but one. Applied to the last minute only, a temperature lowers log loss by
0.0053 inside the last minute (-0.0108 to 0.0003), and by 0.00012 overall (-0.00023 to -0.000002).

Damping each play's move inside a drive is the only fix that clearly helps. The damping fitted on earlier seasons
takes back 11 to 21 percent of each move, and it's steady from season to season. But it gains 0.00006, less than a
tenth of what flattening gains for the NBA. It would make the chart a little smoother.

## What to do

Leave the NFL model as it is. Flattening hurts it. The two real misses are the last minute and the reversals on second
and third down. Both look like gaps in what the model sees more than problems with its spread. Whether the leader can
kneel out the clock depends on the clock, the down, and the other team's timeouts together, and 2,000 plays per leaf
leave few leaves for the last minute. A model that can spend more of its splits there, or a feature for kneel-down
situations, is the place to start.
