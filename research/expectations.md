# Coaches who beat expectations

Written 2026-12-07. Mike Vrabel's teams are 11-8 when they're 6 or more points underdogs (2018 to week 13 of 2026).
A typical team in that spot wins about 23 percent of the time, so 11-8 looks like a skill. The theory is that some
coaches, teams, or quarterbacks keep beating expectations, overall or in one situation like being a big underdog. If
that's true, their past results against expectations should predict their next ones. The code is in
`research/expectations/evaluate.py`, and the numbers are in `artifacts/nfl/expectations.json`.

An expectation here is one of two things. The first is the closing spread, for every NFL game from 1999 to 2025
(about 7,300 games). The second is the hike2vec forecast from the season-ahead backtest, 2012 to 2025 (3,800 games).
A residual is a team's final margin minus what was expected. Coaches, quarterbacks, and closing spreads come from
nflverse's game table (`research/expectations/games.csv.gz`).

## How rare is Vrabel's record

Through 2025, Vrabel's teams won 9 of 17 games as 6+ point underdogs, where the line expected about 4. That's third
best of the 86 coaches with at least 15 such games. John Fox and Andy Reid are first and second.

Then a simulation. Every big-underdog game since 1999 is replayed 2,000 times with each team's chance set by the
line alone, so no coach has any skill. In 74 percent of those replays, at least one of the 86 coaches beats
expectations by as much as Vrabel did. So a record like his is about what chance produces somewhere in the league.

## Is there any lasting skill

The spread of coaches' average residuals has two parts: real differences and luck. Luck's share can be worked out
from the number of games, and the rest is the real part. A second check splits each coach's games into even and odd
seasons and asks whether the two halves agree.

| Who, against the line | Real spread (points) | Even vs odd seasons |
|---|---|---|
| Coach, all games | 0.95 | +0.10 (-0.07 to +0.26) |
| Coach, as a 6+ point underdog | 0 | +0.10 (-0.12 to +0.30) |
| Team, all games | 0.76 | +0.35 (-0.04 to +0.65) |
| Quarterback, as a 6+ point underdog | 0 | +0.09 (-0.06 to +0.23) |

The ranges are 95 percent intervals. As big underdogs, there's no measurable difference between coaches at all.
Across all games there might be about a point, which is small next to the 13-point spread of a typical game's
residual. Against the hike2vec forecast instead of the line, the big-underdog numbers are also zero, and the
even-odd agreement for coaches is slightly negative.

## Does it predict the next game

Before each game, every coach, team, and quarterback gets the average of their earlier residuals, overall and in the
same line situation (big underdog, underdog, favorite, big favorite). The average is shrunk toward zero by adding k
games of zero, with k from 25 to 400. How much each average counts is fitted on earlier seasons only, then used on the
next season. That's the same rule the site follows.

Against the line, 2005 to 2025 (5,698 games), the coach's overall history was the best of the bunch. It cut squared
error by about 0.4 out of 174, and the interval crosses zero at every k. It picked the side that beat the spread
50.8 percent of the time. The big-underdog version did nothing, and on the 6+ point games themselves it was
slightly worse than ignoring it.

Against the hike2vec forecast, 2015 to 2025 (3,028 games), nothing helped. Added to the forecast, the coach inputs
raised log loss from 0.6223 to about 0.624, and that's outside chance: they made the win probabilities worse.
Coach history built from the line's misses did the same, by a smaller amount that's within chance.

## Other situations

The line size is one way to split games. `research/expectations/angles.py` runs the same forward test on 21
situations: the four line sizes, home, away, road favorite, home underdog, division games, off a bye, a short week, a
rest edge of 3 or more days, primetime, after a loss, after a 14+ point loss, after a 14+ point win, after failing to
cover, after covering by 10+, week 13 or later, playoffs, and cold outdoor games (35 F or less). Each one gets a
coach, team, and quarterback version. Each is scored three ways: against the closing spread, against the hike2vec
forecast, and against the closing total (over/under). That's 189 tests, in `research/expectations/angles.csv`.

The question for each is whether the in-situation average adds anything to the overall one, on games in that
situation. With 189 tests, chance alone should produce about 5 that look like they help and 5 that look like they
hurt. There were 3 that helped and 16 that hurt.

None of the 3 holds up. Coaches as road favorites helped against the forecast but not against the line. Quarterbacks'
home and away splits helped the over/under by 0.2 out of 177 in squared error. Splitting by situation mostly adds
noise, which is why it hurts more often than it helps.

## What ships

Nothing. Records like Vrabel's are what 86 coaches and a few thousand games produce by luck. None of these inputs
made the forecasts better on seasons they hadn't seen.
