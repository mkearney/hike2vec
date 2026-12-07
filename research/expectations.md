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

## What ships

Nothing. Records like Vrabel's are what 86 coaches and a few thousand games produce by luck, and none of these
inputs made the forecasts better on seasons they hadn't seen.
