# Do some quarterbacks rise in big games?

Written 2026-12-05. The code is `research/big_games.py`. This is the NFL half of a study whose main write-up is
hoop2vec's `research/big_games.md`, which tested the same idea on 1.8 million college and 458,000 NBA player-games.
There, no player's big-game bump repeated from one season to the next, and no version of it helped the forecasts.

Football has far fewer big games, so the question here is narrower. Do some quarterbacks play better in the playoffs,
in division games, or at night, and is it the same quarterbacks each time?

## How it was tested

A quarterback's value in a game is EPA per play above the league average for that season, over dropbacks and designed
runs. EPA is the change in expected points across a play. Each game is compared with the same quarterback's other
games that season, with controls for home and away, the opposing defense (EPA per play it allowed in its other
games), and time of season. There are 10,315 quarterback-games with at least 10 plays, from 2008 to 2026.

For the team side, the forecast is the closing line. If division underdogs or playoff underdogs beat the line, the
market misses something.

## Results

Quarterbacks are 0.054 EPA per play worse than their own level in the playoffs (standard error 0.021). That's about
2 points over a 35-play game. Division games cost 0.018 (0.008), and night games 0.011 (0.007).

Who does it doesn't repeat, as far as the data can tell:

| Bump in | Quarterback-seasons | Correlation with the next time | 95% interval |
|---|---|---|---|
| Playoffs, against the last 6 regular-season games | 203 | +0.05 | -0.12 to +0.22 |
| Division games | 664 | +0.05 | -0.05 to +0.13 |
| Night games | 569 | -0.09 | -0.17 to -0.00 |

A career split-half test agrees for the playoffs. Split each quarterback's playoff seasons into two random halves,
and the two halves' bumps don't move together.

Against the closing line, nothing stands out. From the flagged team's side, in points:

| Team | Games | Beat the line by | Standard error |
|---|---|---|---|
| Underdogs, all games | 3,204 | +0.16 | 0.23 |
| Underdogs, division games | 1,142 | +0.38 | 0.38 |
| Underdogs, playoffs | 137 | -0.01 | 1.03 |
| Underdogs, night games | 648 | -0.21 | 0.52 |
| Lost the last meeting | 583 | +0.17 | 0.53 |

The NFL sample is small, so it can't rule out a moderate quarterback effect in the playoffs. The interval reaches
+0.22. Nothing here points to one, and the larger college and NBA samples say the same thing more firmly. No change
to the models.

## Reproducing

Fill the ESPN cache once (`python -m hike2vec daily`), then run `python research/big_games.py`. It builds the
quarterback-game and game tables from the cache into `research/results/big_games/` (not committed) and prints
everything above.
