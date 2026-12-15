# Totals against the market

The Bills beat the Packers 40 to 37 on December 13, 2026. Our total was 44.9. DraftKings opened at 49.5, closed at
51.5 with the over at -114, and nothing in the news moved it. This note asks whether that miss was a pattern.

## Where the opening totals come from

ESPN's core odds endpoint lists every book for a game. In 2014 to 2016 it has a separate "Opening" entry, and from
2023 each book carries its own open and close. Other seasons have no opener. `lines.build_totals` keeps the median
across books in `history/nfl/totals.parquet`: 1,769 games through week 14 of 2026. The feed has no bet or money
percentages.

## What the model knows that the market doesn't

Against the closing total, our total adds almost nothing. The slope of the final minus the close on our total minus
the close was 0.07 (standard error 0.10). A slope of 0 means the line already knows everything we do. Against the
opener the slope was 0.31 (standard error 0.10), and the line moves about a quarter of the way toward our number by
kickoff.

Line moves carry real information. Each point a total moves shows up as about 0.9 to 1.0 points in the final,
measured from the open. Measured from the close, a move predicts nothing more. Our picks against a move of a point
or more won 49.9 percent of 758 games, and picks with the move won 50.1 percent. So the model has no special blind
spot on moves. It's close to a coin flip against the close everywhere.

The cold penalty isn't the cause. In 67 open-air games forecast at 30 degrees or colder, our total sat 1.7 points
above the close, and the games finished 2.5 points below it.

## Why 44.9

Rebuilding the inputs reproduces the stored 44.9. Against an average 2026 game (45.7), this season's ratings added
nothing: the Bills' defense rated 4.4 points a game better than average, which canceled both offenses. EPA took off
0.6, the cold 2.0, and light wind and no rain added 1.6. The totals model had no quarterback input, so Josh Allen and
Jordan Love counted as two average starters.

## Inputs tested

Each version below was refit season by season, 2012 to 2026, on 4,036 games. RMSE is the typical miss on the final
total, in points.

| Version | RMSE, all games | RMSE, games with a line | Slope vs close | Slope vs open |
| --- | --- | --- | --- | --- |
| Model before this change | 13.60 | 13.29 | 0.09 | 0.32 |
| Plus both starting quarterbacks | 13.51 | 13.21 | 0.12 | 0.42 |
| Plus pace (plays per game, pass rate) | 13.58 | 13.30 | 0.07 | 0.32 |
| Offense and defense as separate inputs | 13.62 | 13.28 | 0.10 | 0.34 |
| All of these, plus raw game points and league scoring to date | 13.53 | 13.19 | 0.14 | 0.44 |
| Closing total | | 12.98 | | |

The quarterbacks went in. The rest moved the miss by 0.02 points or less on their own and stayed out. With the
quarterbacks, the backtest's miss is 13.49 points, and this game's total would have been 47.4.

## The market-aware total

`edge.market_total` starts from the current total line and moves b of the way toward ours, with b from the edge
layer (0.07 now). Graded season-ahead on the 1,562 backtest games with an open and a close, its typical miss is 12.90
points. The close alone is 12.90, the open 13.00, and our total 13.13. For this game it reads 51.2.

It doesn't add the line move, since the current line already holds it. `export.py` puts it on every game with a total
line and stores it with each pre-kickoff forecast, so the over/under record can be graded on it instead of on our raw
total.
