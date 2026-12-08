# Model review, December 2026

Every hike2vec model was checked for bugs and for information a forecast couldn't have had at kickoff. The NFL and
college tables were rebuilt from the stored raw data, and each suspect was measured with the season-ahead backtest of
the linear and totals models (2012 to 2025). The rebuild matches the published backtest: NFL linear RMSE 13.055 and
totals RMSE 13.569 in both.

## Fixed

Five things were wrong. The first is stored forecasts. A game that has kicked off but hasn't finished is still
"upcoming", so a run during it saved a new forecast over the pre-kickoff one. In 2026 that hit 22 of the NFL's 107
stored forecasts and 92 of college's 140, some made five hours after kickoff. The site never showed those as stored
forecasts (it checks the time), so those games fell back to the season-ahead forecast. Now only games that haven't
kicked off store a forecast. Git history still holds the pre-kickoff version for 11 NFL games and 13 college games;
the rest are gone.

The second is college level priors. Elo and the Kalman rating start each FCS team 25 points below an average FBS team.
The level came from each team's latest season, so the 18 teams that moved up since 2008, and Idaho, which moved
down, got their current level in every season. That's about 2,800 games where the ratings knew a team's future. With the
level of each season, log loss on those games goes from 0.4576 to 0.4585, and on all 20,425 games from 0.4953 to
0.4956 (interval −0.0005 to +0.0010). The cost is what the hindsight was worth.

The third is contract extensions in NFL roster value. An extension counts from the season after it's signed, but its
last year was dropped: a 2020 extension for 2 years covered only 2021. About 20 players a season, 10 to 17 of them
paid over 3 percent of the cap, counted at a minimum salary in that year. Fixing it moves the average team-week
value by 0.025 (the average is 0.66) and doesn't change the forecast (log loss 0.61784 before, 0.61791 after).
`history/nfl/roster_value.parquet` is rebuilt with the fix.

The fourth is the edge replay. It took b and sd from earlier seasons but the cap from all of them. With the cap from
earlier seasons too, NFL spread bets go from 182-192 to 182-188. College doesn't change.

The fifth is the CFP simulation, which priced conference title games as bowls (the playoff input on, and a bowl
week). They're priced as regular-season games now. College blends in the network at 20 percent, so this moved title
game margins a little.

## Judgment calls, not changed

Past games use the weather that happened, in the totals model everywhere and in the college linear model's two
weather inputs. A forecast made before kickoff only had a weather forecast. Replacing the test seasons' recorded
weather with each venue's normals (the worst case) gives these numbers. NFL totals RMSE goes from 13.57 to 13.65. College
totals go from 16.80 to 16.85. The college linear model goes from 0.4956 to 0.4962, against 0.4965 without the
weather inputs, so they still help, by about a third of what the backtest shows. The totals edge slope falls from 0.15
to 0.11 in college and from 0.09 to 0 in the NFL. Storing the forecast each game was priced with, from now on, would
let the backtest use it in a few seasons.

The backtest knows each game's actual starting quarterback (the one who took the first dropback). Live forecasts use
the projected starter. Closing lines know the starter too, so the comparison with the line is fair, but the backtest
is a little better than a forecast made days ahead. The stored forecasts record the projected starters, so this can be
graded once there's a season of them.

## Small, left alone

Four leaks are real but too small to matter. The expected points model is fit on every season, test seasons
included, and EPA feeds the ratings and in-game win probability. Quarterback EPA is measured against the whole
season's league average, not the average so far. A passer counts as a quarterback (not a trick-play passer) by career
dropbacks, future ones included. A game with no roster value takes its season's average, future weeks included.

Nothing else turned up. The adjusted ratings, Elo, and Kalman use only games from earlier weeks. Last season's final
ratings are shifted a season forward. Recruiting classes are signed before the season they count in. The locked-seed
flag uses only earlier weeks. The blend weight and σ for each season come from earlier seasons. In-game win
probability is trained on season-ahead pregame forecasts. The prospect models are forward-chained by draft, with
ESPN's board as a benchmark only.
