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

## Weather and quarterbacks before kickoff

Past games used the weather that happened, in the totals model everywhere and in the college linear model's two
weather inputs. A forecast made before kickoff only had a weather forecast. They now use what the weather service
forecast the day before: the newest GFS MOS run at least 24 hours before kickoff, for the same airport station, from
the Mesonet's archive (`weather.build_mos`, back to 2008). That covers 3,550 NFL games and 25,949 college games. The
rest, where the station has no archived forecast, use halfway between the venue's normals and the record. The site
still shows the recorded weather for a finished game.

Here's what the hindsight was worth, in the season-ahead backtest. NFL totals RMSE goes from 13.57 to 13.59, against
13.65 with only the normals, so a day-ahead forecast keeps most of what the weather adds. College totals go from 16.80
to 16.82. The college linear model goes from 0.4956 to 0.4959, against 0.4965 without its weather inputs. The college
totals edge slope falls from 0.15 to 0.12, and its replay bets from 53.5 percent to 51.8, under break-even. In the
NFL, a sure chance of rain is worth 4.6 fewer points (it was 3.6 for rain that fell), and 10 mph of wind 4.0 (4.8).

Each stored forecast now also keeps the weather inputs it was priced with.

The backtest knows each game's actual starting quarterback (the one who took the first dropback). Live forecasts use
the projected starter. Closing lines know the starter too, so the comparison with the line is fair, but the backtest
is a little better than a forecast made days ahead. Most of the gap is timing: starters are usually settled by
Friday's injury report, and the forecast already splits a Questionable starter's game between both quarterbacks. To
close the rest, the live workflow now refreshes about an hour before each kickoff whose stored forecast is older than
85 minutes before kickoff (`live.pregame_due`), after NFL inactives come out. The stored forecasts record the
projected starters, so the guesses can be graded once there's a season of them.

The full backtests were rerun with every fix. The blend against games with a closing line: NFL 0.6224 (unchanged),
college 0.4909 to 0.4921. Elo: 0.6345 to 0.6343 and 0.5254 to 0.5259. The college spread edge slope fell from 0.15 to
0.12.

## Small, left alone

Four leaks are real but too small to matter. The expected points model is fit on every season, test seasons
included, and EPA feeds the ratings and in-game win probability. Quarterback EPA is measured against the whole
season's league average, not the average so far. A passer counts as a quarterback (not a trick-play passer) by career
dropbacks, future ones included. A game with no roster value takes its season's average, future weeks included.
(All four were checked again in `research/model_audit.md`. The quarterback one is fixed, and the others don't matter.)

Nothing else turned up. The adjusted ratings, Elo, and Kalman use only games from earlier weeks. Last season's final
ratings are shifted a season forward. Recruiting classes are signed before the season they count in. The locked-seed
flag uses only earlier weeks. The blend weight and σ for each season come from earlier seasons. In-game win
probability is trained on season-ahead pregame forecasts. The prospect models are forward-chained by draft, with
ESPN's board as a benchmark only.
