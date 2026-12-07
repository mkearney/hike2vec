# Model architecture and preprocessing

Written 2026-12-07. The question was whether a different model structure, a better way to combine the models, or
cleaner data prep would beat the current game models. Most tests here use only the stored season-ahead predictions
(`artifacts/<league>/backtest.pkl`), because this check ran without the raw play-by-play. The code is in
`research/architecture/`.

## Where things stand

The blend is the linear model plus a small neural network, with the network's share picked each season on earlier
seasons. In the NFL that share has been zero every season since 2014, so the NFL forecast is the linear model. In
college it's 0 to 20 percent. The two models' predicted margins correlate at 0.965 in the NFL and 0.98 in college.

The win probability step is in good shape. Regressing the final margin on the blend's predicted margin gives a slope
of 1.00 in both leagues, so the margins are neither too bold nor too timid. That holds week by week too (0.95 to
1.09 in the NFL).

## Combining and calibrating

Each of these was fit season-ahead, so a season's settings come only from earlier seasons. Changes are in log loss
against the stored blend; negative is better.

| Change | NFL | College |
|---|---|---|
| Fit sigma on the blend instead of the linear model | −0.0001 | 0.0000 |
| Logistic stack of all five models | +0.0002 | +0.0005 |
| Logistic stack of linear and Kalman | +0.0003 | +0.0004 |
| Ridge stack of all five on margin | +0.0005 | +0.0002 |
| Wider sigma in weeks 1 to 4 | +0.0001 | +0.0001 |
| Logistic link instead of the normal curve | −0.0001 | +0.0003 |

None of the intervals excludes zero except a few college stacks, which are worse. Combining the existing predictions
differently won't move anything.

## Shrinking toward last season

The adjusted ratings start each season at zero and get last season's rating as a separate input, with a weight that
grows with games played. A common alternative shrinks each week's ratings toward last season's instead. That gives
the opponent adjustment a head start, which could matter in college, where most of the first month is
non-conference games between teams that don't share opponents.

The test used final scores only. In college the prior-shrunk version beat a scores-only copy of today's structure by
0.004 in log loss, better in every part of the season. Added to the real linear model, it changed nothing (0.0000).
In the NFL it made things 0.0006 worse. The linear model already gets that information from Elo and the Kalman
rating, which both carry ratings over from last season.

## Where the gap to the line is

On games with a closing line, the NFL blend trails the line by 0.0019 and college by 0.0064. In the NFL, weeks 3 and
4 account for more than all of it: the blend is 0.020 worse there (342 games) and 0.018 better than the line in
weeks 1 and 2. That's when the first games of the season start to count, and when injuries and depth chart news the
model doesn't see pile up. In college the blend is 0.014 worse in weeks 1 and 2 (1,623 games) and 0.011 worse in
weeks 5 to 8 (2,604 games). From week 14 on it beats the line.

## Closing line coverage

The benchmark had big holes. `lines.apply_close` swapped in the sportsbook close only for games that already had a
pickcenter line, so games without one never got it. Most of 2023 had none: the backtest scored 16 NFL games and 52
college games that season, out of 285 and 1,544. With the fix, 269 more NFL games and 2,528 more college games get a
line. Rescoring the stored predictions on the fuller set puts the NFL gap at 0.0024 (3,361 games) and college at
0.0070 (12,287 games). The model trails the line by more in 2023 than on average: 0.0079 in the NFL and 0.0108 in
college.

2024 has no lines at all, and 2025 has about 105 NFL and 109 college games. Filling those needs the sportsbook odds
lists for those seasons (`research/fetch_odds.py`), which this check couldn't reach.

## What's left to try

These need the full pipeline, since they change the inputs.

The first is tuning college's recency settings. The NFL weights games so their influence halves every 4 weeks and
counts older training seasons less. College uses equal weights for both, and neither has been tuned. It's two
numbers and a grid.

The second is better preseason information for college, where weeks 1 and 2 still cost 0.014 against the line.
Recruiting talent closed part of that gap. Returning production is the usual next input: the share of last
season's passing, rushing, receiving, and tackles by players still on the roster. The play-by-play has player ids,
so it can be built from data already on hand. Coaching changes and transfers are the other usual candidates.

The third is the NFL's weeks 3 and 4. The weight on this season's ratings rises in a straight line with games
played. Letting the first two or three games have their own weights is cheap to test. If that doesn't help, the gap
is probably injury news.

The neural network could go from the NFL blend with no loss, or get the same inputs the linear model has (roster
value, seed locks, talent, weather) so it has a fair chance. The network has found none of the interactions it was
built for, here or in the weather tests, so the second option probably won't help either.
