# College adjusted EPA: Bud Davis, garbage time, and FCS teams

Bud Davis's chart from 2026-12-07 (opponent-adjusted EPA per play, power-conference teams, College Football Data's numbers) doesn't have Notre Dame first on either side. Reading it roughly, Miami leads on offense (about +0.31), then Notre Dame (+0.27), Wake Forest, Georgia, and Utah (about +0.25 to +0.26). Tennessee leads on defense (about -0.06), then UCLA, and then Notre Dame, Georgia, and LSU nearly tied (about -0.04). Notre Dame is just ahead of Georgia on both sides, by about 0.01 to 0.02 on offense and close to zero on defense.

Our live site has Georgia 3rd and Notre Dame 5th on offense, and Notre Dame 6th and Georgia 8th on defense. That page was built this morning, before the expected points model was refit for the touchdown scoring fix. With the refit model, Georgia is 3rd and Notre Dame 4th on offense, and Notre Dame 3rd and Georgia 6th on defense. The rest of this note uses the refit numbers. So the two charts mostly agree: the same top five on offense, with Miami first. The real differences are Notre Dame vs Georgia on offense (a 0.03 gap in ours) and Texas, which is our top defense and only about 8th to 10th on his chart.

## His method

His published method is a post on the College Football Data blog ([Opponent Adjusted Stats Using Ridge Regression](https://blog.collegefootballdata.com/opponent-adjusted-stats-ridge-regression/)). It takes every play's EPA from College Football Data's own expected points model (they call it PPA). It fits one regression over plays: EPA depends on the offense, the defense, and home field. The fit is a ridge regression, which pulls every team toward average to keep small samples from running wild. He picks the strength of that pull by cross-validation, and it usually lands near 175 plays (about two and a half games). He drops every FBS vs FCS game. His charts credit College Football Data for the numbers. That source defines garbage time as a lead of more than 38 points in the second quarter, 28 in the third, or 22 in the fourth ([definitions](https://api.collegefootballdata.com/metrics-and-definitions)), and his recent charts most likely drop those plays. I couldn't confirm that, or anything about his 2026 setup, because his GitHub and X posts aren't reachable from here.

## How ours differs

There are four differences. The first is the expected points model. Ours is fit on every college play since 2008 and uses time left in the half. College Football Data's uses down, distance, and field position only. The second is FCS games. We keep them, and the ridge pulls FCS teams toward the FBS average like everyone else. The third is garbage time, which we keep. The fourth is the unit. We fit one row per team per game, weighted by plays. He fits one row per play. Both use about the same amount of shrinkage.

## Rebuilding his recipe on our data

I re-ran 2026 with each of his choices, alone and together (grid_2026.csv in research/college_epa/). The table shows the ranks among FBS teams.

| Version | ND off | UGA off | ND def | UGA def |
|---|---|---|---|---|
| Ours as published | 4 | 3 | 3 | 6 |
| One row per play, ridge 175 | 4 | 3 | 3 | 6 |
| Drop FCS games | 4 | 3 | 4 | 5 |
| Drop garbage time | 4 | 5 | 4 | 1 |
| Drop FCS and garbage time | 3 | 6 | 4 | 1 |
| Same, EP model without the clock | 3 | 6 | 4 | 1 |
| Ours with a last-season prior | 3 | 2 | 2 | 7 |

No version puts Notre Dame first on either side. Miami and Wake Forest lead every offensive version. Texas, Tennessee, or Georgia leads every defensive one. Per-play rows vs per-game rows makes no difference, and neither does dropping the clock from the EP model.

Garbage time is the one choice that moves Notre Dame vs Georgia. Georgia's offense averaged +0.47 EPA per play in garbage time and +0.30 otherwise. Notre Dame's went the other way: +0.24 in garbage time, +0.36 otherwise. Georgia's defense gave up +0.09 per play in garbage time and held teams to -0.21 otherwise. About a quarter of its defensive snaps came in garbage time (63-3, 63-0, 70-20, and 42-7 wins). Dropping those plays puts Notre Dame ahead on offense but makes Georgia the best defense in the country.

So his recipe on our numbers splits the two teams, one side each. Notre Dame ahead on both sides has to come from his EPA values themselves (College Football Data's expected points model, and which plays it counts) or from a setup I can't see, like a different cutoff date. The gaps are small. Notre Dame and Georgia are 0.03 EPA per play apart on offense and 0.02 on defense. That's about 2 points a game, small enough that a different expected points model could flip either one.

## Which predicts better

I tested each version the same way, 2015 to 2026. Before each week from week 3 on, I fit the ratings on games played so far. Then I predicted the margin of that week's FBS vs FBS games from the offense and defense ratings plus home field. There were 8,048 games. The numbers are the typical miss in points (root mean squared error), with the change in squared error vs ours and a 95 percent interval from resampling weeks.

| Version | Miss | Weeks 3-6 | Weeks 7+ | vs ours |
|---|---|---|---|---|
| Ours as published | 17.18 | 18.36 | 16.64 | 0 |
| Drop FCS games | 17.11 | 18.17 | 16.62 | -2.7 (-4.9 to -0.3) |
| Drop garbage time | 17.24 | 18.46 | 16.67 | +1.9 (0.0 to +3.7) |
| Drop FCS and garbage time | 17.17 | 18.27 | 16.66 | -0.6 (-3.4 to +2.1) |
| Same, EP model without the clock | 17.18 | 18.29 | 16.66 | -0.3 (-3.3 to +2.7) |
| Keep FCS, but FCS teams get their own average | 16.99 | 17.85 | 16.59 | -6.8 (-8.7 to -5.0) |
| Ours with half of last season as the prior | 16.63 | 17.12 | 16.41 | -18.8 (-22.5 to -14.8) |

Dropping garbage time makes the ratings slightly worse at predicting games. Big leads still say something about a team. Dropping FCS games helps a little, but only because our ridge pulls FCS teams toward the FBS average. Giving FCS teams their own average helps more and keeps the games. A last-season prior helps the most, mostly in the first half of the season. Our forecast already uses last season's ratings as their own inputs, so that gain wouldn't carry over to forecasts. It would make the EPA ratings on the team pages better early in the year.

Neither of his choices beats ours by much, and the full recipe is a wash. The one change worth trying in the real forecast is the FCS average.

## Down-weighting garbage time

Dropping garbage time throws those plays away. A softer option keeps them at partial weight. I tried weights of one half and one quarter for garbage-time plays, and a smooth version that fades plays out in the second half once a lead passes 17 points (half weight at 31). Same backtest, same 8,048 games (gweight.py).

| Garbage-time weight | Miss | vs full weight |
|---|---|---|
| Full (ours now) | 17.18 | 0 |
| Half | 17.18 | -0.3 (-1.1 to +0.6) |
| Quarter | 17.20 | +0.4 (-0.9 to +1.7) |
| Dropped | 17.24 | +1.9 (+0.1 to +3.7) |
| Smooth fade past 17 | 17.18 | -0.2 (-1.2 to +1.0) |

None of the partial weights beats keeping every play. Dropping the plays entirely is the only version that's clearly different, and it's worse. Garbage-time plays seem to carry about as much signal as other plays, so there's nothing to gain here.

## Garbage time in the NFL

The NFL test used the same setup with the site's NFL settings (a game's weight halves every four weeks): 4,247 games from 2009 to 2026, week 3 on (nfl_garbage.py). Without a full win probability model in the loop, I flagged garbage time with a rough one: the lead divided by 13.5 points times the square root of the share of the game left. That ignores who has the ball.

| Version | Plays affected | Miss | vs all plays |
|---|---|---|---|
| All plays (ours now) | 0 percent | 13.69 | 0 |
| Half weight when the leader's chance is over 95 percent | 24 percent | 13.71 | +0.4 (-0.3 to +1.1) |
| Drop plays over 97.5 percent | 20 percent | 13.79 | +2.7 (+1.2 to +4.2) |
| Drop plays over 95 percent | 24 percent | 13.81 | +3.2 (+1.4 to +4.8) |
| Drop plays over 90 percent | 31 percent | 13.86 | +4.6 (+2.7 to +6.3) |
| Drop leads over 28 (Q2), 24 (Q3), 16 (Q4) | 8 percent | 13.72 | +0.9 (0.0 to +1.7) |

Every version is the same or worse. The more plays a filter drops, the worse it gets.

## The FCS change in the full forecast

The FCS level term went into the real ratings code. Then I re-ran the full season-ahead backtest (2012 to 2025, 20,425 games), once with it and once without (build.py and compare.py). The table shows log loss, where lower is better.

| Model | Without | With | Change (95% CI) |
|---|---|---|---|
| Blend (the forecast) | 0.4952 | 0.4953 | +0.0002 (-0.0002 to +0.0005) |
| Linear | 0.4950 | 0.4952 | +0.0002 (-0.0001 to +0.0006) |
| Neural net | 0.5007 | 0.5002 | -0.0005 (-0.0014 to +0.0004) |
| Adjusted points alone | 0.5303 | 0.5168 | -0.0135 (-0.0159 to -0.0108) |

The forecast doesn't move. The blend was better in 6 of 14 seasons. Its inputs already include Elo and the Kalman rating, and both already start FCS teams about 25 points below an average FBS team. The adjusted ratings themselves get a lot better: the points rating's typical miss drops from 17.36 to 16.79 points. Those are the offense and defense numbers on the team pages, so the change is about getting those right.
