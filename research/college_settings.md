# College's settings

Written 2026-12-24.

People picked about 20 of the settings behind college's ratings by looking at the backtest. The model audit
(`research/model_audit.md`) found that a search could do a little better. It only tried random sets, though, so this is a
proper search. It cuts the log loss of college forecasts by 0.003. Fixing all the bad data in the audit gained 0.001.

## How the search works

It starts from the settings we had and tries every other value of every setting, 19 of them. It keeps the one change that
helps most and tries them all again. It stops when no change cuts the average squared miss by 0.1 (it's about 243).

A search that sees the whole backtest would flatter itself. So this one runs separately for every season from 2017 on, and
it only sees the seasons before that one. Then we forecast the season with whatever it picked. The settings on the site come
from the 2026 run, which saw 2012 to 2025.

## What it picked

It makes these eight changes in every run. Only two of the numbers move between runs. Elo's speed is 45 or 55, and the
doubt about a team's first game is 17 or 22 points. The runs for 2017 to 2020 also drop Total QBR from the quarterback
values, and the later ones keep it.

| | Before | Now |
|---|---|---|
| Elo's speed (K) | 25 | 45 |
| How much of an Elo rating carries over to the next season | 70 percent | none |
| How much of the margin rating carries over | 90 percent | all of it |
| How far the margin rating drifts in a week | 1.2 points | 0.6 points |
| How unsure it is about a team's first game | 10 points | 17 points |
| Home field taken out of the margin rating | 2.5 points | none |
| How much each start counts toward the usual quarterback, next to the one after it | 85 percent | the same |
| An input for how unproven the starting quarterback is | no | yes |

The first five are one idea. Elo and the margin rating used to do the same job. Both carried most of last season over, and
leaving Elo out only cost the forecasts 0.0005 in log loss. Now they split the work. The margin rating remembers every
season, and Elo only knows this one. Leaving it out costs 0.0014 now. The Method page's backtest tables still show the
ordinary Elo, since it's there as a baseline.

Leaving home field in the margins looks wrong, but there's a reason it works. Some teams host more games than they travel
to. They're a little better than their results say, by about 0.3 points for every extra home game, and leaving home field in
picks that up. The forecast still gives the home team its usual edge.

The quarterback input is worth the most, about half of the gain. Before it, a team starting someone new against a proven
quarterback did 2.4 points worse than we forecast (1,692 games, give or take 0.8). The input is 1 for a quarterback who has
never played. It falls to a half after 120 plays and keeps falling from there. We first tried a much lower starting value for
new quarterbacks, −0.35 EPA per play instead of −0.08, and that forecasts just as well. But new starters in FBS really
average between −0.01 and −0.05, so the site would have shown a number that nobody plays like.

## What it's worth

| | Typical miss before | Now | Change in log loss | Seasons it helped |
|---|---|---|---|---|
| 2017 to 2025 | 15.65 points | 15.56 points | −0.0029 (−0.0040 to −0.0018) | 9 of 9 |
| 2026 | 15.43 points | 15.23 points | −0.0047 (−0.0076 to −0.0019) | 1 of 1 |

Every season here was forecast with settings picked on the seasons before it. The settings on the site have seen 2017 to
2025, and they score 0.0001 better there than these do. So the published backtest flatters us by about that much.

Most of the gain is in games with an FCS team, where the typical miss goes from 15.60 points to 15.44. Between two FBS teams
it goes from 15.65 to 15.60.

## Against the closing line

These are the games since 2017 that had a closing line, forecast the same way. Log loss scores each win probability, and
lower is better.

| | Games | Before | Now | Closing line |
|---|---|---|---|---|
| Two FBS teams | 7,475 | 0.5225 | 0.5211 | 0.5172 |
| An FCS team | 5,966 | 0.4560 | 0.4514 | 0.4572 |
| All of them | 13,441 | 0.4930 | 0.4902 | 0.4906 |

So college is about even with the line now. The line is still better by 0.004 when two FBS teams play (0.000 to 0.007).
We're better by 0.006 when an FCS team does (0.001 to 0.010). By typical miss, the line is still a little better overall,
15.45 points against 15.50.

## What stays

Nothing beats the settings behind the total points model. The search tried all eight of them and rarely changed more than
one. The typical miss on seasons it hadn't seen stayed at 16.41 points. The play grade's settings, the quarterback values'
other settings, and the 25-point gap between levels stay too.

## The season simulations

Each simulated season makes every team a little better or worse than its rating, by a random amount. In college, that amount
was 0.8 times how unsure the margin rating is, and it came out too small. `doubt.py` stops the ratings partway through every
season since 2015, except 2020, and plays out the rest. Only 78 percent of FBS teams' real win totals landed inside the
simulations' 80 percent band. With the whole amount, 81 percent do, so the site uses that now. Playoff odds get a little
less sure of the favorites.

## Rerunning it

`research/play_grades/build.py` saves the tables, and the two scripts in `research/college_settings/` read them. `search.py`
takes about five minutes, and `search.py STATE.pkl totals` does the same for the total points model. `doubt.py` checks the
simulated win totals.
