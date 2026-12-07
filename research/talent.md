# College recruiting talent

Written 2026-12-07. Public college models lean on recruiting rankings, and this one didn't use them. The input is
how much highly graded high-school talent a team signed over its last four recruiting classes. It goes into the
college linear game model. The code is in `hike2vec/talent.py`.

## The input

ESPN grades every recruit from the 2006 class on. The class lists don't say where a recruit
signed, but each recruit's own page does. The module reads that page for every recruit graded 75 or higher, which is
659 recruits in the 2006 class and 2,897 in 2026. Of the 28,727 pages, 95 percent name a school.

Grades have drifted up over the years, so a fixed grade cutoff counts more players in later classes. The input counts
only each class's top 1,200 recruits who name a school. A recruit's points are his grade minus the grade of the
1,200th recruit, plus one. A team's talent for a season is the sum over that season's class and the three before it.
In 2025 the median team had 26 points, a quarter of teams had 6 or fewer, and a team at the 90th percentile had
413. Classes sign in February, so a season's own class is known before it starts.

The linear model gets the home team's talent minus the away team's, in hundreds of points, twice: once as is and once
divided by the week. Talent says the most before a team has played. In the live model, a 100-point edge is worth
about 2.6 points of margin in week 1 and about 0.7 by week 10.

## Backtest

Season-ahead backtest, 2012 to 2025, 20,425 games, rerun through the full pipeline. Log loss of the blend; negative
is better.

| Games | Log loss change | 95% interval (by season) | Seasons better |
|---|---|---|---|
| All | −0.0028 | −0.0041 to −0.0015 | 12 of 14 |
| With a closing line (9,759) | −0.0042 | −0.0067 to −0.0017 | 8 of 12 |

On all games the blend goes from 0.4966 to 0.4938. On games with a line it goes from 0.4863 to 0.4821, against 0.4757
for the line, so the gap to the line shrinks from 0.0106 to 0.0064. The gain is in the first half of the season:
−0.0081 in weeks 1 and 2, −0.0060 in weeks 3 and 4, and −0.0018 in weeks 5 to 8. From week 14 on it's 0.0007 worse,
which is within noise. The neural network doesn't use the input, and its numbers didn't move.

## Tried and dropped

A plain grade cutoff (grade minus 74 for everyone graded 75 or higher) scored the same as the top 1,200 in a scratch
test, but it gives later classes more weight just for grade drift. Points per drive as a sixth adjusted rating, on
top of talent, changed log loss by 0.0001 and isn't in. The same was true in the NFL (`research/roster.md`).
