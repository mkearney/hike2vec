# Getting more out of the plays

Written 2026-12-22. The play-by-play had just gained snap times, yards after the catch, air yards, and penalties, and
qbWPA was new too (one WPA for every player has since replaced it). This note asks what the plays can add to the
forecasts, new fields included. The code is in `research/play_grades/`.

Everything here is season-ahead. Each season from 2012 to 2025 (2016 to 2025 for in-game numbers) is forecast by models
fit on earlier seasons only. Lower log loss is better, and a coin flip scores 0.693. Intervals are 95 percent, from
redrawing games.

## What changed

| | NFL before | NFL now | College before | College now |
|---|---|---|---|---|
| Win probability before kickoff | 0.6195 | 0.6177 | 0.4960 | 0.4878 |
| The same, games with a closing line | 0.6224 | 0.6204 | 0.4921 | 0.4861 |
| The closing line | 0.6167 | 0.6167 | 0.4825 | 0.4825 |
| Typical miss on the total, in points | 13.49 | 13.42 | 16.82 | 16.60 |
| Win probability during the game, per play | 0.4541 | 0.4491 | 0.3638 | 0.3572 |

College closes 63 percent of its gap to the line, and it's better in 13 of 14 seasons. The NFL closes about a third of
its gap, in 9 of 14 seasons, but that gain isn't settled. Its linear model improved by 0.0015, with an interval from
0.0038 better to 0.0008 worse.

## The play grade

A final score is one noisy number. A tipped pass or a long punt return can move it by a touchdown without saying much
about next week. The play grade rates a game by how its plays went. It averages four gaps between the two teams, each
scaled to points.

The first is yards per run. The first four yards count in full, the next six count half, and the rest don't count, so
one long run can't make a grade. The second is the share of first-down plays that add expected points. The third is
the share of plays that gain 20 yards passing or 12 running. The fourth is the share of possessions that reach the
opponent's 40. Plays after a game is out of hand don't count toward the first three.

Those four came out of 34 candidates, tested on college games and added one at a time. The rest include turnovers,
sacks, third downs, EPA by down, starting field position, and points per trip inside the 40.

The filter behind the margin rating turns the grades into a team rating. That rating is a worse forecast than the
margin rating when each works alone (0.524 against 0.498 in college, 0.652 against 0.631 in the NFL). It earns its
place by knowing something the margins don't. Together they score 0.495 and 0.630.

## Experience

Returning production is the usual fix for college's first weeks, but it takes rosters we don't have for past seasons.
The box scores have a stand-in. Once a team has played, its box scores say who's on it, and past box scores say what
those players did before, at any school. Experience adds up the past rushing and receiving yards of everyone who has
played for the team this season. Last season counts in full and each earlier one counts half as much as the next.
Transfers bring their yards with them. Quarterbacks are left out, since they have a rating of their own.

It's blank for a team's first game. Versions of it for the NFL didn't clearly help (0.0007 better at most, inside the
noise), so it's college only.

## Past opponents and past seasons

The margin rating used to move only the two teams that played. Now the filter keeps track of how every pair of teams
is tied together, so a result also moves their past opponents. In college that matters most in the first two weeks and
in games with FCS teams. In the NFL it changes nothing much, since everyone plays 17 games on a connected schedule.

College ratings also kept too little from the season before. They now carry over 90 percent, up from 70.

## What each piece adds

This table takes one piece out of the finished linear model and refits it. Positive numbers mean the model gets worse
without it.

| Taken out | NFL | College | College, games with a line |
|---|---|---|---|
| Play grade | +0.0005 | +0.0028 | +0.0025 |
| Experience | | +0.0017 | +0.0022 |
| Moving past opponents | +0.0001 | +0.0013 | −0.0001 |
| 90 percent carry-over | | +0.0005 | 0.0000 |

The NFL model also dropped its eight points and EPA ratings, this season's and last season's. The margin rating and
the play grade cover them. Putting them back makes it 0.0004 worse. College keeps them, since dropping them there
costs 0.0004.

## Totals

The totals model used to add up both teams' adjusted points. Now it uses two ratings of its own, from the same filter:
how many more points a team's games have than average, and how many more plays. It also counts the gap between the
teams, since mismatches score more, and college gets the starting quarterbacks the NFL already had. In college the
typical miss is lower in all 14 seasons.

Pace here is a plain count of plays. Snap times were the obvious new thing to try, and nothing built on them beat the
count: seconds between snaps, seconds of game clock per play, or the pace in neutral situations. Neither did pass rate
or no-huddle rate.

## During the game

The win probability model was 200 trees. It now averages the trees with a formula, 60 percent formula and 40 percent
trees. The formula treats the rest of the game as a random walk. It expects the final margin to be the lead, plus the
drive's expected points, plus what's left of the pregame forecast. The spread around that shrinks with the square root
of the time left. Eight numbers are fitted, and every play shares them.

| | NFL | College |
|---|---|---|
| Trees alone | 0.4524 | 0.3604 |
| Formula alone | 0.4498 | 0.3569 |
| Average | 0.4491 | 0.3572 |

The average beats the trees by 0.0033 in both leagues, and in all ten seasons in each. The formula's share hardly
matters between 50 and 80 percent. College would take a bit more of it, for a gain of 0.0003.

The formula has four parts beyond the lead, the drive, and the forecast. Here's what the average loses without each one.

| Taken out | NFL | College |
|---|---|---|
| How often each offense's plays have worked so far | +0.0002 | +0.0004 |
| The lead so far, as a sign of the better team | +0.0004 | 0.0000 |
| Who gets the second-half kickoff | +0.0003 | 0.0000 |
| Time a leader could kneel away | +0.0001 | 0.0000 |

`research/wp_calibration.md` found the old model too timid in the last minute, since trees can't easily learn when a
leader can kneel out the clock. The formula counts the time a leader could kneel away as already gone.

The average also helps with punts. Late in close games, the trees made a failed third down look too cheap and put the
rest of the cost on the punt after it. In the Vikings and Patriots game on December 10, a third-down sack with two
minutes left cost 2.7 points of win probability, and the punt after it cost 12.5. Now they cost 5.5 and 5.9. This season
has 111 failed third downs like it, in the last eight minutes of a one-score game. The punt after them now costs 2.7
points on average, down from 5.0.

## Checks

Any search this wide finds things that aren't there. Three checks look for that.

The first is hindsight. For dates across the backtest, the ratings were rebuilt from only the games before that date.
They match the full run's exactly, for every game on every date tried.

The second is luck. Picking the grade's parts again on 2012 to 2018 alone, then scoring 2019 to 2025, still helps in all
seven seasons (−0.0029).

The third is 2026. Nothing here was chosen on it, and it was looked at once, after everything above was settled. The old
and new models, both fit through 2025, forecast this season's games through December 21.

| | NFL before | NFL now | College before | College now |
|---|---|---|---|---|
| Games | 223 | 223 | 1,588 | 1,588 |
| Win probability before kickoff | 0.5976 | 0.5941 | 0.5071 | 0.5007 |
| Typical miss on the margin, in points | 12.12 | 12.01 | 15.69 | 15.44 |
| Typical miss on the total, in points | 13.52 | 13.55 | 16.21 | 15.84 |
| Win probability during the game, per play | 0.4666 | 0.4603 | 0.3775 | 0.3717 |

All four college gains clear the noise. The NFL's games are too few to say, but three of its four numbers moved the
right way. On college games with a line, the line scored 0.4945 and the model went from 0.5068 to 0.5004.

College picked 1,191 winners in 1,588 games, up from 1,172. The NFL picked 152 in 221, down from 157 (two games were
ties). It changed nine picks, all of them near coin flips, and got two right.

## Against the betting line

The edge layer asks how much of our gap from the line shows up in results (`research/edge.md`). The slope went from
0.12 to 0.30 for college spreads and from 0.12 to 0.21 in the NFL. Replayed season by season, the college bets it flags
won 54.5 percent of 3,282, against 50.3 percent of 620 before. The NFL's won 50.3 percent of 501.

A jump like that was a warning sign once before, when a quarterback input knew who had finished the game. The
hindsight check above rules that out for the new ratings. The number still flatters the model, since the carry-over,
the drift, and the four parts were picked on these same seasons. On 2026's games the college slope is 0.24 (standard
error 0.09), so the model does know something the line doesn't. But the bets it would have flagged went 297-271, or
52.3 percent. Breaking even takes 52.4.

## Repeated plays

Some college games list the same play, or a whole drive, more than once. There are 24,580 repeated rows, about 1 percent
of the rows before 2014 and under half a percent since. One game has the same drive 16 times. They inflated play
counts and sums. `epa.drop_repeats` now removes them before anything is fit. The NFL has 14.

## What didn't help

qbWPA, as a second rating of the starting quarterback, changes the NFL model by 0.0002 or less either way. In place of
the rating the model has, it's 0.0013 to 0.0017 worse. Win probability swings with the moment, so it takes longer to
say who's good.

Yards after the catch and air yards can't be tested yet. The feed has them for 2025 and 2026 and almost nothing
before. Penalties were tested as a rating of their own, and they don't repeat enough to help.

For the margin, these also did nothing or made it worse: weighting recent college seasons more, a spread that depends on
the total or the mismatch, talent that pulls the carry-over, ratings at several speeds, and a small network on what the
linear model gets wrong. In the NFL so did past yards by returning players and the grade's four parts as separate
inputs.

For win probability: a spread scaled by the total, timeouts, home field, or EPA per play in the formula, a separate
overtime spread, bagged trees, trees trained on the final margin or on the next quarter, and trees that see the
formula's answer.

## Running it

`build.py` saves the site's own tables for one league. `pieces.py`, `wp_parts.py`, and `hindsight.py` read that file and
print the numbers above. `check_2026.py` scores this season with two versions of the code and compares them.
