# 4th downs

Written 2026-12-29. For every 4th down in an NFL game, the site shows the chance to win after going for it, kicking a field
goal, and punting. The math is in `hike2vec/fourth.py`, with a copy for the browser in `docs/assets/js/fourth.js`. The scripts
here are in `research/fourth_down/`.

## How a choice is priced

Each choice leads to a few likely results. The in-game win probability model prices each result, and the average is the
choice's chance to win.

A try converts at the league's rate for that distance and spot. From midfield that's 70 percent on 4th and 1, 43 percent on
4th and 5, and 29 percent on 4th and 10. After a conversion the ball goes to one of five equally likely spots past the first
down marker. That matters, because the median conversion on a longer try gains 6 yards more than it needs. After a failure
the other team takes over right there.

A field goal is made 87 percent of the time from 40 yards and 73 percent from 50. A miss gives the other team the ball where
it was kicked. A punt goes to the average spot for punts from that yard line.

All of these rates come from the last five seasons. Kickers keep getting better and teams convert more often than they did
ten years ago, so older seasons would undersell both. The start after a kickoff comes from last season alone, because the rules
keep changing it. It was the receiving team's 25 or so in 2023 and the 31 in 2025.

The game's own pregame forecast counts here. WPA treats every game as even at kickoff, which is right for credit and wrong for
advice.

## Did teams win as often as it said?

Yes. Each season from 2018 to 2025 was priced with a model and rates fitted only on earlier seasons. The table covers 31,028
4th downs in 2,219 games.

| The team | Plays | We said it wins | It won | Standard error |
|---|---|---|---|---|
| Went for it | 5,993 | 34.2% | 33.9% | 0.5 |
| Tried a field goal | 7,755 | 55.7% | 55.9% | 0.4 |
| Punted | 17,280 | 46.9% | 47.0% | 0.2 |

It holds across the range too. When it said 0 to 10 percent, teams won 3 percent. When it said 40 to 50, they won 45. When it
said 90 to 100, they won 97. The average gap is 0.9 points.

One input isn't season-ahead. The expected points model was fitted on all seasons. In the December 2026 audit, fitting it
on older seasons only changed nothing.

## Does following the calls win more?

Probably a little, but eight seasons can't prove it. On 2,903 plays the numbers said to go by 2 points or more and the team
kicked. Those teams won 1.0 point less often than their chance before the snap, give or take 0.8. On the 2,649 plays where the
team went, it won 0.1 points more often, give or take 0.9. The difference points the right way and is smaller than the noise.
The plays also weren't picked at random, since a coach knows things the numbers don't.

So the page calls anything under 2 points a toss-up.

## What teams do

| Season | Went for it | Went when the numbers said to by 2 points | Wins given up per team |
|---|---|---|---|
| 2018 | 15% | 41% | 0.3 |
| 2019 | 17% | 42% | 0.4 |
| 2020 | 19% | 51% | 0.3 |
| 2021 | 21% | 46% | 0.4 |
| 2022 | 19% | 43% | 0.5 |
| 2023 | 20% | 47% | 0.4 |
| 2024 | 20% | 53% | 0.4 |
| 2025 | 23% | 58% | 0.4 |

Nearly all of what's given up comes from kicking. Teams went when the numbers clearly said to kick only 55 times in eight
seasons.

## Next to nfl4th

The nfl4th package publishes its own numbers for the same plays. Its model starts from the betting line.
The two agree on whether to go or kick on 81 percent of 28,357 plays. When both see a gap of 2 points
or more, they agree on 99 percent. Most of the disagreements are toss-ups.

## What it leaves out

It uses the league's rates for everyone, so it doesn't know a team's kicker, its short-yardage offense, or the
defense. It doesn't know the weather either. It only grades going against kicking, and doesn't judge which kick. Overtime isn't
priced, since its rules have changed and there are few games to learn from.
