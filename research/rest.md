# Teams with nothing to play for

Written 2026-12-07. Some NFL teams go into the last regular-season week with their playoff seed already settled. Their
coaches often rest starters. The question was whether the game forecast should know that. The code is in
`research/rest/`, and the shipped parts are `settled`, `rest_flags`, and `final_week_locks` in `hike2vec/playoffs.py`.

Updated 2026-12-29 with the full tiebreakers. The first version stopped at conference record and found 27 locked teams.

## Finding the locked teams

For each season from 2012 to 2025, every game before the last week counts as played. Then every win/loss combination
of the last week's games goes through the playoff simulator's seeding rules. A conference mostly depends on games with
one of its teams in them, which is usually 8 games, or 256 combinations. The other conference's games only matter when a
tie comes down to strength of victory (the combined record of the teams you beat) or strength of schedule (the combined
record of everyone you played). Those combinations get tried too. A team is locked when it gets the same seed in all of
them. It's out when it misses the playoffs in all of them.

The simulator follows the league's tiebreakers through strength of schedule, then flips a coin. A seed that hangs on a
coin flip counts as not settled. The rules give the real seeds in every season since 2002 (`tests/test_playoffs.py`).

That finds 32 locked teams over 14 seasons, about two a year. Eleven of them were 1 seeds. The list matches what
happened: the 2018 Saints, 2020 Chiefs, 2023 Ravens and Browns, and 2024 Chiefs all sat starters and lost. The 2024
Chiefs lost 38 to 0.

## What happened in their games

The season-ahead forecast (models trained only on earlier seasons) had the locked teams winning by 3.5 points on
average. They lost by 3.3 and won 12 of 32 games. That's 6.7 points worse than forecast, with a 95 percent interval of
2.5 to 11.0 points.

The closing line saw it coming. It had those teams losing by 2.4, and they did 0.3 points better than that (24 games
with a line). So the market already moves about 6 points for resting starters.

Teams already out of the playoffs are different. The forecast had them losing by 8.2, and they lost by 7.2. There's no
sign that they quit, so they aren't flagged.

## Does a shift help

The fix is simple: take k points off a locked team's forecast margin. There are two ways to test it. The first fits k
on every other season and tests on the one left out. The second fits k on earlier seasons only, which is what the live
site could have done at the time.

| Fit k on | k | Log loss, 32 games | 95 percent interval of the change |
|---|---|---|---|
| No shift | 0 | 0.839 | |
| Every other season | -7.3 to -5.8 | 0.714 | -0.292 to +0.038 |
| Earlier seasons only | -6.9 to +1.9 | 0.738 | -0.186 to -0.022 |

Log loss measures how good the win probabilities were (lower is better; a coin flip scores 0.693). Without the shift,
those 32 games scored far worse than a coin flip. With it, they come close to one. On the 24 games with a closing line,
the shift takes the forecast from 0.829 to 0.710, and the line scores 0.681. Over all 224 last-week games the gain is
0.014 to 0.018. Over the whole backtest it's 0.001, since these games are rare.

A fixed 7-point shift, close to the full-sample fit of 6.7, scores 0.706 on the 32 games.

## How it runs on the site

The flag became an input to the NFL linear game model instead of a fixed shift (`research/roster.md` has that
backtest, next to healthy roster value). The model prices a lock at about 8 points. Rerun on the backtest that
includes the input, the first 27 locked teams still did 2.8 points worse than forecast, but that interval crosses zero
(-8.1 to +2.3), so there's no second shift on top.

Once every remaining regular-season game is in the last week, each update checks which teams are locked. The playoff
odds use the same margins for those games, which matters for the opponents still fighting for a spot. The game card
says "seed locked" next to the team.

The check runs again as games finish. A Saturday result can lock a team that plays on Sunday.

## What it doesn't do

Thirty-two teams is a small sample, so the size of the shift is rough. Coaches differ a lot. The 2019 Ravens rested
Lamar Jackson and still won by 18. A team locked two weeks out sometimes rests in the second-to-last week too, and
that week isn't flagged. Checking it would mean seeding about 65,000 combinations per conference, which is still
quick. There were too few cases to test it here.
