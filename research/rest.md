# Teams with nothing to play for

Written 2026-12-07. Some NFL teams go into the last regular-season week with their playoff seed already settled. Their
coaches often rest starters. The question was whether the game forecast should know that. The code is in
`research/rest/`, and the shipped parts are `settled`, `rest_flags`, and `final_week_locks` in `hike2vec/playoffs.py`.

## Finding the locked teams

For each season from 2012 to 2025, every game before the last week counts as played. Then every win/loss combination
of the last week's games goes through the playoff simulator's seeding rules. A conference only depends on games with
one of its teams in them, which is usually 8 games, or 256 combinations. A team is locked when it gets the same seed
in all of them. It's out when it misses the playoffs in all of them.

The simulator's tiebreakers stop at division or conference record, then flip a coin. A seed that hangs on a coin flip
counts as not settled. That makes the check a little cautious, since the real rules would settle some of those ties.

That finds 27 locked teams over 14 seasons, about two a year. Ten of them were 1 seeds. The list matches what
happened: the 2018 Saints, 2020 Chiefs, 2023 Ravens and Browns, and 2024 Chiefs all sat starters and lost. The 2024
Chiefs lost 38 to 0.

## What happened in their games

The season-ahead forecast (models trained only on earlier seasons) had the locked teams winning by 3.8 points on
average. They lost by 3.6 and won a third of their games. That's 7.3 points worse than forecast, with a 95 percent
interval of 2.4 to 12.5 points.

The closing line saw it coming. It had those teams losing by 2.0, and they did 0.1 points worse than that (20 games
with a line). So the market already moves about 7 points for resting starters.

Teams already out of the playoffs are different. The forecast had them losing by 8.2, and they lost by 7.1. There's no
sign that they quit, so they aren't flagged.

## Does a shift help

The fix is simple: take k points off a locked team's forecast margin. There are two ways to test it. The first fits k
on every other season and tests on the one left out. The second fits k on earlier seasons only, which is what the live
site could have done at the time.

| Fit k on | k | Log loss, 27 games | 95 percent interval of the change |
|---|---|---|---|
| No shift | 0 | 0.862 | |
| Every other season | -6.3 to -8.0 | 0.694 | -0.358 to +0.030 |
| Earlier seasons only | -17.7 to 0 | 0.719 | -0.263 to -0.029 |

Log loss measures how good the win probabilities were (lower is better; a coin flip scores 0.693). Without the shift,
those 27 games scored worse than a coin flip. With it, they score about the same as the closing line on the games
that have one (0.690 against 0.678). Over all 224 last-week games the gain is 0.017 to 0.020. Over the whole backtest
it's 0.001, since these games are rare.

A fixed 7-point shift, close to the full-sample fit of 7.3, scores 0.685 on the 27 games.

## How it runs on the site

The flag became an input to the NFL linear game model instead of a fixed shift (`research/roster.md` has that
backtest, next to healthy roster value). The model prices a lock at about 8 points. Rerun on the backtest that
includes the input, locked teams still did 2.8 points worse than forecast, but that interval crosses zero (-8.1 to
+2.3), so there's no second shift on top.

Once every remaining regular-season game is in the last week, each update checks which teams are locked. The playoff
odds use the same margins for those games, which matters for the opponents still fighting for a spot. The game card
says "seed locked" next to the team.

The check runs again as games finish. A Saturday result can lock a team that plays on Sunday.

## What it doesn't do

Twenty-seven teams is a small sample, so the size of the shift is rough. Coaches differ a lot. The 2019 Ravens rested
Lamar Jackson and still won by 18. A team locked two weeks out sometimes rests in the second-to-last week too, and
that week isn't flagged. Checking it would mean seeding about 65,000 combinations per conference, which is still
quick. There were too few cases to test it here.
