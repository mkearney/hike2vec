# Coverage: ranking NFL corners

Written 2026-12-06. Two share images that rank every NFL corner with 350 or more defensive snaps in the 2026 regular
season, through week 13. That's 82 players. `research/coverage/corners.py` rebuilds them for any season.

## The number

Each corner gets adjusted yards allowed per 60 defensive snaps, compared to the average corner in the group. Sixty
snaps is about one game. Adjusted yards are the yards allowed on throws at him, plus 20 per touchdown, minus 45 per
interception. Those are the weights behind adjusted net yards per attempt, a common passing stat. A corner at +20
allows about 20 fewer adjusted yards per game than average.

The data is game charting from Pro Football Reference (via nflverse), which assigns each target to a defender, plus
nflverse snap counts. Rosters split corners from safeties among players listed only as DB.

## Limits

There are two. The first is that snaps include run plays, because coverage snaps aren't public. A corner on a team
that faces a lot of runs looks a little better per snap. The second is sample size. Most corners have 30 to 60
targets, so one long touchdown can move a player 10 spots. Read the top and bottom 15 as real and the middle as noise.

## The images

`corners_2026_ranking.png` is the full ranked list with team logos, targets, yards per target, and touchdowns against
interceptions. `corners_2026_scatter.png` splits the number in two: how often a corner is thrown at, and what happens
when he is. `corners_2026.csv` holds every number in both.
