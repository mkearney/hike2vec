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

# Defensive line: pass rush and run defense

Written 2026-12-06. Two more images rank 125 linemen and edge rushers with 350 or more defensive snaps on two jobs.
`research/coverage/dline.py` rebuilds them.

Pass rush counts pressures: hurries, hits, and sacks from the same game charting. Run defense counts stops. A stop is
a tackle, solo or assisted, on a designed run that leaves the offense behind schedule. That means a gain under 40
percent of the yards needed on first down, under 60 percent on second, or short of the line to gain on third and
fourth. Stops come from play-by-play tackle credits.

Snap counts don't say which snaps were passes, so each game's snaps are split by the team's pass and run mix that
game. Each player is then compared to the group average in plays per 60 snaps. A pressure and a stop count the same.
The total is the sum of the two.

The group is everyone listed as a lineman, plus outside linebackers who pressure the QB on at least 2 percent of pass
snaps. Off-ball linebackers sit near 1 percent and edge rushers well above, so the cutoff splits them cleanly. A few
stars, like Micah Parsons and Myles Garrett, miss the 350-snap cutoff this season.

There are two limits. The first is that stops favor players on teams that face a lot of runs, and the play-mix split
only partly fixes that. The second is that a pressure and a stop aren't worth exactly the same, and a sack is worth
more than a hurry. Counting them equally keeps the number easy to read.
