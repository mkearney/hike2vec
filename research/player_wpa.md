# Win probability added for every player

Replaced on 2026-12-22 by one WPA for every player (`research/wpa.md`). The code and scripts this describes were
removed then. They're in the git history at commit f009a6f.

Written 2026-12-21. qbWPA (`hike2vec/qbwpa.py`) gives quarterbacks credit for the change in win probability on the
plays they control. This study hands the same changes to everyone else the play-by-play names, then checks whether a
player's number repeats. The scripts are in `research/player_wpa/`. Of the new roles, only receivers' WPA went on
the site.

## How plays are credited

Each graded play's change is measured the way qbWPA measures it. After a score, it ends at the next kickoff spot,
timeouts called after the whistle don't count, and the last snap of a half counts zero. The pregame forecast leaves
out both starting quarterbacks' ratings. On 4th down, runs and passes start from the chance of going for it, so the
coach's call doesn't count.

There are six roles. Quarterbacks get qbWPA as the site has it. Runners get their designed runs in full, except the
quarterback's own, which are already in qbWPA. Receivers get their targets in full, so the passer and the receiver
share each pass, the way Value shares EPA. Defenders get the other side of each play the defense won, split among the
players the text credits with `defenders.py`'s weights: sacks, interceptions, and forced fumbles in full, QB hits at
half, and tackles on failed plays at a quarter. Kickers get field goal attempts, and punters get punts, both measured
from the chance before the snap. A punt's return and coverage count toward the punter.

Each credit sits next to the EPA of the same plays, so the two can be compared on equal footing. Rates are points
(percentage points of a win) per play, or per game for defenders, who are credited on only a few plays a game.

## Does it repeat

For every player-season with enough plays, the games were split in half at random 40 times. The table gives the
average correlation between the two halves' rates, for WPA and for EPA on the same plays. It also gives the
correlation from one season to the next, and how many plays a rate needs before it's half signal and half noise.

| Role | Per half | Split-half WPA | Split-half EPA | Next season WPA | Next season EPA | WPA vs EPA | Half signal, WPA | Half signal, EPA |
|---|---|---|---|---|---|---|---|---|
| Quarterbacks (300+ plays) | 284 plays | 0.22 | 0.47 | 0.31 | 0.45 | 0.81 | 990 plays | 320 plays |
| Runners (100+ runs) | 95 runs | 0.09 | 0.21 | 0.03 | 0.16 | 0.77 | 980 runs | 350 runs |
| Receivers (50+ targets) | 44 targets | 0.17 | 0.28 | 0.25 | 0.38 | 0.81 | 210 targets | 110 targets |
| Defenders (8+ games) | 7 games | 0.32 | 0.41 | 0.42 | 0.51 | 0.87 | 14 games | 9 games |
| Kickers (15+ attempts) | 14 attempts | 0.07 | 0.17 | 0.05 | 0.20 | 0.62 | 180 attempts | 70 attempts |
| Punters (30+ punts) | 35 punts | 0.21 | 0.26 | 0.27 | 0.32 | 0.47 | 130 punts | 100 punts |

WPA repeats less than EPA for every role. That's expected. WPA weights each play by how much the game hung on it, so a
few late plays in close games carry most of a season. It's a record of when a player came through, and the timing is
mostly luck.

The roles split into three groups. Receivers and defenders have usable signal. A receiver's rate is half signal at
about 210 targets, a season and a half for a starter, and a defender's at about 14 games. Quarterbacks are in between,
at about 990 plays. Runners and kickers have almost none. A runner's rate from one season says nothing about the next
(correlation 0.03), and a kicker's barely more (0.05). Their WPA mostly says when they got the ball.

Within a season, WPA and EPA rates agree closely for the offense (0.77 to 0.81), so WPA mostly repackages EPA with
weights for the moment. Defenders' WPA follows their EPA even more closely (0.87), because both count the same
credited plays. It adds little to Defender EPA. Punters are the exception (0.47), since a punt's value in win
probability depends on the score and clock more than its value in expected points does.

## The quarterbacks' steadied rate was too strong

Taking the quarterbacks' own ratings out of the forecast made qbWPA steadier. With the same split, the season split-half
correlation rose from 0.16 to 0.23 at about 284 plays a half. That moves the plays needed for half signal from about
1,500 to about 960. The site padded each rate with 1,700 league-average plays (`qbwpa.K_STEADY`), set before the
change, so it pulled rates toward average harder than the data says. It now uses 1,000.

## Leaders, this season and career

The tables are in the project's `player-wpa` folder, one per role for this season and for careers, with total WPA,
the rate, a steadied rate (padded with the half-signal number of plays at the role's league rate), and EPA. This
season runs through the 192 games in the cached data, so the latest weeks are missing.

Among receivers this season, Jaxon Smith-Njigba leads at +232 points on 113 targets (+2.05 per target, steadied +1.10).
Tee Higgins is next at +173. Over careers since 2009, Travis Kelce leads at +1,892 points on 1,737 targets, ahead of
Davante Adams, Julio Jones, Mike Evans, and Tyreek Hill. Among defenders, T.J. Watt's career rate (+7.3 points a game)
leads by a wide margin, and Aaron Donald is next at +5.2.

## Limits

Passers and receivers share credit, so the two don't add up to a team's total. Defenders only get credit, never
blame, because the text doesn't name who missed a tackle or a coverage. Linemen and cover players get almost nothing,
since the play-by-play doesn't say who was on the field. The average field goal attempt reads -0.59 points, because the
chance before a 4th-down snap averages over what teams usually do there, so kickers should be compared by rate against
that average, not by total. Kickoffs have no down, so they aren't graded, and kick returners get nothing.

## What to put on the site

Receivers' WPA is now on the WR/TE tab and on player pages next to Value (`qbwpa.targets`), with a steadied rate
padded by 200 targets (`qbwpa.K_STEADY_TGT`). Defenders' WPA would mostly repeat Defender EPA. Runners' and kickers' WPA shouldn't be shown as a measure of
skill. At most, it could be a plain record of what happened.

## How to run it

Pull the cached data first (`scripts/s3_data.sh pull nfl`). `python research/player_wpa/build.py /tmp/player_wpa`
credits every play since 2009 in about 50 seconds. `python research/player_wpa/report.py /tmp/player_wpa OUT` prints
the table above and writes `stability.csv` and the leader tables to OUT.
