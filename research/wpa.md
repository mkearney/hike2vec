# Win probability added for every player

Written 2026-12-22. `hike2vec/wpa.py` gives every NFL player one number: how many wins his plays and snaps were worth
in a season, compared with an average player at his position. It replaced three numbers on the site: qbWPA, receiving
WPA, and the steadied rate. The tests are in `research/wpa/`. `research/qbwpa.md` and `research/player_wpa.md` cover
the earlier versions.

## How it works

Every play moves the offense's chance to win. `hike2vec/swings.py` measures the change so that only the play itself
moves it. A touchdown ends at the average kickoff spot, timeouts after the whistle don't count, and a 4th-down run or
pass is measured from the chance of going for it. Those rules came over from qbWPA unchanged.

The change is then shared twice, once among the offense and once among the defense. A player named on the play gets a
set share. What's left of the unit's change in that game goes to a pool, split by snaps. On offense, the pool is the
line. On defense, it's everybody. Game-by-game snap counts from nflverse say who was on the field, and they start in
2013, so WPA does too. About 99.9 percent of snaps match a player.

| Play | Player | Share |
|---|---|---|
| Pass, scramble, or run by the quarterback | Quarterback | 1/2 |
| Sack | Quarterback | 3/4 |
| Foul that wipes out his dropback (the defense's, or his own) | Quarterback | 1/2 |
| Pass | The receiver it's thrown to | 1/4 |
| Handoff | Runner | 1/2 |
| Foul on a play that doesn't count | The player flagged | 1/4 |
| Sack | Sacker | all |
| Interception, forced fumble, or pass broken up | Defender | 1/2 |
| Tackle on a play that failed | Tackler | 1/2 |
| Quarterback hit | Defender | 1/4 |
| Field goal, extra point | Kicker | all |
| Punt, kickoff, or return | Punter, kicker, or returner | 1/2 |

A field goal counts as the make or miss minus the usual chance from that distance, times what was riding on it. A punt
is measured against the average punt from that yard line. A kickoff is measured against the average start.

## What's built in

There used to be a raw rate and a steadied one. Now there's one number with four adjustments inside it.

The first is an even start. Every game is scored as if the teams were even at kickoff. qbWPA started from the real
pregame forecast, so a heavy favorite's good plays were already expected and earned less.

The second is the opponent. Each play is measured against what that opponent usually allows. A ridge regression of
every unit's games on the two teams sets each team's strength.

The third is the position. A player is compared with the average player at his position, per play, with each play
counted by its leverage (how much one point on the scoreboard was worth just then). So an average starter is at zero.

The fourth is sample size. Before dividing, every player gets a set number of average plays: 500 for a quarterback,
800 for a runner or receiver, 1,500 for a defender, 2,500 for a lineman, and 500 for a kicker. For scale, a full-time
quarterback has about 1,200 a season. Linemen need the most because all of their credit is a share of what the group
did. Then a second ridge regression looks at every unit's games and who played in them. It moves credit toward players
whose units did well whoever was next to them.

A season's WPA is that rate times the plays he was out there for. A career is the sum of its seasons.

## Does it work

The test is next season. Take each player's rate from one season, add the rates up across everyone on the field the
next season, and see how much of each unit's games they explain. There are 3,486 games from 2014 through 2026, each
with two offenses. A single game is mostly noise, so the numbers are small. A higher one still means the credit went to
the right players.

| Version | Share of next season explained |
|---|---|
| Games start from the real pregame forecast | 2.8 percent |
| Nothing pulled toward average | 4.1 percent |
| Pulled toward average, without the second regression | 4.4 percent |
| No opponent adjustment | 4.7 percent |
| On the site | 4.6 percent |

These numbers come from the win probability model WPA was built on. Two days later that model became the average of a
formula and trees (`research/play_grades.md`), and the test was run again on 3,517 games. The five versions explain 3.0,
4.1, 4.3, 4.6, and 4.6 percent. The old model scores 4.7 on the same games, so the switch changes little.

The even start matters most. It also wins when the target is expected points, which don't depend on the forecast at
all (5.1 percent against 3.3 for 2014 to 2020, and 5.3 against 3.8 since 2021).

The opponent adjustment does nothing for next season. It stays because it helps within a season. With rates from one
random half of a season's games and results from the other half, it raises the share explained from 6.1 percent to 6.5.

The sizes are about right too. A one-point difference in the summed rates should mean a one-point difference in
results. By position, it means 0.96 for quarterbacks, 0.88 for runners and receivers, 0.94 for linemen, 1.02 for
the front seven, and 0.74 for defensive backs, all within the error bars. That's how the numbers of average plays above
were picked. With one setting for all of offense, linemen came out at 0.53, so they were getting too much credit.

The shares came from the same kind of test. Regressing next season's results on each kind of play gave the
quarterback .43 of a pass (standard error .10), .73 of a sack (.27), and the receiver .28 of a target (.10). A runner
got .42 of a handoff (.21), and a tackle on a failed play .56 (.29). Any nearby set of shares does about as well, so
the module uses simple fractions.

## What it can't do

It can't always tell a player from his team. A player's rate correlates with his credit per
play the next season at 0.35 on offense and 0.25 on defense (300 or more average plays in both seasons). For players
who changed teams, it's 0.12 on defense and 0.02 on offense. Some of an offensive player's number belongs to the offense
he's in, and no split of the credit fixes that with the data that's public.

Linemen show it most. Snap counts say who played in a game, not on which play, and starting lines play nearly every
snap together. So a line's numbers move as a group.

Field goals barely repeat from year to year (0.03 per attempt, weighted by what was riding on them), and neither do
returns. Those players' numbers stay near zero on purpose.

Play-by-play participation data would say who was on the field for each play. It's only released after the season, so
the site can't use it.

## Leaders

This is from 13 finished seasons plus 2026 through December 6 (Week 13).

| Position | Since 2013 | This season |
|---|---|---|
| Quarterback | Patrick Mahomes +14.6, Tom Brady +10.4, Josh Allen +8.4 | Brock Purdy +1.07, Kirk Cousins +1.03, Joe Burrow +0.77 |
| Running back | Christian McCaffrey +1.7, Kyle Juszczyk +1.4, Kareem Hunt +0.9 | Chuba Hubbard +0.36, Christian McCaffrey +0.34, Jahmyr Gibbs +0.34 |
| Receiver | Tyreek Hill +2.5, Davante Adams +1.8, A.J. Brown +1.7 | Tee Higgins +0.22, CeeDee Lamb +0.19, Jaxon Smith-Njigba +0.18 |
| Tight end | Travis Kelce +4.1, Rob Gronkowski +2.1, George Kittle +1.5 | Sam LaPorta +0.20 |
| Offensive line | Joe Thuney +1.8, Andrew Wylie +1.2, Trey Smith +1.1 | Connor Colby +0.15, Jake Brendel +0.14, Trent Williams +0.12 |
| Defensive line | Aaron Donald +2.4, Danielle Hunter +2.0, Myles Garrett +1.7 | Jalen Redmond +0.19 |
| Linebacker | T.J. Watt +2.8, Khalil Mack +1.5, Von Miller +1.4 | Carson Schwesinger +0.31, Dallas Turner +0.19 |
| Defensive back | Harrison Smith +1.5, Malcolm Jenkins +1.2, Marcus Peters +1.1 | Jevon Holland +0.18, Josh Jobe +0.18 |
| Kicker | Justin Tucker +0.9, Chris Boswell +0.9 | Tyler Bass +0.14 |

The best season is Mahomes in 2022 at +3.03 wins. The totals are much smaller than qbWPA's were. A pass used to count
in full for both the passer and the receiver, zero wasn't average, and nothing was pulled toward average.

## How to run it

Pull the cached data first (`scripts/s3_data.sh pull nfl`). `python research/wpa/build.py /tmp/wpa` scores every
season three ways in about four minutes, and `python research/wpa/report.py /tmp/wpa` prints the tests and
writes the numbers on the model card. The pipeline keeps past seasons in `history/nfl/wpa.parquet` and only scores the
current one. It redoes the past when the win probability model is refit or the rules in `wpa.py` change.
