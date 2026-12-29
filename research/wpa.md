# Win probability added for every player

Written 2026-12-22. The numbers were redone the next day, after three fixes: how players are named, which play a score
lands on, and how much a quarterback gets for his own runs (all below). They're from before December 24, when a fix to field
position moved a typical quarterback's season by 0.1 wins (`research/model_audit.md`).

`hike2vec/wpa.py` gives every NFL player one number: how many wins his plays and snaps were worth in a season, compared
with an average player at his position. Linemen are scored in a new way since December 28 ("Telling linemen apart" below).
It replaced three numbers on the site: qbWPA, receiving WPA, and the steadied
rate. The tests are in `research/wpa/`. `research/qbwpa.md` and `research/player_wpa.md` cover the earlier versions.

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
| Pass | Quarterback | 1/2 |
| Sack, scramble, or run by the quarterback | Quarterback | 3/4 |
| Foul that wipes out his dropback (the defense's, or his own) | Quarterback | 1/2 |
| Pass | The receiver it's thrown to | 1/4 |
| Handoff | Runner | 1/2 |
| Foul on a play that doesn't count | The player flagged | 1/4 |
| The same foul by an offensive lineman | The lineman | all |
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
800 for a runner or receiver, 1,500 for a defender, 2,000 for a lineman, and 500 for a kicker. For scale, a full-time
quarterback has about 1,200 a season. Linemen need the most because all of their credit is a share of what the group
did. Then a second ridge regression looks at every unit's games and who played in them. It moves credit toward players
whose units did well whoever was next to them.

A season's WPA is that rate times the plays he was out there for. A career is the sum of its seasons.

## Does it work

The test is next season. Take each player's rate from one season, add the rates up across everyone on the field the
next season, and see how much of each unit's games they explain. There are 3,518 games from 2014 through 2026, each
with two offenses. A single game is mostly noise, so the numbers are small. A higher one still means the credit went to
the right players.

| Version | Share of next season explained |
|---|---|
| Games start from the real pregame forecast | 2.9 percent |
| Nothing pulled toward average | 4.1 percent |
| Pulled toward average, without the second regression | 4.2 percent |
| No opponent adjustment | 4.5 percent |
| On the site | 4.5 percent |

These numbers come from the win probability model WPA was built on. Two days later that model became the average of a
formula and trees (`research/play_grades.md`), and the test was run again on 3,517 games. The five versions explain 3.0,
4.1, 4.3, 4.6, and 4.6 percent. The old model scores 4.7 on the same games, so the switch changes little.

The even start matters most. It also wins when the target is expected points, which don't depend on the forecast at
all (5.6 percent against 3.5 for 2014 to 2020, and 5.4 against 3.5 since 2021).

The opponent adjustment does nothing for next season. It stays because it helps within a season. With rates from one
random half of a season's games and results from the other half, it raises the share explained from 6.8 percent to 7.4.

The sizes are about right too. A one-point difference in the summed rates should mean a one-point difference in
results. By position, it means 0.91 for quarterbacks, 0.74 for runners and receivers, 1.23 for linemen, 1.03 for
the front seven, and 0.65 for defensive backs, all within the error bars. That's how the numbers of average plays above
were picked. With one setting for all of offense, linemen came out at 0.53, so they were getting too much credit.

The shares came from the same kind of test. Regressing next season's results on each kind of play gave the
quarterback .43 of a pass (standard error .10), .73 of a sack (.27), and the receiver .28 of a target (.10). A runner
got .42 of a handoff (.21), and a tackle on a failed play .56 (.29). Any nearby set of shares does about as well, so
the module uses simple fractions.

## The quarterback's own runs

Until December 23, a quarterback got half of his own scrambles and runs, the same as a pass. Nobody had tested that
number. Lamar Jackson's and Cam Newton's MVP seasons ranked low enough to raise the question, so
`research/wpa/shares.py` tests it.

The best test is a change at quarterback. In 354 team-seasons since 2013, a team used more than one. The line, the
receivers, and the coaches mostly stay the same, so a change in the offense is mostly the quarterback. If a kind of play
is all his, his record on it in other seasons should show up in full. This is the share of each that did, first in win
probability and then in expected points, with standard errors.

| Play | By win probability | By expected points | Old share | New share |
|---|---|---|---|---|
| Pass | .47 (.10) | .49 (.09) | 1/2 | 1/2 |
| Sack | .83 (.31) | .93 (.28) | 3/4 | 3/4 |
| His scrambles and runs | 1.26 (.35) | 1.60 (.40) | 1/2 | 3/4 |

Passes and sacks came out close to where they were. His own runs are worth more than half, and maybe all of it. ESPN's
Total QBR, which splits credit using film, agrees. With half of his runs, a quarterback who ran more came out lower here
than there: 0.22 points of QBR for each extra run in 100 snaps (0.08). With three quarters, it's 0.06.

He gets three quarters because that's his share of a sack. Either way he kept the ball, and the rest is the line's. All
of it fits about as well. Next season's results can't tell these apart. With half, three quarters, or all of it, the
numbers explain 4.5 percent.

Quarterback seasons moved by 0.04 wins on average. Jalen Hurts' 2022 gained the most, 0.30 wins with the playoffs.
Matt Ryan's 2015 lost the most, 0.15.

He still gets nothing for handoffs. They do go a little better with a quarterback who runs: 0.0023 EPA for each extra
designed run in 100 snaps (0.0011). But that's from teams that changed quarterbacks, and without Taysom Hill's Saints,
it's gone.

## Telling linemen apart

Until December 28, linemen who played the same snaps got the same credit. Nobody publishes blocking assignments for free,
so `research/wpa/linemen.py` tests what the play-by-play can say about them. It asks whether each clue says anything
about a lineman next to his own linemates. A real skill should show up again the next season, and teams should pay for it.
The numbers are correlations, with a standard error of about 0.02 for the next season and 0.03 for the contract.

| Clue | Next season | Next contract |
|---|---|---|
| Who got the sack | 0.16 | 0.03 |
| His penalties | 0.10 | 0.05 |
| How runs at his spot did | 0.05 | 0.01 |
| Who made the tackle on runs at his spot | 0.01 | 0.01 |

The first two carry over. The tackler doesn't. When a run fails, the text names who made the tackle, but that's often
someone who got off another block or wasn't blocked at all. Run direction doesn't help either. So runs are still split
evenly. The two run rows cover 2013 through 2024, the seasons with weekly depth charts.

For sacks, the text names the defender but not who was blocking him. His position narrows it down. An edge rusher's sack is
charged 80 percent to the two tackles. An interior lineman's goes 84 percent to the guards and the center. A blitzer's is
split evenly. It can't say which tackle was beaten. Depth charts list left and right ends, but using the side didn't
help. Every lineman's sacks are compared with the average at his spot, since tackles face the better rushers. A sack costs
3.9 points of win probability next to an average dropback. His rate is pulled toward average by 1,500 dropbacks, which
comes from how well one half of a season matches the other. The line as a group still gets a quarter of each sack. This
only moves credit between linemates.

A lineman's penalty on a play that doesn't count is now all his. He used to get a quarter, and his linemates split the
rest. About half of all linemen's flags also counted for nobody, because the box score rarely lists linemen. They're now matched by name
to the snap counts.

This compares the finished numbers, again next to a lineman's own linemates. The target for the next season is his sacks and
penalties. In the last row, sacks are charged to the wrong linemen on purpose.

| Version | Next season | Next contract |
|---|---|---|
| Before | 0.02 | 0.04 |
| Penalties in full | 0.06 | 0.05 |
| Penalties and sacks (on the site) | 0.09 | 0.06 |
| Sacks charged wrong | 0.06 | 0.05 |

The gains are real but small. A lineman's season moves by 0.02 wins on average. Laremy Tunsil's 2019 went from +0.05 to
-0.05, and Alejandro Villanueva's 2021 went from +0.02 to -0.18. For linemen who changed teams, there still isn't a
clear signal (0.02, with a standard error of 0.05).

The second regression now holds linemen closer to their own rate (40,000 average plays instead of 15,000). It was adding
differences between linemates that didn't last.

## Names in the play text

A player only gets credit when the play text names him, and until December 23 the parser missed a lot of names. There
were five gaps. Many touchdowns use the scoring summary's words ("Travis Kelce 19 Yd pass from Patrick Mahomes"), so
1,454 of the 11,635 touchdown passes since 2013 had no passer. An interception returned for a touchdown names only the
defender. The word after a receiver's name ran into it ("intended for T.Gerhart INTERCEPTED by"), so 97 percent of
interceptions had no receiver. Notes before the snap ("Direct snap to D.Henry.") hid the runner. And the box score
calls a few players something else: M.Brown in the text is Hollywood Brown.

`hike2vec/parse.py` now handles all five. Nine touchdown passes since 2013 are still missing a passer. Since 2014, 98
percent of receivers' seasons match the box score within one target, up from 67 percent. The average quarterback season
moved by 0.03 wins. The biggest drop was Jameis Winston's 2019, which lost 0.4 wins. Seven of that year's
interceptions went back for touchdowns, and none had counted. The next-season test above came out about the same.

## Passes broken up

Until December 29, almost no breakups counted. The text puts the defender after the receiver ("pass incomplete short
right to L.Burden (C.Benford)"), and the parser stopped at the period in "L.Burden". It credited 62 breakups in 2024.
Now it's 1,915. Breakups and interceptions from the text add up to 96 to 100 percent of the box score's passes
defended in every season since 2013.

Sacks had two smaller gaps. When two players split one, the text says "sack split by A.Booker and J.Sanborn." The parser
only read the second name and gave that player all of it. That happened about 130 times a season. It also missed about
25 sacks a season, mostly ones out of bounds or in the end zone.

A breakup gives the defender half of the play. The whole defense used to split that by snaps. The average regular
defensive back's season (500 or more snaps) moved by 0.01 wins. Cameron Wake's 2013 moved the most, from +0.14 to +0.28,
because two of his sacks were missing. Among defensive backs, it was Stephon Gilmore's 2022, from -0.01 to +0.11.

The next-season test went from 4.61 percent to 4.65, which is too small to mean much. If a source changes its wording
again, `check_text` in `hike2vec/wpa.py` prints a warning when the text names under 70 percent of the box score's sacks or
passes defended.

## Scores on the wrong play

What a play is worth depends on the score before and after it, and the feed's running score is often a little off. Of the
17,700 or so touchdowns since 2013, about 300 had their points on another play, nearly half of them in 2013. Most were
posted a play or two early. The play before the touchdown got the credit, and the touchdown itself counted as a small
loss. Sixteen games also had the wrong score for ten or more plays, because one low reading wiped out the points before
it. And about 50 scores were listed ahead of the plays that led to them.

`hike2vec/epa.py` now keeps the readings that never go down and trusts the ones on scoring plays most. Points left on
any other play move to the scoring play they fit. `fix_order` in `hike2vec/parse.py` puts the early rows back in order.
Every touchdown by an offense since 2013 is now on its own play. The live game page does the same cleanup in
`docs/assets/js/live.js`.

The average quarterback season moved by 0.015 wins, and by 0.06 in 2013. Matthew Stafford's 2013 lost the most, 0.4
wins. The scores feed the expected points and win probability models too, so both were refit. That moved seasons by
about 0.02 more.

## What it can't do

It can't always tell a player from his team. A player's rate correlates with his credit per
play the next season at 0.35 on offense and 0.25 on defense (300 or more average plays in both seasons). For players
who changed teams, it's 0.12 on defense and 0.03 on offense. Some of an offensive player's number belongs to the offense
he's in, and no split of the credit fixes that with the data that's public.

Linemen show it most. Snap counts say who played in a game, not on which play, and starting lines play nearly every
snap together. Sacks and penalties separate them a little, but a line's numbers still mostly move as a group.

Field goals barely repeat from year to year (0.03 per attempt, weighted by what was riding on them), and neither do
returns. Those players' numbers stay near zero on purpose.

Play-by-play participation data would say who was on the field for each play. It's only released after the season, so
the site can't use it.

## Leaders

This is from 13 finished seasons plus 2026 through December 21 (Week 15), playoffs included. The three defense rows were
redone on December 29, on the same games.

| Position | Since 2013 | This season |
|---|---|---|
| Quarterback | Patrick Mahomes +15.9, Josh Allen +10.6, Tom Brady +10.5 | Josh Allen +1.41, Brock Purdy +1.33, Caleb Williams +0.92 |
| Running back | Christian McCaffrey +1.6, Kyle Juszczyk +1.2, Kareem Hunt +1.0 | Chuba Hubbard +0.43, Jahmyr Gibbs +0.40, Christian McCaffrey +0.37 |
| Receiver | Tyreek Hill +2.4, Julian Edelman +1.7, A.J. Brown +1.6 | Tee Higgins +0.28, Rome Odunze +0.28, Jaxon Smith-Njigba +0.25 |
| Tight end | Travis Kelce +3.8, Rob Gronkowski +2.2, George Kittle +1.5 | Sam LaPorta +0.24, Brock Bowers +0.20 |
| Offensive line | Joe Thuney +1.2, Creed Humphrey +0.7, Andrew Wylie +0.7 | Connor McGovern +0.12, O'Cyrus Torrence +0.12, Tate Ratledge +0.11 |
| Defensive line | Aaron Donald +2.1, Danielle Hunter +1.7, Myles Garrett +1.5 | Jalen Redmond +0.25, David Bailey +0.19 |
| Linebacker | T.J. Watt +2.7, Khalil Mack +1.4, Von Miller +1.2 | Carson Schwesinger +0.22, Dallas Turner +0.21, T.J. Watt +0.19 |
| Defensive back | Harrison Smith +1.3, Marcus Peters +1.0, Aqib Talib +1.0 | Byron Murphy +0.26, Jamel Dean +0.22 |
| Kicker | Justin Tucker +1.0, Chris Boswell +0.9 | Evan McPherson +0.14, Will Reichard +0.14 |

The best season is Mahomes in 2022: +3.27 wins with the playoffs, and +2.53 without them. The totals are much smaller
than qbWPA's were. A pass used to count in full for both the passer and the receiver, zero wasn't average, and nothing
was pulled toward average.

## How to run it

Pull the cached data first (`scripts/s3_data.sh pull nfl`). `python research/wpa/build.py /tmp/wpa` scores every
season three ways in about four minutes, and `python research/wpa/report.py /tmp/wpa` prints the tests and
writes the numbers on the model card. For the lineman tables, run `build.py /tmp/wpa site shared swapped` and then
`python research/wpa/linemen.py /tmp/wpa`. Set `OMP_NUM_THREADS=1` if `build.py` hangs. `python research/wpa/shares.py` tests the quarterback's shares. The pipeline
keeps past seasons in `history/nfl/wpa.parquet` and only scores the current one. It redoes the past when the win
probability model is refit, or when the rules in `wpa.py` or the play parser change.
