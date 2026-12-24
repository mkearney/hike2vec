# Quarterback win probability added (qbWPA)

Replaced on 2026-12-22 by one WPA for every player (`research/wpa.md`). The code and scripts this describes were
removed then. They're in the git history at commit f009a6f.

Written 2026-12-21. `hike2vec/qbwpa.py` gives the quarterback credit or blame for each play he controls, measured as
the change in his team's chance to win. The scripts behind the numbers here are in `research/qbwpa/`.

## How a play is scored

Every play with a down moves the offense's win probability. The change is its win probability right after the play
minus its win probability before it. "Right after" is usually the next snap, flipped to the offense's side if the other
team has the ball. After a game's last play, it's the result: 1 for a win, 0 for a loss, and 0.5 for a tie.

The quarterback gets a share of that change, set by the type of play. His qbWPA on the play is the share times the
change. All the shares live in `qbwpa.WEIGHTS`, and `qbwpa.plays(P, G, weights={"sack": 1.0})` overrides any of them.

| Play | Share | Average change (points) |
|---|---|---|
| Pass: complete, incomplete, intercepted, or intentional grounding | 1.0 | +0.24 |
| Scramble, including scramble fumbles | 1.0 | +0.87 |
| Designed quarterback run | 1.0 | +0.25 |
| Fumbled snap | 1.0 | -5.0 |
| Sack | 0.75 | -3.1 |
| Sack fumble the defense recovers | 0.75 | -9.5 |
| Pass interference or roughing the passer that wipes out his dropback or run | 1.0 | +3.5 |
| Any other defensive foul that wipes it out (holding, offside, illegal contact) | 1.0 | +1.9 |
| His own foul that wipes out the play | 1.0 | -2.7 |
| A teammate's foul that wipes out the play, offsetting fouls | 0 | |
| Dead-ball fouls before the snap | 0 | |
| Handoffs, kneels, spikes | 0 | |

A point here is one percentage point of win probability. A quarterback's total adds up his plays with a share above
zero, and his rate divides that total by the number of those plays. A teammate's foul counts zero because a hold that
wipes out a completion is the lineman's fault. A declined penalty leaves the play as it was, and so does a penalty
tacked on after a play that stands.

## Keeping other events out of the play

The next snap can carry things the quarterback didn't do. The module removes five of them.

The first is what follows a score. After a touchdown, the next snap comes after the try and the kickoff, so a long
return, an onside recovery, or a missed extra point would land on the touchdown pass. Instead, the change ends at the
receiving team's first down at the season's average kickoff spot, with a kicked extra point counted as good. The same
goes for a pick six or a safety (the free kick after a safety has its own average spot). About 37,000 plays are
measured this way.

The second is timeouts called after the whistle. The after number uses each team's timeouts as they stood before the
play. The third is a break. The last snap before halftime (about -2 points on average for reasons unrelated to the
play) and the last snap of regulation before overtime (where the coin toss decides who gets the ball) count zero. The
fourth is a gap in the data: 143 plays have an ungraded play behind them, often a scoring summary in older seasons
with no field position, so they count zero too.

The fifth is the coach's call on 4th down. The model's chance before a 4th down is an average over what teams usually
do there, which is mostly punting or kicking. Measured from it, a 4th-and-1 conversion credited the quarterback with
the coach's choice to go (+0.7 points on average), and a 4th-and-8 attempt blamed him for a choice that usually costs
about a point. So a quarterback's 4th-down play is measured from the chance of going for it instead: the league's
conversion rate from that distance times the chance with a first down at the sticks, plus the rest times the chance
after a turnover on downs at the spot.

None of this moved the rankings much. Across 91 careers with 1,000 or more plays, the rates before and after correlate
0.995. Holding the clock still for every play (so time running off counts for nothing) changed them even less
(correlation 0.994), so the module keeps the real clock.

## The sack share

Sacks get 0.75 because sack rate follows the quarterback more than the line. Fifty-eight quarterbacks changed teams
between seasons with 200 or more dropbacks in each. Their sack rate with the new team correlated 0.40 with their own
rate the year before. It correlated 0.07 with the new team's rate the year before.

The share barely moves the rankings. Going from 0.5 to 1.0 leaves the order of quarterback seasons with 300 or more
plays nearly the same (rank correlation 0.98).

## Defensive fouls

Defensive fouls that wipe out a dropback or quarterback run are 3 percent of qualifying plays but about half of all
net credit: 32 percent from pass interference and roughing the passer, and 20 percent from the rest. The rest are
usually away from the throw or before it, so `WEIGHTS["def_penalty_other"]` can drop them. Doing that lowers every
quarterback by about the same amount. This season's order stays nearly the same (rank correlation 0.99).

## The pregame forecast

Win probability before the first snap starts from a pregame forecast. That matters more than it seems. A team's
changes over a game add up to its result minus its chance at kickoff. Grade a 10-point favorite from 50 percent, and
its quarterback gets credit for being on the better team. Rerunning 2012 to 2014 with every forecast set to a pick'em
moved quarterback-season rates a lot (correlation 0.90 with the real ones).

So `qbwpa.pregame_margins` uses the season-ahead backtest's blend where it exists (2012 through last season) and the
stored pre-kickoff forecast this season. Where neither exists, it falls back to the closing line, which covers
2009 to 2011 through the cached nflverse schedule. The blend and the line agree closely (correlation 0.92).

The forecast has one part that doesn't belong, though: the starting quarterbacks. The game model adds about 12 points
of spread for each 1.0 of rating gap between the two starters (`d_qb_val`), plus about 14 for each starter's gap to
his team's usual one (`d_qb_delta`). The win probability model never sees who's playing quarterback, but it sees that
forecast. So a quarterback was graded against an expectation that already counted his own rating, and a highly rated
one was charged for it. `qbwpa.qb_term` is that part of each forecast, using the live linear model's weights for every
season. The pipeline and `build.py` subtract it, which leaves team strength in and puts the same quarterback on both
sides.

Rerun since 2009 both ways (December 21, 2026), most quarterbacks barely moved. Quarterback-season rates with 300 or
more plays correlate 0.98, and careers with 3,000 or more correlate 0.99. The charge grew with a quarterback's own
rating (correlation 0.59 across seasons). Patrick Mahomes had been losing about 0.11 points per play and Peyton Manning
0.08. Within a career, each 0.1 rise in rating added about 0.03 points per play to the charge, so a quarterback who
improved was graded against a rising bar. Josh Allen got a small credit in 2018, when he was rated below average, and
was charged about 0.1 in 2025 and 2026. Team strength stays in: also dropping it (a pick'em start) moves career ranks
a lot (rank correlation 0.83), which would credit quarterbacks for their defenses and rosters.

## Reading the numbers

Win probability runs from 0 to 1, so +0.15 means the quarterback added 15 percentage points of one win.
`qbwpa.summarize` reports each total and rate both ways: raw, and times 100 as points.

Zero isn't average. The average qualifying play is worth +0.16 points, so a quarterback with 500 plays at the league
rate totals about +80.

A rate needs a lot of plays. Split a quarterback's games within one season in half at random, and the two halves'
rates correlate only 0.23 (about 280 plays a half, seasons with 400 or more plays). At that rate it takes about 1,000
plays before a rate is half signal, and a full season of about 600 plays is a bit under 40 percent signal. A few big
plays late in close games decide most of a small sample. So `summarize` also gives `per_play_steady`, which adds
1,000 plays at the league rate before dividing (`qbwpa.K_STEADY`). Before the forecast dropped the quarterbacks'
ratings (below), the halves correlated 0.16 and the padding was 1,700 plays. Over whole careers it's steadier: split each
quarterback's games in half at random, and the halves correlate 0.57 (68 quarterbacks with 60 or more games).

There are three other gaps. A play moves win probability less when the game is lopsided, so quarterbacks whose teams
win big get less per play. A receiver's lost fumble after a catch counts against the quarterback in full (about 70 a
season, about 8.5 points each). And the win probability model was fit on the seasons it grades, the way most public
WPA is.

## 2026 through December 20

This table and the career leaders below came from the full forecast, before the quarterback part was taken out.

| Quarterback | Team | Plays | qbWPA (points) | Per play | Steady per play |
|---|---|---|---|---|---|
| Josh Allen | BUF | 549 | +287 | +0.52 | +0.25 |
| Brock Purdy | SF | 464 | +250 | +0.54 | +0.24 |
| Kirk Cousins | MIN | 604 | +238 | +0.39 | +0.22 |
| Joe Burrow | CIN | 593 | +215 | +0.36 | +0.21 |
| Caleb Williams | CHI | 427 | +211 | +0.50 | +0.23 |
| Joe Milton III | PHI | 205 | -82 | -0.40 | +0.10 |
| Daniel Jones | IND | 412 | -103 | -0.25 | +0.08 |
| Jacoby Brissett | BAL | 562 | -116 | -0.21 | +0.07 |

Drew Lock's 105 plays average +0.92, the best raw rate this season, but four touchdowns make up most of his total.
His steady rate is +0.20, near the middle.

Since 2009, among quarterbacks with 3,000 or more plays, Joe Burrow and Patrick Mahomes lead at +0.41 per play. Derek
Carr is next at +0.37. Blake Bortles is last at -0.04. With the quarterback part out, Mahomes leads at +0.51 and
Burrow is next at +0.49.

## How to run it

Pull the cached data first (`scripts/s3_data.sh pull nfl`). Then `python research/qbwpa/build.py /tmp/qbwpa` scores
every play since 2009, which takes about 25 seconds. After that, `python research/qbwpa/report.py /tmp/qbwpa OUT`
writes this season's table, the career table, and this season's games as CSV files and prints the checks above.
