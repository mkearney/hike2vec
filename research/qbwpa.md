# Quarterback win probability added (qbWPA)

Written 2026-12-21. `hike2vec/qbwpa.py` gives the quarterback credit or blame for each play he controls, measured as
the change in his team's chance to win. The scripts behind the numbers here are in `research/qbwpa/`.

## How a play is scored

Every play with a down moves the offense's win probability. The change is its win probability before the next snap
minus its win probability before this one. If the other team has the ball next, its number is flipped to the
offense's side. After a game's last play, the "after" number is the result: 1 for a win, 0 for a loss, and 0.5 for a
tie. Kickoffs and extra points have no down, so a touchdown's change includes the try and the kickoff after it.

The quarterback gets a share of that change, set by the type of play. His qbWPA on the play is the share times the
change. All the shares live in `qbwpa.WEIGHTS`, and `qbwpa.plays(P, G, weights={"sack": 1.0})` overrides any of them.

| Play | Share | Average change (points) |
|---|---|---|
| Pass: complete, incomplete, intercepted, or intentional grounding | 1.0 | +0.22 |
| Scramble, including scramble fumbles | 1.0 | +0.86 |
| Designed quarterback run | 1.0 | +0.33 |
| Fumbled snap | 1.0 | -4.9 |
| Sack | 0.75 | -3.1 |
| Sack fumble the defense recovers | 0.75 | -9.5 |
| Defensive foul that wipes out his dropback or run | 1.0 | +2.6 |
| His own foul that wipes out the play | 1.0 | -2.7 |
| A teammate's foul that wipes out the play | 0 | -2.0 |
| Offsetting fouls, dead-ball fouls before the snap | 0 | |
| Handoffs, kneels, spikes, the last snap before halftime | 0 | |

A point here is one percentage point of win probability. A quarterback's total adds up his plays with a share above
zero, and his rate divides that total by the number of those plays.

Three choices go past the original plan. The first is a teammate's foul. A hold that wipes out a completion is the
lineman's fault, so it counts zero, the same as the dead-ball fouls. The second is the last snap before halftime. Win
probability drops about 1.3 points across the break for reasons that have nothing to do with the play, so that snap
counts zero (the per-snap chart drops it too). The third is a declined penalty, which leaves the play as it was. So
does a penalty tacked on after a play that stands.

## The sack share

Sacks get 0.75 because sack rate follows the quarterback more than the line. Fifty-eight quarterbacks changed teams
between seasons with 200 or more dropbacks in each. Their sack rate with the new team correlated 0.40 with their own
rate the year before. It correlated 0.07 with the new team's rate the year before.

The share barely moves the rankings. Going from 0.5 to 1.0 leaves the order of quarterback seasons with 300 or more
plays nearly the same (rank correlation 0.98).

## The pregame forecast

Win probability before the first snap starts from a pregame forecast. That matters more than it seems. A team's
changes over a game add up to its result minus its chance at kickoff. Grade a 10-point favorite from 50 percent, and
its quarterback gets credit for being on the better team. Rerunning 2012 to 2014 with every forecast set to a pick'em
moved quarterback-season rates a lot (correlation 0.90 with the real ones).

So `qbwpa.pregame_margins` uses the season-ahead backtest's blend where it exists (2012 through last season) and the
stored pre-kickoff forecast this season. Where neither exists, it falls back to the closing line, which covers
2009 to 2011 through the cached nflverse schedule. The blend and the line agree closely (correlation 0.92).

## Reading the numbers

Win probability runs from 0 to 1, so +0.15 means the quarterback added 15 percentage points of one win.
`qbwpa.summarize` reports each total and rate both ways: raw, and times 100 as points.

Zero isn't average. The average qualifying play is worth +0.14 points, so a quarterback with 500 plays at the league
rate totals about +70.

A rate repeats moderately. Split each quarterback's games in half at random, and the two halves' rates correlate 0.57
(68 quarterbacks with 60 or more games). One season to the next it's 0.25, across 394 pairs of seasons with 300 or
more plays each.

There are three known gaps. The first is that a play moves win probability less when the game is lopsided. With the
offense at 40 to 60 percent, a qualifying play moves it 4.5 points on average. At 90 percent or more, it moves it 0.7
points. Quarterbacks whose teams win big get less per play. The second is that a receiver's lost fumble after a catch
counts against the quarterback in full. That happens about 70 times a season and costs 8.5 points each. The third is
that the win probability model was fit on the seasons it grades, the way most public WPA is.

## 2026 through December 20

| Quarterback | Team | Plays | qbWPA (points) | Per play |
|---|---|---|---|---|
| Josh Allen | BUF | 549 | +287 | +0.52 |
| Brock Purdy | SF | 464 | +241 | +0.52 |
| Caleb Williams | CHI | 427 | +239 | +0.56 |
| Kirk Cousins | MIN | 605 | +229 | +0.38 |
| Joe Burrow | CIN | 593 | +220 | +0.37 |
| Baker Mayfield | TB | 406 | -93 | -0.23 |
| Jacoby Brissett | BAL | 562 | -99 | -0.18 |
| Daniel Jones | IND | 412 | -107 | -0.26 |

Since 2009, among quarterbacks with 3,000 or more plays, Joe Burrow and Patrick Mahomes lead at +0.41 per play. Derek
Carr is next at +0.35. Blake Bortles is last at -0.06.

## How to run it

Pull the cached data first (`scripts/s3_data.sh pull nfl`). Then `python research/qbwpa/build.py /tmp/qbwpa` scores
every play since 2009, which takes about 15 seconds. After that, `python research/qbwpa/report.py /tmp/qbwpa OUT`
writes this season's table, the career table, and this season's games as CSV files and prints the checks above.
