# Defense: player values, and whether they help forecasts

Written 2026-12-01. Two questions. Can the game models use individual defenders? And can the site rate defenders
by something better than box-score counts?

The game-model numbers come from scratch rebuilds of each league's inputs from the ESPN cache, then the season-ahead
backtest (2012 to 2025) run the way `model.backtest` runs it, linear model only. The NFL rebuild matches the published
linear model exactly (0.6177 log loss). The college rebuild comes out at 0.4981, a bit off the published 0.4975, so
college changes are measured against the rebuild. Negative is better.

## The game models

Defense enters the models only through team ratings: adjusted points and EPA per play allowed, combined with offense
into one net number. Individual defenders don't appear anywhere.

### NFL

| Change | vs now | 95% CI | Seasons better |
|---|---|---|---|
| Offense and defense ratings as separate inputs | +0.0007 | −0.0011 to +0.0023 | 5 of 14 |
| Defenders who sat out, by snap share (hindsight, 2013 on) | −0.0012 | −0.0029 to +0.0004 | 9 of 14 |
| Same, from the box score, weighted to sacks, TFL, hits, PD, INT | −0.0015 | −0.0027 to −0.0003 | 8 of 14 |
| Same, snaps by group (DL, LB, DB) | −0.0001 | −0.0023 to +0.0019 | 8 of 14 |
| Defenders listed Out or Doubtful on the final injury report | −0.0001 | −0.0010 to +0.0007 | 7 of 14 |
| Injury report, or missed the team's previous game | −0.0001 | −0.0010 to +0.0007 | 8 of 14 |
| Missed the team's previous game alone | +0.0002 | −0.0005 to +0.0009 | 7 of 14 |
| Share of last season's defensive production that returned | +0.0009 | +0.0002 to +0.0015 | 5 of 14 |

Splitting offense from defense makes things worse. Defense is less stable from year to year (r = 0.23 for adjusted
points allowed, 0.35 for points scored), but the net rating already absorbs that.

"Sat out" means a defender who played in the team's recent games, weighted by that defender's snap share with a four-week
half-life (the ratings' own), and didn't play in this one. Snap counts and injury reports come from nflverse, matched
to ESPN games through nflverse's games file. In hindsight, a missing full-time defender costs about 1.0 point
(standard error 0.2). The closing line moves about 0.25 points beyond the model for the same absences, so the market
sees some of it coming. A third of the hindsight gain is teams resting starters in the last regular-season week.

The rest doesn't survive having to guess before kickoff. The final injury report covers Out and Doubtful listings, but
not injured reserve, and its listings correlate only 0.54 with who actually sits. Adding last week's absences brings
that to 0.67 and still gains nothing.

### College

| Change | vs now | 95% CI | Seasons better |
|---|---|---|---|
| Offense and defense ratings as separate inputs | 0.0000 | −0.0004 to +0.0004 | 9 of 14 |
| Returning share of last season's defensive production (hindsight roster) | −0.0024 | −0.0033 to −0.0015 | 12 of 14 |
| Same, plus incoming transfers | −0.0032 | −0.0041 to −0.0023 | 12 of 14 |
| Same feature, shuffled within each season (placebo) | +0.0001 | | |
| Only departures known before the season (drafted, or a fourth season played) | −0.0002 | −0.0006 to +0.0003 | 8 of 14 |

Production is tackles, plus tackles for loss, sacks, breakups, interceptions, and forced fumbles at higher weights,
from ESPN's season stat pages (`history/cfb/defense/`). A player counts as back if the player records a defensive stat for the
same team the next season. That's hindsight, so only team-seasons with at least 25 listed defenders both years count.
Some lists hold one to five players, which would fake a low returning share.

The gain is real but can't be claimed yet. It's largest in 2020 (opt-outs) and 2023 to 2025 (the transfer portal),
about −0.0047 a season from 2021 on against −0.0023 before. Opt-outs and transfers are mostly known by August, so a
real preseason roster should recover much of it. The only honest version buildable from what's stored, departures
known from the draft and from players who've used four seasons, gets −0.0002.

ESPN's core API has season-level college rosters back to 2014, but they keep players who already left: they say 93
percent of last year's production returns every season (the stats proxy says 54). They aren't usable. So the daily run
now stores every team's roster as ESPN lists it (`history/<league>/rosters/<season>.parquet`, first and last day each
player was seen), and the August rosters will be in it from 2027. A season or two of those is enough for a fair test.
The same change lifted a cap: ESPN's roster endpoint returns 100 players unless asked for more, and most college
rosters run 110 to 130.

## Defender values

ESPN's NFL play text names who made each play. A sample:

    (Shotgun) C.Williams sacked at MIN 38 for -9 yards (J.Greenard). FUMBLES (J.Greenard) [J.Greenard], RECOVERED by MIN-B.Cashman
    S.Darnold pass incomplete deep left to J.Addison [D.Walker].
    J.Flacco pass deep right intended for M.Crabtree INTERCEPTED by J.Bates at BLT 37.

Parentheses after the result hold tacklers, or sackers on a sack. Brackets hold QB hits. `defenders.py` reads them and
matches the names to box-score names, that game's first. Teammates can share an initial and a last name. The gamebook
then gives one the bare initial and the other a longer one: "C.Heyward" and "Co.Heyward" for Cameron and Connor,
"Q.Williams" and "Qu.Williams" for Quinnen and Quincy. A longer form that fits only one player settles the bare one in
that game. When both forms still fit both players, as "Qu" does, the team-season's box scores decide, and only when
one mapping clearly fits them better. Otherwise the name is left uncredited rather than guessed.

Before 2026-12-04 every such name went uncredited. In 2022 and 2023 that cost 16 player-seasons more than a point of
credited EPA each. Quinnen Williams's 12-sack 2022 season ranked 513th of 655 regulars, and it ranks 25th with the fix.
Cam Heyward's 2022 went from 591st to 37th. Chris Jones lost 4 of 11 sacks in 2023 to Cam Jones. The table below
predates the fix. Pass breakups were recounted on 2026-12-29 (below). Against the box score, NFL 2008 to 2025:

| Credit | Box score total | From the text | Ratio | r by player-season |
|---|---|---|---|---|
| Sacks | 22,368 | 21,310 | 0.95 | 0.98 |
| Interceptions | 8,228 | 7,699 | 0.94 | 0.98 |
| Tackles | 593,809 | 520,835 | 0.88 | 0.98 |
| QB hits | 45,024 | 26,401 | 0.59 | 0.88 |
| Pass breakups | 35,830 | 33,924 | 0.95 | 0.96 |

The box score counts tackles on kicks, which the text read here doesn't. Its passes defended include interceptions, so
those are taken out of the breakups row.

Until 2026-12-29 the text looked like it named only 3 percent of breakups. The parser stopped at the period in the
receiver's name ("to L.Burden (C.Benford)"), so it missed the rest. It also missed sacks out of bounds and in the end
zone. And when two players split a sack ("sack split by A.Booker and J.Sanborn"), only the second one counted, for all
of it. That's about 130 sacks a season. Fixing it moves a typical defender's value by 0.01 points a game, and by 0.23
at most. Player Value still takes breakups from the box score, each worth the average incompletion that season. WPA
needs to know which play it was, so it uses the text (`research/wpa.md`).

A play is worth what this offense usually gets on that kind of play (the league's average EPA for a dropback or a
designed run that season, plus the offense's adjusted EPA per play) minus what it got. When the defense won the play,
that value is split among the defenders named: sackers, interceptors, forced fumbles, QB hits at half weight, and
tacklers. Tackles count only on plays that failed or lost yards. Value is credited EPA per game, shrunk toward a
below-average regular (25th percentile of players with eight or more games, six games of prior weight). Impact is
points per game above a replacement-level player in the same group: line, linebackers, or backs.

### Does it measure defense?

The test: for every team-season, sum last season's values (from whatever team each player was on) over the players
who play for the team this season, weighted by games played. Then ask how much that sum adds to last season's team
defense in explaining this season's team defense. Players with no history get a below-average regular's value.
NFL 2010 to 2025, 512 team-seasons. Last season's adjusted defensive EPA alone explains 7.5 percent of this season's;
points allowed, 4.0.

| Rating | Added R², defensive EPA | Added R², points allowed | Year-to-year r |
|---|---|---|---|
| EPA credit, tackles at a quarter share (shipped) | 0.052 | 0.055 | 0.49 |
| EPA credit, full tackle credit | 0.043 | 0.036 | 0.52 |
| EPA credit, no tackle credit | 0.051 | 0.061 | 0.47 |
| Box composite (tackles + 2 TFL + 4 sacks + 2 hits + 3 PD + 5 INT) | 0.043 | 0.028 | 0.64 |
| Same, without tackles | 0.041 | 0.035 | |
| Sacks | 0.035 | 0.040 | 0.72 |
| Tackles | 0.021 | 0.008 | 0.76 |

The EPA rating carries about half again as much signal about team defense as the box-score counts. Tackles are the
weakest piece: they're the most stable number and the least informative one, because they mostly measure who lines
up where the ball goes. Discounting them to 0.1 to 0.3 of their share all score about the same (0.054 to 0.056), and
0.25 was chosen on these same seasons. Judging each play against its own opponent instead of the league average
changes nothing in the NFL (0.0532 against 0.0531). It's there for college.

What it can't see: coverage, blocking, and gap discipline. A cornerback nobody throws at makes few plays. So does a
nose tackle who eats double teams. Both rank lower than they should.

### College

| Seasons | Games whose text names tacklers | Notes |
|---|---|---|
| 2008 to 2013 | about 60 percent | "tackled by X and Y" |
| 2014 to 2024 | none | summary text: "run for 3 yds to the Wisc 42" |
| 2025 | 45 percent | stats-crew style returns |
| 2026 | all | "(#36 T.Durojaiye; #7 M.Bailey)", "QB hurried by", "broken up by" |

So college values start in 2025, and a game counts for a player only if its text names at least ten of that player's defense's
tacklers. There's no college validation beyond the NFL one, since two seasons can't support it. Small-school players
don't take over the top of the list: FCS players are 34 percent of the 2026 top 50 and 47 percent of all regulars.

## Reproducing

The scripts are in `research/defense/` and take their inputs as arguments.

1. `python -m hike2vec daily` for each league, to fill the ESPN cache.
2. `HIKE2VEC_LEAGUE=nfl python research/defense/build.py nfl_base.pkl` (and `cfb`) rebuilds the game-model inputs.
3. Download nflverse's `games.csv`, `players.csv`, `injuries_<year>.parquet` (2009 to 2025), and
   `snap_counts_<year>.parquet` (2013 to 2025) into one folder.
4. `python research/defense/defx_nfl.py nfl_base.pkl <nflverse folder>` and `defx_nfl2.py` (same arguments) run the
   NFL game-model tests; `defx_cfb.py cfb_base.pkl` and `defx_cfb2.py` the college ones.
5. `HIKE2VEC_LEAGUE=nfl python research/defense/dplays.py nfl_plays.pkl` saves plays with EPA. Then
   `python research/defense/validate.py nfl_plays.pkl nfl_credits.parquet nfl_base.pkl` runs the team-defense test
   (the credits file is built on the first run), and `dgrid.py` (same arguments) the tackle weights.
