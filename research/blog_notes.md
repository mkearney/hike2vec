# Blog post research notes

Written 2026-12-04. These are notes, not drafts. The site's own numbers come from the published season-ahead backtest
(`artifacts/nfl/backtest.pkl`, 2012 to 2025) and the live site data. The outside numbers come from nflverse
play-by-play, snap counts, injury reports, and FTN charting, joined to the backtest through ESPN game ids. NFL only.
College has no snap counts, so none of this was tried there.

A "full-time starter missing" means a player who'd played in the team's recent games (weighted by snap share, with a
four-week half-life, the ratings' own) and played zero snaps in this one. It uses who actually played, so it's
hindsight. The final regular-season week is dropped where noted, since teams rest starters then. Log loss changes
are leave-one-season-out, and negative is better. For scale, the site's linear model gained 0.0005 from blending in
Total QBR, and the defense tests in `research/defense.md` topped out at −0.0015.

The scratch scripts are in the session scratchpad (`build.py`, `st.py`, `absent.py`, `ol.py`, `ol2.py`, `dbl.py`,
`cases.py`). Nothing was committed.

## 1. How much does a degraded offensive line hurt?

### How the site handles it now

Linemen have no ratings. The line shows up in two places. Team offense ratings absorb it, since EPA per play falls
when the line is bad. The quarterback's value also absorbs part of it, because sacks count as the QB's dropbacks.
`research/quarterbacks.md` already tested counting sacks at half weight: −0.0001, nothing.

### What a missing lineman does to an offense

Lineman absences are common. The average team-game is missing 0.84 full-time line starters, and 18 percent of
team-games are missing two or more. Within the same team-season, each missing starter costs:

| Per full-time line starter missing | Change | Typical game |
|---|---|---|
| Pass EPA per dropback | −0.015 (se 0.006) | +0.049 |
| Sack rate | +0.2 points (se 0.1) | 6.3 percent |
| Run EPA per carry | +0.001 (se 0.004) | −0.023 |
| Points scored | −0.5 (se 0.2) | 23.0 |

It hits the passing game and leaves the running game alone. By count:

| Starters out | Team-games | Sack rate | Pass EPA per dropback | Points |
|---|---|---|---|---|
| 0 | 2,424 | 6.1 | +0.074 | 23.8 |
| 1 | 2,905 | 6.2 | +0.048 | 22.9 |
| 2 | 990 | 6.8 | +0.008 | 21.7 |
| 3 | 152 | 7.6 | −0.043 | 19.0 |
| 4 or 5 | 24 | 9.0 | −0.115 | 15.7 |

Three or four backups turn an average passing game into a bad one.

### Does the forecast miss it?

Yes, in hindsight. All position groups together, 2013 to 2025 backtest games with a closing line, final week dropped
(2,475 games). Points per full-time starter missing:

| Group | Site's forecast misses by | Line moves by | Line still misses by |
|---|---|---|---|
| Offensive line | 0.82 (se 0.21) | 0.31 (0.08) | 0.59 (0.21) |
| Wide receiver | 1.32 (0.54) | 0.48 (0.10) | 1.01 (0.56) |
| Cornerback | 1.17 (0.49) | 0.20 (0.10) | 1.05 (0.46) |
| Safety | 0.72 (0.52) | 0.21 (0.12) | 0.60 (0.52) |
| Running back | 0.95 (0.78) | 0.77 (0.25) | 0.22 (0.77) |
| Edge (DE) | 0.67 (0.67) | 0.57 (0.14) | 0.21 (0.75) |
| Interior DL | −0.56 (0.62) | 0.36 (0.21) | −0.89 (0.65) |
| Linebacker | 0.29 (0.43) | 0.24 (0.06) | 0.10 (0.41) |

The line is the best-measured group because it's the most common absence. A model fed only line absences, in
hindsight, gains −0.0014 in log loss. That's the biggest single group, and every group together only gets −0.0015.

There's a possible hook in the market column. Bettors move the line 0.8 points for a missing running back and 0.3 for
a missing lineman. What happens afterward runs the other way. Treat it as a lead: the standard errors on running backs
and edge rushers are wide, and eight groups means one will look interesting by chance.

### The catch: you can't see it coming

The pregame version gains nothing, same as the defender tests. The final injury report (Out or Doubtful) correlates
0.52 with which linemen sit. Adding "missed last week" gets it to 0.68.

| OL absence measure | Site misses by | Line moves by | Log loss | Seasons better |
|---|---|---|---|---|
| Who actually sat (hindsight) | 1.29 (0.28) | 0.39 | −0.0015 | 7 of 11 |
| Injury report, Out or Doubtful | 0.24 (0.34) | 0.29 | +0.0002 | 5 of 11 |
| Injury report or missed last game | 0.47 (0.23) | 0.33 | −0.0001 | 6 of 11 |

The market prices what the injury report says, about 0.3 points a lineman, and then the report turns out to be half
right. Part of the hindsight gap may also be lost seasons: teams that are out of it put banged-up linemen on IR.

### Examples

Super Bowl LV (2020 season). The Chiefs were missing both starting tackles: Eric Fisher tore his Achilles in the AFC
title game, and Mitchell Schwartz had been out since Week 6. By snap counts they were down 2.4 full-time linemen, with
Mike Remmers and Andrew Wylie at tackle. The site's backtest had Kansas City by 0.7 and the line had them by 3. Tampa
Bay won by 22. Mahomes was pressured a Super Bowl-record 29 times.

The counterexample is two years later. The Bengals went to Buffalo for the divisional round in January 2023 without
Jonah Williams, Alex Cappa, and La'el Collins (2.9 full-time starters by snaps). Jackson Carman, Max Scharping, and
Hakeem Adeniji filled in. The line had Buffalo by 6 and the site had Buffalo by 4.8. Cincinnati won 27-10. A week
later, still without them, they lost at Kansas City by 3 (line KC by 1.5, site KC by 4.2). The averages are real, but a
single game can go anywhere.

### Sacks follow the quarterback more than the line

For 52 quarterbacks who changed teams (200+ dropbacks both years), this year's sack rate correlates 0.28 with his own
sack rate last year and 0.11 with his new team's. With both in a regression: 0.31 (se 0.14) for the quarterback, 0.22
(0.17) for the team. Small sample, but it lines up with older public work.

The examples are easy to remember. Tom Brady took sacks on 3.3 percent of dropbacks in his first Tampa season, the
same as his New England years. Peyton Manning was at 2.7 to 3.5 in Denver. Russell Wilson ran 7 to 11 percent in
Seattle, Denver, and Pittsburgh. Justin Fields was at 14.6 in Chicago (2022), 9.0 in Pittsburgh, and 11.6 with the
Jets. Deshaun Watson was high in Houston and higher in Cleveland.

The big counterexample is Caleb Williams. In 2024 he was sacked 68 times (10.7 percent) with −0.055 EPA per dropback.
In 2025, with a rebuilt interior line and a new coach, it was 24 sacks (4.0 percent) and +0.060. Sam Darnold went from
8.1 percent in Minnesota to 5.4 in Seattle. Coaching, line, and quarterback all moved at once in both cases, so they
can't be separated.

FTN charting has a "QB-fault sack" flag, but it doesn't hold still: 60 percent of sacks were the quarterback's fault
in 2022 and 18 percent in 2026. Don't lean on it.

### Possible angle

The line matters about as much as people think in a given game, and the betting market underrates it. But nobody,
the market included, knows well enough before kickoff which linemen will actually play. The site's design (no
lineman ratings; sacks charged to the QB) gives up nothing measurable.

## 2. How much does bad special teams hurt?

### How the site handles it now

The points ratings include special teams, since a punt return touchdown is still seven points. The EPA ratings don't:
`offense_plays` keeps only passes and runs. The model blends both, so special teams gets in partly.

### How big it is

Special teams EPA per game (field goals, punts, kickoffs, extra points, both directions), regular seasons 2012 to
2025:

| Team-season, per game | SD | 10th to 90th percentile |
|---|---|---|
| Special teams | 1.3 | −1.5 to +1.6 |
| Offense | 4.8 | −5.4 to +6.8 |
| Defense | 3.8 | −4.6 to +5.2 |
| Net point margin | 6.1 | −8.1 to +8.6 |

A very good unit is worth about a field goal a game over a very bad one. Special teams alone explains 7 percent of the
spread in team-season margins.

In single games it matters more. The special teams EPA gap between two teams has an SD of 4.1 points (the margin's
is 14.4). Take it away and the winner flips in 10.5 percent of games. In 9 percent of games, special teams swings 7
or more points.

### It's mostly noise

| Correlation | Special teams | Offense | Defense |
|---|---|---|---|
| Odd weeks vs even weeks, same season | 0.25 | 0.60 | 0.34 |
| Year to year | 0.27 | 0.38 | 0.25 |

By phase, odd vs even weeks: field goals 0.11, punts 0.17, kickoffs 0.24. A field goal unit's first half barely
predicts its second half.

### Does the forecast miss it?

A little, and the market misses it the same way.

| Test (2,297 games) | Result |
|---|---|
| Season-to-date special teams gap, beyond the site's forecast | +0.53 points per point of ST EPA per game (se 0.15) |
| Same, beyond the closing line | +0.56 (0.15) |
| Does the line already react to it, beyond the site? | +0.01 (0.04), no |
| Add season-to-date special teams to the forecast | −0.0006 log loss |
| Add last season's | −0.0002 |
| Hindsight, team-season level: teams beat the site's forecast by | 0.96 points per point of ST EPA per game (se 0.23) |
| Same for the closing line | 1.0 (0.23) |

The site and the market agree on special teams and miss by the same amount. The gain from fixing it is small: about
a third of the hindsight lineman gain.

One oddity is worth checking before writing. Special teams to date predicts the forecast miss, but special teams
over the rest of the season (hindsight) doesn't (+0.06, se 0.11). So part of the to-date signal isn't special teams.
About half of it is this game's own special teams, and the rest is something correlated.

### Examples (site's average miss per game for that team-season)

| Season | Team | ST EPA per game | Worst phase | Site miss | Line miss |
|---|---|---|---|---|---|
| 2013 | Washington | −3.9 | Punts −3.0 | −10.0 | −9.2 |
| 2020 | Chargers | −3.5 | Punts −1.9, FG −1.6 | −4.3 | −4.7 |
| 2020 | Vikings | −3.1 | FG −1.2 | −3.7 | −3.1 |
| 2017 | Giants | −2.7 | Punts −2.1 | −6.8 | −5.9 |
| 2017 | Rams | +3.1 | FG +1.9, punts +1.2 | +10.9 | +8.7 |
| 2013 | Chiefs | +3.7 | Punts +2.2, KO +1.7 | +7.8 | +6.3 |

Washington 2013 is the cleanest story. Its special teams ranked last by both PFF and Football Outsiders, it gave up a
punt return touchdown in October, and coordinator Keith Burns was fired with Mike Shanahan the day after the season.
The 2017 Rams had Greg Zuerlein and Johnny Hekker.

The 2025 Seahawks had the best unit of 2025 (+3.6 per game). Rashid Shaheed scored three return touchdowns, one of
them on the opening kickoff of the divisional round, and Seattle won Super Bowl LX 29-13. Only six of their games are in
the backtest with a line, though, so don't quote their forecast miss.

### Possible angle

Special teams decides about one game in ten, but you can't predict which. A unit's quality barely carries from one
half of a season to the next. Ratings that chase it gain almost nothing, and the market doesn't do better.

## 3. Do player ratings capture the player who gets double-teamed?

### How the site handles it now

It can't, and it says so. The `defenders.py` docstring says public play-by-play can't show who drew the double team,
and `research/defense.md` says a nose tackle who eats double teams "ranks lower than he should." Defenders get credit
only for plays where they're named: sacks, hits, tackles for loss, interceptions. Receivers get EPA per target. A
player who draws attention without the ball never shows up.

### The hook: the site's current ratings

Among 948 rated NFL defenders in 2026, George Karlaftis is first (impact 2.19 points per game, 8 sacks, 26 QB hits in
11 games). Chris Jones is 285th (0.35).

| Season | Jones value per game | Karlaftis value per game |
|---|---|---|
| 2022 | 2.27 | 0.97 |
| 2023 | 1.23 | 1.46 |
| 2024 | 1.01 | 2.03 |
| 2025 | 1.43 | 1.65 |
| 2026 | 0.89 | 3.69 |

Sacks plus QB hits per 100 opponent dropbacks, from public play-by-play, show the same shift. Jones was at 4.5 to
6.2 in 2022 to 2025 and is at 2.5 in 2026. Karlaftis went from 2.2 (2022) to 4.7, 6.6, and 5.0, and now 8.2.

The outside reporting backs the double-team story. Jones was double-teamed on 65 percent of snaps in one game
against Philadelphia, and Steve Spagnuolo has said his double teams create one-on-ones for others. One report had Jones
51st among defensive linemen in Next Gen Stats pressure rate in 2025, and another had Karlaftis fifth in true pressure
rate. Check the seasons before quoting either.
PFF also noted that some of Karlaftis's pressures came without him beating a blocker. Jones turned 32 this year, so
age is the other explanation, and box-score data can't tell them apart.

### Can the data see spillover? Mostly no.

Jones almost never misses games, so there's no Chiefs with/without test. Karlaftis has two games without him.
League-wide, 2013 to 2025, here's what happens to teammates when the team's top interior lineman (by snaps) sits,
comparing each player's games with and without him in the same season:

| When the top interior lineman sits | Change | Typical |
|---|---|---|
| Teammates' sacks + hits per 100 dropbacks | −0.01 (se 0.09) | 2.23 |
| Team sack rate (207 team-games) | −0.1 points (0.3) | 6.3 percent |
| Opponent EPA per dropback | +0.015 (0.019) | +0.047 |
| Team margin, per full-time interior DL missing | no measurable cost (estimate favors the team, se 0.62) | |

Edge rushers come out the same. If stars lifted teammates through double teams, those teammates should get worse
when the star sits. They don't, and the standard error rules out a drop bigger than about 8 percent. The caveat is
that "top by snaps" isn't the same as a true star.

Receivers tell the same story. When a team's top wide receiver sits (1,163 games), the other receivers' target
share rises 2.7 points (on a base of 17 percent), and their EPA per target doesn't move (+0.006, se 0.024).

### Chase and Higgins

The site's 2026 receiver ratings: Tee Higgins is second in the NFL by value per target (0.264), and Ja'Marr Chase is
28th (0.049). On impact, which adds volume, Higgins is second and Chase 16th. EPA per target vs league average:

| Season | Chase | Higgins |
|---|---|---|
| 2021 | 0.26 | 0.29 |
| 2022 | 0.13 | 0.24 |
| 2023 | 0.21 | 0.15 |
| 2024 | 0.21 | 0.25 |
| 2025 | 0.02 | 0.14 |
| 2026 | 0.29 | 0.55 |

Higgins beats Chase per target in five of six seasons. In Burrow starts only:

| | Games | EPA per target | Team EPA per pass |
|---|---|---|---|
| Higgins, with Chase | 67 | 0.43 | 0.24 |
| Higgins, without Chase | 4 | 0.42 | 0.23 |
| Chase, with Higgins | 67 | 0.34 | 0.24 |
| Chase, without Higgins | 13 | 0.36 | 0.16 |

Neither one's efficiency depends on the other. The team's passing drops by a third when Higgins sits, because his
targets go to worse receivers. Charting adds a twist. Higgins's targets are contested 22 to 34 percent of the time
(2023 to 2026) against 10 to 18 for Chase, with a league average of 14. Higgins isn't feasting on open looks left by
coverage rolled to Chase. He's winning contested balls.

### Possible angle

The question has two halves. Do ratings miss the double-teamed player? Yes, by design, and Chris Jones in 2026 is the
best example. Do they over-credit the beneficiary? The with/without data says less than people assume: teammates
don't fall off when the star sits, and Higgins is just as efficient without Chase. Per-play ratings still can't tell a
declining star from a star who's being schemed around.

### A bug found along the way (fixed 2026-12-04)

Defenders who shared an initial and last name with a teammate got almost no credit. Quinnen Williams had 12 sacks in
2022 but ranked 513th of 655 regulars, because Quincy Williams joined the Jets in 2021. Cam Heyward's 10.5-sack 2022
ranked 591st after Connor Heyward, a tight end and Cam's brother, joined Pittsburgh. Chris Jones lost 4 of 11 sacks in 2023 to
Cam Jones, so the 2023 value for Jones in the table above is too low.

The gamebook gives each player a form of their own ("C.Heyward" and "Co.Heyward", "Q.Williams" and "Qu.Williams"), and
`defenders.shared_names` now uses it, falling back on the box score when both forms fit both players. With the fix,
Quinnen's 2022 ranks 25th and Heyward's 37th. Rerun the Jones and Karlaftis numbers after the next site rebuild.

Separately, the site shows Jones with 9 games in 2026, but snap counts show 11 games played. The site's count may
only include games with a box-score line. Worth checking.

## Sources (outside the repo)

- [SI: Chiefs opponents keeping up with Jones](https://www.si.com/nfl/chiefs/onsi/kansas-city-issue-opponents-keeping-up-with-jones)
- [PFF: Chris Jones vs Ravens](https://pff.com/news/nfl-chris-jones-shines-kansas-city-chiefs-baltimore-ravens)
- [TSN: Chiefs' pass rush starts with Jones](https://www.tsn.ca/nfl/article/chiefs-floundering-pass-rush-starts-with-jones-i-always-can-be-better-n1-50380580/)
- [CBS: Super Bowl LV pressure and the Chiefs' line](https://www.cbssports.com/nfl/news/buccaneers-win-super-bowl-tampa-bay-pressure-dooms-patrick-mahomes-behind-battered-chiefs-offensive-line)
- [KSHB: Fisher out for Super Bowl LV](https://www.kshb.com/sports/road-to-repeat/report-fisher-tore-achilles-tendon-wont-play-in-super-bowl-lv)
- [Bengals line vs Bills without three starters](https://news4sanantonio.com/sports/cincinnati-bengals-offensive-line-comes-through-afc-divisional-round-playoffs-despite-absence-three-starters-nfl-pro-football-buffalo-bills-joe-burrow-mixon-zac-taylor-jackson-carman-max-scharping-hakeem-adeniji-cordell-volson-ted-karras)
- [Fox Sports: Shaheed and the Seahawks](https://amp.foxsports.com/stories/nfl/how-rashid-shaheed-helped-seahawks-super-bowl)
- [Keith Burns (Wikipedia)](https://en.wikipedia.org/wiki/Keith_Burns_(linebacker))
- [Bleacher Report: Washington by the numbers, 2013](https://bleacherreport.com/articles/1986861-redskins-by-the-numbers-2013-stats-washington-must-improve-in-2014)
