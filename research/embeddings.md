# Play, player, and team embeddings

Written 2026-12-08. The question came from a write-up about a model that turns every NFL play into a list of 512
numbers (an embedding), then averages those lists to describe players and teams. Similar plays land near each
other, players sort by how they're used, and teams spread out by scheme. We asked whether hike2vec could do the same,
and whether it would help the forecast or the site. The code is in `research/embeddings/`.

## What that model is built on

The write-up's embeddings come from player tracking: where all 22 players are, many times a second. Its best
examples depend on that. Cover 6 plays split by which defenders rushed, not how many. Tight ends sort by how often
they line up in the slot. Neither fact is in any public data set. Tracking for full seasons isn't public; the league
has released only a few weeks at a time for analytics contests.

Public data has three layers. The first is play-by-play: down, distance, field position, pass or run, the result,
and who threw, ran, caught, or tackled. Our own play-by-play adds shotgun, no huddle, deep or short, and run
direction. The second is nflverse participation (2016 to 2025): the 22 players on the field, personnel groups,
formation, defenders in the box, the number of pass rushers, pressure, and, since 2018, man or zone and the coverage
shell on about half of dropbacks. It doesn't say where each player lined up or which defenders rushed. The 2026 file
isn't published yet. The third is FTN charting (2022 to now, current through week 13): play action, motion,
screens, RPOs, blitzers, box count, and where the quarterback lined up, per play, with no player ids.

So a public version can describe a play by its labels and a player by the plays he was on the field for. That's the
part of the write-up a label already captures. The "same label, different plays" findings need tracking.

## Does it help the forecast

Style describes how a team plays. The forecast needs how well. The model already gets "how well" from adjusted
points, EPA, Elo, the Kalman rating, QB value, and roster value. Style could still add something through matchups,
for example a blitz-heavy defense against an offense that struggles under pressure.

The test gives every team a style vector before each game, built only from games already played that season and
shrunk toward the team's numbers from last season. It uses the same tendencies as the site's team styles: pass rate
over expected, deep share, shotgun, no huddle, edge runs, scrambles, sacks, QB hits, explosive plays, takeaways, and
success rates. A ridge regression (a linear model that shrinks weak coefficients toward zero) then tries to predict
what the stored blend got wrong, fit only on earlier seasons. Changes are in log loss; negative is better.

| Style vector | Seasons | Main effects | Matchups | Both |
|---|---|---|---|---|
| Play-by-play tendencies | 2015 to 2025 (3,018 games) | +0.0004 | −0.0000 | −0.0001 |
| Plus charting (personnel, under center, box, blitz, nickel, dime, pressure) | 2018 to 2025 (2,219 games) | +0.0000 | −0.0004 | −0.0005 |

None of the 95 percent intervals exclude zero. The best one runs from −0.0020 to +0.0009, and it's better in only
3 of 8 seasons. Matchups are 100 offense-by-defense products in the first row and 272 in the second. For every matchup
set, in every season, the ridge picked the heaviest penalty on its grid. It found nothing worth fitting.

Hindsight doesn't help either. Fit on all seasons at once, style explains less than 1 percent of the variance in the
blend's misses. Style differences alone explain 13.5 percent of the final margin, against 17 percent for the blend,
so they do carry signal. It's the quality signal the model already has. For scale, the roster value input that
made the cut gained 0.0019.

The blitz numbers check out: Minnesota had the highest blitz rate in the league in 2023 (51 percent of dropbacks)
and 2025 (46 percent), as the write-up says. The data is right. It just doesn't predict scores beyond what the model
knows.

## Player comps

This is where a public version does better. `player_comps.py` builds a usage profile for every player with 250 or
more snaps in a season. Each snap adds the play's context from his side of the ball: personnel, formation, pass or
run, down, box count, pass rushers, coverage, and man or zone. Plays he was directly part of add what he did: a
carry, a target and its depth, the route, a tackle, a sack, a QB hit, or a pass defensed. His listed position is
left out, so positions have to show up on their own. The profile is reduced to 32 numbers, and comps are the nearest
players by cosine similarity (the angle between two lists of numbers).

The first try clustered by team. Every defender on the field shares the same coverage, box, and rushers, so 78
percent of a defender's five nearest comps were his own teammates. Subtracting each team's average fixed most of
that. It drops to 28 percent on defense and 18 percent on offense. Chance is about 3 percent.

After that, offense looks right. Of each player's five nearest comps, the share at the same position is 92 percent
for running backs, 91 for receivers and linemen, and 89 for tight ends. The 2025 tight ends sort by role:

Brock Bowers: Tyler Warren, Kyle Pitts, Dallas Goedert, Travis Kelce, Jakobi Meyers.
Mike Gesicki: Dalton Kincaid, Zach Ertz, Evan Engram, Darnell Mooney, Kyle Pitts.
Mo Alie-Cox: Ian Thomas, Davis Allen, Drew Sample, Noah Gray, Mitchell Evans.
Kyle Juszczyk: Patrick Ricard, Luke Farrell, Luke Schoonmaker, Jackson Hawes, Austin Hooper.
Christian McCaffrey: Jahmyr Gibbs, Bijan Robinson, Michael Carter, Kyren Williams, RJ Harvey.

Defense is weaker. Same-position agreement is 65 percent for linemen, 48 for linebackers, 44 for corners, and 34 for
safeties. Kyle Hamilton's nearest comp is his teammate Roquan Smith. Derwin James's are mostly corners. Without
knowing where a defender lined up or whether he rushed, a box safety, a slot corner, and a linebacker on the same
snaps look alike. That's the gap tracking fills.

Travis Hunter's 2025 profile sits between corners and safeties (Jourdan Lewis, Tyson Campbell, Eric Murray), with a
top similarity of 0.83 against a typical 0.90. The write-up's 2026 comparison can't be repeated yet, because the 2026
participation file isn't out.

## What's worth doing

Nothing here should go into the game model. Two things could go on the site.

The first is adding charting tendencies to the team styles: blitz rate, under-center rate, personnel, play action,
motion, and man or zone. The write-up's team maps split on exactly those: under center against shotgun, man against
zone, and blitzing. FTN charting is current for 2026, so this works now. It needs a play-level join of the charting
to the play-by-play.

The second is offensive player comps for running backs, receivers, and tight ends. They'd run a season behind until
the 2026 participation file appears, and defense comps aren't good enough to show.

"Similar plays" search isn't worth building. A public play embedding is a compressed copy of the play's labels, so a
filter finds the same plays.
