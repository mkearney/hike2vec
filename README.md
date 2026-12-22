# hike2vec

Power ratings, game forecasts, quarterback and player values, team styles, and playoff odds for the NFL and Division
I college football (FBS and FCS), plus live win probability for NFL games and the bigger college games. The site is [hike2vec.com](https://hike2vec.com). It's free, has no ads, and
everything that runs it is in this repository. It's the football sibling of
[hoop2vec](https://github.com/mkearney/hoop2vec).

Ratings update a few minutes after each game ends and are rebuilt from scratch every morning. Every forecast uses
only what was known before kickoff, and the models are graded on seasons they never saw.

## How it works

Every play since 2008 gets an expected-points value from down, distance, field position, and time left. EPA is the
change across a play. Team offense and defense ratings are ridge regressions on points and EPA, adjusted for the
opponent. Quarterbacks get their own value per play, half EPA and half Total QBR, shrunk toward a prior set by where
they were drafted.

A linear model and a small neural network turn those ratings, the projected starting quarterback, rest, and travel
into a predicted margin. Power is a team's average predicted margin against every other team on a neutral field.
Playoff odds come from playing out the rest of the season 10,000 times. College does the same with a stand-in for
the CFP committee.

The NFL linear model has two more inputs. The first is healthy roster value: what a team pays its 30 best-paid
non-quarterbacks on the 53-man roster, as a share of the salary cap, minus anyone listed Out or Doubtful that week.
The second flags teams in the last regular-season week whose playoff seed can't change. Those teams played about 7.5
points worse than forecast, which fits teams resting starters (`research/roster.md`). The college linear model counts
recruiting talent, the grades of the recruits a team signed in its last four classes (`research/talent.md`).

Every game also gets its conditions: whether the stadium has a roof, the venue's elevation, and for open-air games
the temperature, wind, rain, and snow over the first three and a half hours after kickoff. Past games use what the
weather service forecast for the nearest airport the day before, so the models learn from what a forecast could
know. The site still shows what the station recorded. Games in the coming week use an hourly forecast, and later
games use the venue's normal weather for that date and kickoff time. The conditions go into the total points model, which turns the
margin into predicted final scores. In the NFL, so do the two starting quarterbacks. In the NFL, each 10 mph of wind above 5 costs about 4 points of combined
scoring, and a forecast of certain rain about 4.5. Weather, altitude, turf, dome teams playing outside, and teams far from their home
climate were also tested in the margin models. In the NFL none made the win probabilities better. In college, two
did, a little: a team loses about a point per 10 degrees colder than its home normal, and in the wind a passing edge
counts for less and a running edge for more. Those two are inputs to the college linear model
(`research/weather.md`).

In the NFL's last regular-season week, some teams already know their playoff seed and rest starters. Those teams
lost their last game by 7.3 points more than the forecast said, 2012 to 2025 (27 teams). Once only that week is left,
the site seeds every win/loss combination of the remaining games. A team with the same seed in all of them is
flagged, and the flag is an input to the linear game model (`research/rest.md`).

The NFL Players page has a Contracts view. Pay is a contract's average per year, from nflverse's copy of the
[Over The Cap](https://overthecap.com) contract history. The Deal rating asks whether a player is playing up to his
contract. Within his position group, he's ranked by pay and by this season's contribution: his Impact (points per
game over a backup) times the share of his team's games he played. The score is his contribution percentile minus his
pay percentile. Paid like the 5th-best quarterback and playing like the 5th-best is Fair. Five steps run from Overpaid
to Bargain. Anyone with a starter's contract is rated, and cheaper players once they've had a regular's role.
Offensive linemen, kickers, and punters have no rating, so they show pay only (`hike2vec/contracts.py`).

The site's Method page has a card for every model, with its version, how it was tested, and how it did. The text and
change logs live in `hike2vec/model_cards.py`, and the numbers come from the stored backtests. To change a model, add
a line to its change log. `tests/test_model_cards.py` checks the cards against the backtests. `research/` has the
experiments that didn't make the cut.

## Live games

Every NFL game has its own page with the score, the situation, every drive, and team and player numbers. The reader's
browser polls ESPN's live game feed every 20 seconds while the game is on. No server is involved, so there's nothing
to scale on a busy Sunday. The Games page cards update the same way, from the scoreboard feed.

Each play gets a win probability from the site's own model. It's a gradient-boosted classifier (scikit-learn's
HistGradientBoosting) on the score, time left, down, distance, field position, timeouts, home field, who gets the
second-half kickoff, and the pregame forecast. Monotonic constraints keep it sensible: more points or a better
forecast can only help. `hike2vec/winprob.py` trains it on every play since 2012 and exports it, with the expected
points model, as plain decision trees in `artifacts/nfl/live_model.json` (about 65 KB compressed). `docs/assets/js/live.js` walks the
trees, so each play gets its EPA and its change in win probability right in the browser. `tests/test_winprob.py`
checks that the exported trees match the fitted models.

In a season-ahead backtest from 2016 to 2025 (405,155 plays), the model's log loss is 0.454 per play. Holding the
pregame forecast all game scores 0.621, and the same model without the pregame forecast scores 0.483. The forecast
matters most early: in the first quarter it's 0.594 against 0.619 for the forecast alone.

College games get the same page when a ranked team plays, and for conference title games, bowls, and the playoffs
(FBS and FCS). The ranking is the College Football Playoff committee's top 25 once it's out, and the AP poll before
that. College has its own model, trained on 2.2 million Division I plays, in `artifacts/cfb/live_model.json`. Two
things differ from the NFL version. College play text names the team that called a timeout by school, so callers are
matched by name. Overtime has no clock and each team gets the ball at the 25, so the trees priced it worse than a coin
flip. Overtime plays get a small logistic regression instead, on the score, expected points, and the pregame forecast.

In the same kind of backtest, 2016 to 2025, the college model's log loss is 0.364 per play. Holding the pregame
forecast all game scores 0.507, and the model without the forecast scores 0.418. In overtime it's 0.664, against 0.693
for a coin flip.

## Players

Every NFL player has a win probability added (WPA) for each season since 2013: how many wins his plays and snaps were
worth, compared with an average player at his position. Every play moves his team's chance to win. The passer, runner,
receiver, tacklers, and kickers named on it get a set share, and the rest is split by snaps among the line or the
defense. Games are scored as if the teams started even, the opponent's strength is taken out, and small samples are
pulled toward average (`hike2vec/wpa.py`).

One season's rates explain 4.6 percent of how an offense does in a single game the next season. That sounds small,
but one game is mostly luck. Starting from the real pregame forecast, as our first version did, explains 2.8 percent
(`research/wpa.md`). College has no public snap counts, so WPA is NFL only.

## How it does

Season-ahead backtest, 2012 to 2025, on games with a closing line. Each season is predicted by models trained only
on earlier seasons. Log loss scores each win probability, and confident misses cost the most. Lower is better, and a
coin flip scores 0.693.

| | NFL (3,361 games) | College (12,287 games) |
|---|---|---|
| hike2vec | 0.6224 | 0.4921 |
| Elo | 0.6343 | 0.5259 |
| Closing line | 0.6167 | 0.4825 |

The line still wins, by 0.006 in the NFL and 0.010 in college. For 2014 to 2023 the closing line is the median of
the sportsbooks in ESPN's odds list, because ESPN's consensus line in those years is sometimes the opener. Across all games the model picks the winner 65
percent of the time in the NFL and 75 percent in college.

Stacking the five models differently, other ways of turning margins into probabilities, and ratings shrunk toward
last season all scored within 0.0006 of the current blend (`research/architecture.md`). In the NFL the neural
network's share of the blend has been zero since 2014. 2024 has no closing lines yet, and 2025 has about a hundred
games' worth in each league.

A home-built version of DVOA didn't help either. It grades every play against the league average for its down,
distance, field position, score, and time left, counts every fumble the same whoever recovers it, and adjusts for
the opponent. On its own it forecasts about as well as adjusted EPA, which it correlates with at 0.91. Added to the
NFL linear model it changed log loss by −0.0002, well inside the noise (`research/dvoa.md`).

Team style vectors, built from play-by-play and from public charting of personnel, formation, box counts, and
blitzes, don't improve the NFL forecast, alone or as offense-against-defense matchups (`research/embeddings.md`).
The same data makes good usage comps for running backs, receivers, and tight ends. Defensive comps need tracking
data, which isn't public for full seasons.

Our quarterback EPA ranks passers about the way public nflverse tables do (rank correlation 0.95 with Unexpected
Points' 2026 table). Our expected-points model is steeper: 4.6 points for 1st-and-10 at the opponent's 10, where
nflverse's says 3.8, and this season's scoring sides with ours. Which plays count barely changes how well a
quarterback's first half predicts the second. Pulling thin samples toward a backup and counting last season does: for
quarterbacks with under 150 first-half plays, the correlation goes from 0.19 to 0.39. The comparison also turned up a
bug. A 0-0 score shown on a late timeout erased every point before it, so 45 touchdowns in 2026 counted as zero.
That's fixed (`research/qb_epa.md`).

Our college adjusted EPA mostly agrees with Bud Davis's public opponent-adjusted chart. The two share the same top
five offenses. Dropping garbage time, as College Football Data does, reshuffles teams near the top but predicts games
slightly worse. That holds in college and the NFL, and down-weighting those plays instead does no better. FCS teams
used to be shrunk toward the FBS average. Each level now gets its own average. The forecast doesn't change, since Elo
and the Kalman rating already handled this, but the points rating alone misses by 16.79 points instead of 17.36
(`research/college_epa.md`).

`hike2vec/edge.py` asks whether the forecasts know anything the line doesn't. On the backtest it fits one slope per
market: result minus line, on our forecast minus line. A slope of 0 means the line already knows everything we do.
It's 0.12 for NFL spreads and 0.12 for college spreads. Replayed season by season at −110, the bets it flags won 50.5
percent in the NFL and 50.3 percent in college. A bettor needs 52.4 percent to break even. For NFL totals, b is 0.07. The market-aware total starts from the current total line and moves 7
percent of the way toward ours. On games with an opening and closing total, it misses the final by 12.90 points, the
same as the close and less than our own total (13.13) (`research/totals.md`). The game models never see
a line, and this layer doesn't change that. A public record of simulated bets, with no money involved, tests it going
forward at [hoop2vec.net/bets](https://hoop2vec.net/bets/). `research/edge.md` has the details.

Each league's Track record tab grades our forecasts against the line on games we haven't seen yet. A forecast is
locked two days before kickoff and never edited, so later model changes can't touch it. The tab shows how often our
margin was closer to the final than the spread, the average miss for each, and our side against the spread. The
record is kept in hoop2vec's `bets` branch, which saves football picks too, and the tab reads its `track.json`.

## Data

Almost all of it comes from ESPN's public API, and live game pages read its game and scoreboard feeds straight from
the browser: schedules, play-by-play, box scores, rosters, depth charts, injury
reports, standings, Total QBR, closing lines, NFL drafts, and recruiting classes. ESPN's prospect big board is a
benchmark, never an input. Each recruit's ESPN page says where he signed. nflverse injury reports (2016 to 2025)
show how often a quarterback listed Questionable actually started. nflverse also has the contract history, weekly
rosters, and injury reports behind the NFL roster value, and the snap counts behind WPA. The
[US Cities Database](https://github.com/kelvins/US-Cities-Database) gives coordinates for travel distance.

Weather for past games comes from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml)
archive of hourly airport (ASOS) reports, and the forecasts made for those games from its
[archive](https://mesonet.agron.iastate.edu/mos/) of the weather service's GFS MOS forecasts (2008 on).
`hike2vec/stations.csv.gz` lists the stations with a long hourly record.
US stations come from the Mesonet's own station lists, and stations abroad from
[Meteostat](https://meteostat.net)'s. Forecasts come from the
[National Weather Service](https://www.weather.gov/documentation/services-web-api), so games outside the US get the
venue's normal weather instead. ESPN's schedule says which stadiums have a roof.

Requests identify themselves as `hike2vec-research/1.0`.

## Running it

```bash
pip install -r requirements.txt
python -m hike2vec daily       # refresh the season and rebuild the site data (--cfb for college)
python -m hike2vec live        # the same, as games finish
python -m hike2vec train       # refit expected points, the game models, and in-game win probability
python -m hike2vec backtest    # season-ahead backtest of every model
python -m hike2vec site        # page shells, team pages, and crawl files
```

Big downloads get a copy in our own S3 bucket, so a backfill reads from there before asking the source again.
`scripts/s3_data.sh pull` and `push` do the copying, and `design/s3_data.md` has the details.

Site data changes with every final, so it lives on the `site-data` branch instead of `main`. To preview locally, run
`scripts/site_data.sh pull`, then `python -m hike2vec site`, then `cd docs && python -m http.server`.

GitHub Actions handles the rest (`.github/workflows/`): the morning refresh, live updates during games, a monthly
retrain, tests, a browser smoke test, and the Pages deploy.
