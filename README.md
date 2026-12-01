# hike2vec

Power ratings, game forecasts, quarterback and player values, team style identities, and playoff odds for the NFL
and Division I college football (FBS and FCS). It's the football sibling of [hoop2vec](https://github.com/mkearney/hoop2vec): same design, same approach. Everything
is built from free public data (ESPN), every forecast uses only what was known before kickoff, and the models are
graded on seasons they never saw, with closing betting lines as the yardstick. Ratings update within minutes of each
final and are rebuilt from scratch every morning.

**Site:** GitHub Pages, served from `docs/`. The home page picks a league. `docs/nfl/` and `docs/cfb/` each run the
app in `docs/assets/` on their own data in `docs/<league>/data/`, and every team gets a static page
(`docs/<league>/team/<slug>/`) that search engines can index. College football is described in its own section
below; everything else here applies to both leagues unless it says otherwise.

## What's on the site

* **Ratings:** every team's Power (points better than an average team on a neutral field), adjusted points scored
  and allowed, EPA per play on offense and defense (overall, passing, running, success rate), strength of schedule,
  the expected starting quarterback, and playoff odds.
* **Teams:** Power through the season, schedule with the forecast for every game, skill players, style identity,
  season-by-season history, and the injury report.
* **Players:** EPA value and impact for quarterbacks, running backs, and receivers, box-score lines for defenders and
  kickers, and a career page for every rostered player.
* **Playoffs:** the rest of the season simulated 10,000 times: projected wins, division, seed, and round-by-round odds.
* **Matchup Lab:** any two teams at either stadium or a neutral site, with the live game model running in the
  browser and the margin broken into its parts.
* **Games:** this week's win probabilities and predicted scores next to the betting line, and this season's results
  next to the forecast made before kickoff.
* **Styles and Method:** what each style dimension means, and a model card for every model: its version, how it
  was tested, and how it did on games it never saw.

## Expected points

Every play since 2008 gets an expected-points value: the average value of the next score in the same half, from the
offense's view, given down, distance, field position, and time left (`hike2vec/epa.py`, a gradient-boosted model).
EPA is the change across a play. Offense and defense rates count dropbacks (passes, sacks, scrambles) and designed
runs, minus kneel-downs, spikes, and plays wiped out by penalties. Two ESPN quirks are handled on the way:

* The running score has blips in older games (a field goal shown for one play, then gone). Scores never go down, so
  each side's score is cleaned to its suffix minimum, then its running maximum. After cleaning, the final score
  matches the box score in 99.6 to 100 percent of games every season.
* ESPN's own "end of play" state is unreliable before 2022, so the state after a play is the start of the next play
  with a down in the same half.

A team's offensive EPA correlates with its points at about 0.75 per game, in line with the standard public models.

## Ratings and the game model

* **Adjusted ratings** (`ratings.py`): weighted ridge regressions of each team-game's points, EPA per play, pass and
  run EPA, and success rate on the team's offense, the opponent's defense, and home field. Solved before every week
  from that season's games so far, and at the end of each season as the prior for the next. In the NFL a game's
  weight halves every four weeks, so the ratings follow a team's form.
* **Elo** (K = 20, margin-of-victory multiplier, a third of the way back to average between seasons) and a **Kalman**
  rating that drifts a little each week and a lot between seasons.
* **Quarterbacks** (`qb.py`): value per play above that season's league average, half from EPA and half from
  ESPN's Total QBR. The EPA half counts dropbacks and designed runs, each against the league's average play of its
  kind. QBR comes from the box score, weighted by the plays it covers and put on the EPA scale (about 76 QBR points
  per 1.0 EPA per play). It credits the passer with things play-by-play can't see, like drops, throwaways, and
  pressure. Each half is shrunk toward a prior (250 plays of weight), with last season at 60 percent and the one
  before at 36 percent. The prior depends on where he was drafted, from the NFL draft records the college side
  collects: −0.10 for a first-round pick, −0.20 for rounds two and three, −0.30 for anyone else. Backups really are
  that bad, and this beat the old flat −0.08 by 0.004 log loss. The models see the starter's value and the gap to the
  team's recent starters (the last 12 starts, each one before weighing 0.85 as much). In the backtest, counting
  designed runs, adding QBR, and the longer baseline beat EPA on dropbacks alone by 0.0007 log loss, in 12 of 14
  seasons. Most of the gain is in games where a team changed quarterbacks (about 0.003 there).
* **Who starts** (for games not yet played): a quarterback ESPN's latest report says will start; then the regular
  back from injury (the depth chart's QB1, healthy, with more starts this season than the fill-in); then the latest
  starter if he's still on the roster and not listed out; then the depth chart; then whoever has thrown the most. A
  player who has been released or traded is never picked. That starter prices the next game and sets Power. The
  playoff simulation also gives an injured regular a chance of coming back each week (see Playoff odds).
* **Questionable quarterbacks.** A starter listed Questionable on the final injury report started 61 percent of the
  time in 2016–2025 (158 cases). A regular coming back from a missed game with that listing started 41 percent of the
  time (69 cases). Those come from nflverse's injury reports matched to ESPN's starts, since ESPN keeps no injury
  history. So when the pick is listed Questionable, his next game is priced 61/39 between him and the next
  quarterback in line. When the regular coming back is listed Questionable, the fill-in stays the pick and the
  regular gets 41 percent. Doubtful starters never started (0 of 47), so Doubtful still counts as out. On those 227
  games, pricing both quarterbacks beat the old all-or-nothing call by about 0.009 log loss per game (95% CI −0.023
  to 0.004; it's a small sample). The backtest below uses the quarterbacks who actually started, so it can't see
  this. Each stored forecast now keeps the projected starters and their odds, so the calls can be graded as games
  are played.
* **Linear game model:** ridge regression of the home margin on the two teams' differences in net points and net EPA
  (this season and last, each also scaled by games played), Elo, Kalman, quarterbacks, rest, travel, and home field.
* **Matchup network:** a small multilayer perceptron (two hidden layers, five seeds) on both teams' feature vectors.
  Both models are antisymmetric: swap the teams and the forecast flips. In the NFL both learn more from recent
  seasons: a game's weight is 0.8 for every season it is older than the newest training season.
* **Blend:** 10 percent network right now, the weight chosen by the backtest. P(win) = Φ(margin / 11.8).

**Power** is a team's average predicted margin against every other team on a neutral field.

## Backtest

Season-ahead, 2012–2025: for each test season every model is trained only on earlier seasons, then predicts every
game from features as of the week before. The blend weight and σ for each season also come only from earlier
seasons. Log loss, lower is better (a coin flip is 0.693):

| Model | All games (3,829) | Playoffs (166) | Games with a closing line (3,095) |
|---|---|---|---|
| **hike2vec blend** | 0.6182 | 0.6019 | 0.6197 |
| Linear game model | **0.6177** | **0.6010** | 0.6191 |
| Matchup network | 0.6203 | 0.6015 | 0.6217 |
| Kalman rating | 0.6319 | 0.6191 | 0.6315 |
| Elo | 0.6324 | 0.6188 | 0.6326 |
| Adjusted points | 0.6368 | 0.6213 | 0.6365 |
| Closing line (benchmark only) | – | – | **0.6173** |

The linear model beats Elo by 0.015 (95% CI 0.009 to 0.021), and the blend picks the winner 65.0 percent of the
time. The closing line is still ahead, by 0.0024, inside the noise (95% CI −0.004 to 0.009). The gap was 0.007 before
the November 2026 changes (recency-weighted ratings and training, draft-based quarterback priors) and 0.003 before
the December quarterback changes. The 2026 season was held out of all that tuning. On its first 179 games the model
scores 0.595 and picks 73 percent, against 0.596 and 71 percent without the December changes and 0.609 for the
closing line. Lines come from ESPN's
pickcenter: a consensus line for 2012–2023 and DraftKings for part of 2025. ESPN has none for 2024, and the site now
stores each line it sees before kickoff (`history/nfl/lines.parquet`) so the record fills in from here.

Taking the quarterback out of the linear model costs 0.014 log loss (95% CI 0.009 to 0.018), the biggest single
input after the team ratings. There's more there than the model has captured. If it knew each starter's quality over
the rest of his season in advance, it would gain 0.0055, about half of that from starters with under 300 dropbacks
of track record. `research/quarterbacks.md` has the experiments behind the December changes.

Tried and left out: pass/run/success-rate splits in the linear model, ratings from two seasons back, a garbage-time
filter on EPA, a separate σ for the first four weeks, retuned Elo and Kalman settings, and the missing production
of injured skill players. None beat the noise.

Tried for quarterbacks and left out (December 2026): EPA adjusted for the opposing pass defense, counting
interceptions, fumbles, or sacks at a discount, more weight on recent games within a season, rookie and second-year
flags, quarterback-versus-pass-defense interaction terms, and completion percentage over expected and Next Gen Stats
from nflverse. None moved the backtest by more than 0.0003. Preseason games help a little in the first four weeks
(about 0.001 there) but not enough to fetch and parse a second set of games.

Tried for defense and left out (December 2026): offense and defense ratings as separate inputs, defenders listed
Out or Doubtful on the final injury report (2013 to 2025, from nflverse, weighted by their snap shares), defenders
who missed the previous game, and the share of last season's defensive production that returned. Knowing which
defenders actually sat out would gain 0.0012 log loss, about a point per full-time defender, but nothing knowable
before kickoff gets more than 0.0001 of it. `research/defense.md` has the details, and the college side.

## Players

EPA is credited the usual public way (`players.py`): dropbacks to the passer, designed runs to the ball carrier,
targets to the receiver. Passers and targets are parsed from ESPN's play text and matched to box-score names
(about 99 percent of passes and runs since 2009; 2008's text has no names). Value is EPA per play above the league
average, shrunk toward a typical backup; Impact is points per game above that backup. Offensive linemen get
box-score lines only, because public play-by-play doesn't credit them.

Defenders get EPA for the plays the text says they made (`defenders.py`). NFL play text names tacklers in
parentheses, sackers, interceptors, forced fumbles, and QB hits in brackets. Matched to box-score names, the text
accounts for 95 percent of the box score's sacks, 94 percent of its interceptions, and 88 percent of its tackles
(the box also counts tackles on kicks). It names only about 3 percent of pass breakups, so those come from the box
score instead, each worth the average incompletion. A play is worth what this offense usually gets on that kind of
play (the league average plus its adjusted EPA per play) minus what it got, split among the defenders named. Tackles
count only on plays that failed, at a quarter of their share. Value is EPA per game, shrunk toward a below-average
regular; Impact is points per game above a replacement-level player in the same group (line, linebackers, backs).

Does it measure defense? Summed over who plays for a team, last season's values explain 5.3 percent of the variance
in a team's defensive EPA and points allowed this season, on top of last season's team defense. A box-score
composite (tackles, sacks, tackles for loss, hits, breakups, interceptions) explains 3.5 percent and sacks alone 3.8.
Full tackle credit drops the EPA version to 3.9; the quarter weight was chosen on these same seasons. The numbers are
also less stable year to year than raw counts (r = 0.49 against 0.64), because they depend on which plays a
defender happens to finish. Public data shows nothing about coverage or blocking, so a cornerback nobody throws at
and a tackle who eats double teams both look quiet.

College play text named tacklers in only about 60 percent of games before 2014, not at all from 2014 through 2024,
and in most games again from 2025 (in the stats-crew style: "(#36 T.Durojaiye; #7 M.Bailey)"). College values start
in 2025, and only games whose text names at least ten of the defense's tacklers count. The opponent adjustment
matters more here: sacks against an FCS offense are worth less than sacks against Texas.

## Playoff odds

`playoffs.py` plays the rest of the regular season 10,000 times with the game model. Each simulated season also
shifts every team's strength by a random amount from the Kalman rating's uncertainty, so an overrated team is
overrated in all of its games at once, and the per-game spread shrinks to keep the total calibrated. Seeding follows
the NFL format (three wild cards since 2020, two before). Ties go to head-to-head, then division or conference record,
then a coin flip; the official tiebreakers have more steps that rarely matter, and once the regular season ends the
official seeds are used. The higher seed hosts until the neutral-site Super Bowl, and games already played are locked
in.

Injured starters get a chance to come back. When a team's regular quarterback (at least five of its last eight starts)
has missed its latest games and is on the injury report, each simulated season draws a date for his return. Every
game after that date, playoffs included, is played with him, and every game before it with the fill-in. The odds come
from every time an above-average regular missed a game since 2008 (`qb.absences`, `qb.return_curve`): about a third
start the next week, 57 percent within two weeks, 69 percent within four, and after that about 12 percent of those
still out come back each week. Only
above-average regulars count, because below-average ones who lose the job often never get it back (46 percent didn't
that season, against 26 percent for the rest), which looks like benchings, and a player on the injury report wasn't
benched. The chance is conditioned on how long he has been out already. Injured reserve means no return for four weeks,
a report that calls the injury season-ending means no return at all, and a report that names the fill-in as the
starter rules out the next game. ESPN's game summaries only carry today's injury report, so there's no injury history
to fit this to; starts are what's left.

## Team styles

`style.py` measures a dozen tendencies per side of the ball for every team-season: pass rate over expected in
neutral situations, deep-pass share, shotgun, no-huddle, pace, edge runs, scrambles, sacks, fourth-and-short
aggressiveness, explosive plays, and success rates, plus what opponents do against each defense. Rates are shrunk by
play count and compared with the league that season. A varimax factor analysis gives three dimensions per side and
k-means gives five archetypes. The names (Aerial machine, Run and launch, Grind it out, Hurry-up, Short and steady;
Run stuffers, No-fly zone, Leaky, Bend don't break, Boom or bust) are written by hand in
`artifacts/nfl/style/style_names.json`.

## College football

The college side (`--cfb`, `docs/cfb/`) rates every Division I team, FBS and FCS, on one scale. It runs the same
pipeline as the NFL: expected points, adjusted ratings, Elo, Kalman, quarterbacks, the linear model and the network,
the blend, players, styles, and a season simulation. The differences come from the data and from the sport.

* **Who's in.** Each season's Division I teams, their level (FBS or FCS), and their conference come from ESPN's
  standings, so realignment is handled one season at a time. Games against teams outside Division I are dropped.
  That leaves about 1,500 games a season and 27,600 since 2008. FBS play-by-play is nearly complete from 2008; FCS
  play-by-play covers about 55 percent of FCS-vs-FCS games in 2008, 90 percent by 2013, and all of them now.
* **Play text.** College play-by-play comes in three styles: full names ("Rocco Becht pass complete to Dominic Overby
  for 6 yds"), scoring summaries ("Michael Trigg 4 Yd pass from Sawyer Robertson"), and the stats-crew style with
  jersey numbers ("Shotgun #4 Z.Eckhaus pass complete short left to #18 J.Meredith"). `parse.py` reads all three and
  matches 99 percent of passers, 97 percent of ball carriers, and 88 percent of targets to box scores. Overtime
  (untimed possessions from the 25) is left out of EPA.
* **FCS teams.** FBS teams beat FCS visitors by about 30 points at home. Elo and the Kalman rating start each FCS
  team 25 points below an average FBS team and regress it toward that level between seasons, instead of toward an
  average FBS team. College Elo and Kalman settings are wider than the NFL's, because college teams are much
  farther apart.
* **Power** is measured against an average FBS team, so most FCS teams are negative. The site's team key is the
  school ("Ohio State"), and the NFL's conference and division columns hold the level and the conference.
* **Travel.** Each team's home is the city where it played most of its home games that season, geocoded from an
  offline table of US cities (downloaded once), and neutral sites are geocoded the same way.
* **Quarterbacks.** College has no league-wide injury report, so the projected starter is usually last week's,
  then ESPN's depth chart where it has one, and the Questionable odds don't apply. College text doesn't flag
  scrambles, so every quarterback run counts toward his value, and ESPN has QBR for FBS games only, so FCS
  quarterbacks are valued on EPA alone. Counting runs is most of why the December 2026 changes helped more here than
  in the NFL. The quarterback matters less in the college model: dropping it costs 0.0035 log loss (95% CI 0.0024 to
  0.0045), against 0.014 in the NFL.
* **Styles.** College play text doesn't say shotgun, huddle, pass depth, run direction, or scramble, so college
  styles use pass rate over expected, pace, sacks, fourth-and-short aggressiveness, explosive plays, success rates,
  and third-down conversion rate. Names are in `artifacts/cfb/style/style_names.json` (Air it out, Ground and pound,
  Option, Stuck in neutral, Firing on all cylinders; No-fly zone, Leaky, Run stuffers, Ballhawks, Lockdown).
* **Lines.** ESPN has closing lines for most college games from 2013 on. Its 2012 college lines name the underdog
  as the favorite, so they're dropped.

### College Football Playoff odds

`cfp.py` plays out the rest of the FBS season 10,000 times with the same per-season strength shocks as the NFL
simulation. Conference title games use the teams ESPN has already slotted in; open slots go to the top two by
conference record (ties: head-to-head, then overall record, then the stronger team). A conference with no title game
crowns its best conference record. Selection uses a stand-in for the committee: a resume score of Power minus a
fixed number of points per loss, with the penalty refit each day to the committee's latest top 25 (about 13 points
per loss in late November 2026). The five best-scored conference champions get in, the next seven fill the field,
seeding is straight, and the top four get byes. That's the 12-team format, which stays the same for 2026. First-round
games are on the higher seed's campus; everything after is neutral. Once ESPN lists the bracket, the real field and
seeds are used. The committee also weighs head-to-head, quality wins, and the eye test, so the bubble deserves some
suspicion. FCS teams are rated and forecast, but the FCS playoff isn't simulated.

### NFL draft prospects

The college side has a Prospects tab: a projected board for the next NFL draft and the chance each player becomes an
NFL regular (`prospects.py`, data in `draft.py`). It's built like hoop2vec's NBA prospects page, on football data.

* **Data.** Every college player-season since 2008: per-game production, shares of the team's production
  (targets, carries, yards, tackles, sacks, tackles for loss, passes defensed), EPA per play, last season, career
  totals, team and conference strength, and how many players the school has had drafted in the last three drafts.
  College box scores carry almost no defensive stats before 2023, so defenders' season totals come from ESPN's
  stats pages (all FBS teams, and the FCS players ESPN lists). Bios give position, listed height and weight, and
  class. ESPN's recruiting classes give the year a player left high school; he can't be drafted until three years
  later. Every NFL draft since 2009 comes from ESPN with each pick, and ESPN uses one athlete id in college and the
  NFL, so a pick links straight to the player's college box scores (older players carry a separate NFL id, taken
  from the college bio's link to the NFL profile). Offensive linemen have no individual stats in public box scores,
  so they aren't on the board.
* **Draft model.** Two gradient-boosted stages. The first gives each player-season the chance he's drafted that
  spring. The second, trained only on drafted players, predicts where he goes (log of 262 / pick, with the spread of
  its out-of-fold errors). Together they give P(top 10), P(first round), P(top 100), and an expected pick. The board
  orders players by P(drafted) × (262 / projected pick)², with long shots' projections pulled toward an average pick
  because the second stage never saw players like them. In the backtest this ordering beat a hoop2vec-style
  expected pick value on draft order and first-round hits.
* **NFL model.** An NFL regular has a box-score line in at least 34 of his team's regular-season games over his
  first four NFL seasons (from the NFL side of this site). Regularized logistic and Poisson models on the same
  features, at a player's final college season, with a Platt correction from the backtest that only ever softens.
  Top-10 picks became regulars 90 percent of the time, picks 11–32 85 percent, 33–100 64 percent, and later picks
  31 percent.

Backtest: drafts 2013–2026, each board built from the season before by models trained only on earlier drafts
(2,279 drafted players). ESPN's final pre-draft overall rank, its big board as of the draft, is the benchmark, never
an input.

| Test | Model | Baseline | ESPN final board |
|---|---|---|---|
| Who gets drafted (AUC) | **0.968** | 0.881 | |
| Who goes in the first round (AUC) | **0.984** | 0.934 | |
| Draft order of drafted players (Spearman) | **0.49** | 0.26 | |
| Same, on the 2,077 drafted players ESPN ranked | 0.46 | | **0.83** |
| Board's top 32 who went in round 1 (per draft) | **9.8** | 2.5 | |
| Board's top 32 who were drafted (per draft) | **22.4** | 8.1 | |

The baseline is the same two stages as plain logistic and linear models on position, weight, class, a power-
conference flag, and team strength. ESPN's board is built after the combine, pro days, and interviews, and it
orders drafted players far better; the model sees box scores only, months earlier. The two boards agree at 0.57.
Blending them doesn't help: with the model's share of the blend chosen on earlier drafts only, the blend orders the
2015–2026 drafts at 0.81, no better than ESPN's board alone, and even with hindsight the best mix (5 percent model)
adds 0.0005. By draft day, ESPN's board already reflects what the box scores show (`prospects.blend_vs_espn`).
The model orders receivers and running backs best (0.58), then quarterbacks (0.54), tight ends (0.47),
linebackers (0.43), defensive linemen (0.41), and defensive backs (0.34). Recruiting grades and a post-combine
version were tried and left out: recruiting added nothing on top of team and school, and ESPN's combine numbers
stop after the 2023 draft.

For the NFL model, the out-of-sample AUC for becoming a regular is 0.94 over all players (0.84 for the baseline).
Among drafted players it's 0.65, against 0.77 for the draft slot itself: teams see tape, workouts, and medicals.

### College backtest

Season-ahead, 2012–2025, every game between two Division I teams, same rules as the NFL backtest:

| Model | All games (20,425) | Bowls and CFP (608) | Games with a closing line (9,908) |
|---|---|---|---|
| **hike2vec blend** | **0.4970** | 0.6387 | 0.4884 |
| Linear game model | 0.4975 | 0.6458 | 0.4891 |
| Matchup network | 0.4985 | **0.6316** | 0.4903 |
| Kalman rating | 0.5017 | 0.6437 | 0.4941 |
| Elo | 0.5277 | 0.6500 | 0.5205 |
| Adjusted points | 0.5301 | 0.6671 | 0.5242 |
| Closing line (benchmark only) | – | – | **0.4807** |

The blend picks the winner 74.9 percent of the time and beats the linear model by a hair (0.0004, 95% CI 0.0000 to
0.0010). The Kalman rating does much better in college than Elo, by 0.026. The closing line beats the blend by
0.008, a bit more than in the NFL. It was 0.010 before the December 2026 quarterback changes, which improved the blend
by 0.0016 (95% CI 0.0010 to 0.0022), in all 14 seasons. σ is 15.3 points, and home field is worth about 3.4 points
right now.

## Usage

```bash
pip install -r requirements.txt

python -m hike2vec daily      # refresh the season -> EPA, ratings, forecasts, playoff odds, players, styles, site JSON
                              # (add --cfb for college football; --nfl is the default)
python -m hike2vec live       # the same, run as games finish
python -m hike2vec train      # + refit expected points and the live game models
python -m hike2vec backtest   # + season-ahead backtest of every model (re-chooses the blend weight and sigma)
python -m hike2vec all        # backtest + publish
python -m hike2vec publish    # re-export from the cached data, no network
python -m hike2vec site       # rewrite the page shells, team pages, and crawl files
python -m hike2vec check      # exit 0 if ESPN has a final the site doesn't (standard library only; both leagues)
python -m hike2vec watch 45   # poll while games are on; exit 0 at the first new final
python -m hike2vec active 120 # exit 0 if a game is in progress or kicks off within 120 minutes
```

A fresh NFL data cache downloads every game since 2008 (about 5,000 compact summaries) in two or three minutes; the
college cache (about 28,000 games) takes 15 to 20. After that only the current season is fetched. A full refresh
takes about a minute for the NFL and a few minutes for college. Requests identify themselves
(`hike2vec-research/1.0`).
Every run saves the data cache under a new key, and `scripts/prune_cache.sh` then deletes all but the two newest
copies, so old ones don't fill the repository's 10 GB cache limit and push out a league's only copy.

**Site data lives on its own branch.** Everything under `docs/<league>/data/` changes with every final, so it isn't
committed to `main` (a college Saturday added about 30 MB of history). It lives on the `site-data` branch, which always
holds a single commit: each publish replaces it, so its history never grows. Page shells, share images, team pages, and
crawl files are rebuilt from that data at every deploy and aren't committed anywhere.

```bash
scripts/site_data.sh pull                          # put the published data into docs/<league>/data/
python -m hike2vec site                            # page shells and team pages for that data
scripts/site_data.sh push "Retrain (nfl)" nfl      # publish docs/nfl/data/ (only the leagues named)
```

A push by hand starts a Pages deploy. To preview locally: `scripts/site_data.sh pull`, `python -m hike2vec site`, then
`cd docs && python -m http.server`. To check every view in a browser: `node tests/smoke/smoke.mjs docs` (needs
Playwright).

### Automation

* `.github/workflows/daily.yml`: every morning, the full refresh for each league. Site data goes to `site-data`;
  model artifacts and `history/` go to `main`.
* `.github/workflows/live.yml`: updates the site within a few minutes of every final (`hike2vec/live.py`).
  GitHub's cron is best-effort and can go hours without firing, so a live run doesn't just look once. While games
  are in progress or kick off within two hours, it polls ESPN's scoreboard every minute (up to 45 minutes) and
  refreshes as soon as a game ends that the site doesn't have, in whichever league it ended. The refresh takes about a minute, then the run
  publishes and redeploys. At the end of each run, if games are still going, it starts its own next run, so one cron
  firing carries the updates through a whole slate. A chain stops after 32 runs in a row (about a day), so a run that
  wrongly thinks games are on can't loop forever; the next cron firing starts a fresh chain. With no games near, a run takes a few seconds and installs
  nothing. Games that ended in the last 36 hours are re-fetched on every refresh, in case ESPN corrects a stat.
* `.github/workflows/retrain.yml`: monthly retrain and backtest for each league, or on demand. The college job also
  restores the NFL data cache, so the prospect models learn from up-to-date NFL careers.
* `.github/workflows/pages.yml`: deploys the app from `main` with the data from `site-data`. The other workflows call
  it after they publish, and it also runs when a push to `main` or `site-data` changes `docs/`.
* `.github/workflows/tests.yml`: unit tests.
* `.github/workflows/smoke.yml`: opens both leagues in Chromium and walks the main views (`tests/smoke/smoke.mjs`),
  when the app changes and after each daily refresh.

Enable Pages once: **Settings → Pages → Source → GitHub Actions**. The site lives at `hike2vec.com`: set it under
**Settings → Pages → Custom domain** and check **Enforce HTTPS**. A deploy from Actions ignores `docs/CNAME`, so the
setting is what makes the domain work; the file just records it. Link previews and the sitemap use `HIKE2VEC_SITE_URL`
(default `https://hike2vec.com`).

## Model cards and versions

The Method page has one card per model: 15 on the NFL site and 18 on the college site. A card shows the model's version, what it's for, its out-of-sample
results with the test period and sample size, how it works, and its main limitation. The text and change logs live in
`hike2vec/model_cards.py`. The numbers don't: they're read from the stored backtests in `artifacts/<league>/` every time
the site is built (`python -m hike2vec site` writes `docs/<league>/data/models.json`). A model with no out-of-sample test
says so.

Versions are MAJOR.MINOR.PATCH and come from each card's change log. Major is a new method or architecture, minor is
a real improvement to features, training, or modeling, and patch is a bug fix. Retraining on new data doesn't change a
version. The last training run is shown separately, from `artifacts/<league>/runs.json`, which the training and
backtest steps update. If a model, or anything it's built on, changes after its backtest, the card says the results
predate that version until the monthly retrain reruns them.

To change a model, add a line to its change log (bump, date, leagues, and what changed) and fix the card's text if the
method changed. `tests/test_model_cards.py` checks that every card is complete and that its numbers match the
backtests.

## Layout

```
hike2vec/            python package
  config.py          league, paths, season calendar (HIKE2VEC_LEAGUE: nfl or cfb)
  espn.py            schedule, compact game summaries, injuries, depth charts, rosters, college membership
  parse.py           summaries -> games, plays (with passer, rusher, target), player box scores
  epa.py             expected points model and EPA
  ratings.py         adjusted ratings (ridge snapshots), Elo, Kalman
  qb.py              starters and point-in-time quarterback values
  features.py        point-in-time modelling table
  model.py           linear model, matchup network, rating baselines, backtest, blend
  players.py         player EPA by role, season and career tables;  defenders.py: defender EPA from the play text
  playoffs.py        NFL season simulation, seeding, tiebreakers, bracket
  prospects.py       college: NFL draft board and NFL-regular model;  draft.py: drafts, bios, defense, recruits
  cfp.py             college: FBS season simulation, conference title games, CFP selection and bracket
  style.py           team tendencies, factor model, archetypes
  pipeline.py        end to end;  export.py: site JSON;  site.py, share.py, brand.py: page shells and images
  live.py            new-final check for the live workflow
  model_cards.py     the Method page's model cards: text, change logs and versions, numbers from artifacts/
artifacts/<league>/  fitted models, backtest, style model and names, runs.json (last training and backtest dates)
history/<league>/    closing lines and pre-kickoff forecasts kept across runs; every team's roster as ESPN listed it,
                     with the first and last day each player was seen (rosters/<season>.parquet, from the daily
                     run); college also bios, drafts, defensive season stats and recruiting classes (one file per
                     year), and NFL careers
docs/                static site: index.html (choose a league), assets/ (shared app), nfl/, cfb/
scripts/site_data.sh publish and fetch the site data (site-data branch)
scripts/prune_cache.sh delete older data caches in the workflows (keeps the two newest per league)
tests/smoke/         browser smoke test of both leagues' views
```
