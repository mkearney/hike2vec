# Model audit

Written 2026-12-24. This is a second look at the data and the methods: what's missing, what overlaps, what jumps around,
whether outliers matter, how the models are tested and tuned, and whether anything leaks. It picks up where
`research/review.md` left off. It covers the ratings, the game forecasts, in-game win probability, and WPA, but not the draft
model or the player comps. The checks are in `research/model_audit/`, and `tests/test_leakage.py` keeps the main one running
on every change.

The short version is that the methods held up and the data didn't. Splits, tuning, and leakage were in good shape. But a
lot was missing that shouldn't have been, and field position was wrong on thousands of plays. Fixing all of it moves the
forecasts only a little.

## Missing data

NFL play-by-play was close to complete. One game had no plays (Eagles at Washington, December 20, 2014), and the 2008
season's Super Bowl wasn't there at all. Both exist in the source, and both are in now. In 40 team-games from 2010 to
2014, the starting quarterback was unknown because the text wrote the name some other way ("Alex Smith" instead of
"A.Smith"). Now every starter since 2009 is known. About 100 games from 2008 name no players, and nothing can fix that
from this source. That season only warms up the ratings.

College had real holes. About 2,100 of 27,713 games had no plays, 917 of them since 2014. They weren't missing at
random. A model can tell which games they are from the season, the week, and the two teams (AUC 0.86, where 0.5 is a coin
flip). They're mostly FCS games: 46 percent of games between two FCS teams had no plays in 2008, against 1 percent in 2025.
Games between FBS teams never went over 4 percent.

Many of those weren't really missing. ESPN has a second play feed, and it had at least half the plays for 366 of the 917,
and a full list for 213. The code now tries it whenever a game is 8 or more plays short of its box score. The rest list
only the scoring plays, or nothing. Those lists no longer count toward EPA ratings, since a list of touchdowns makes
every offense look great. The second feed has nothing before 2014 (we asked it about 72 of those games).

The biggest hole was a whole season. Most of the FCS played its 2020 season in the spring of 2021, and the schedule code
never looked there. Those 243 games are in now. Without them, 1,197 of 2021's 3,042 team-games had no rating from the season
before, and a blank was read as an average FBS team. FCS teams with no plays had the same problem. Both now start at the
average for their level.

Some players were missing from plays we did have. The code read "C.J. Stroud" as a short name, with C. for the first name
and J. Stroud for the last, and found nobody. So a college player written that way never got credit for a play. Before 2014,
the kind of pass often ran into the name ("Jeff Vancamp sideline"). And some names just differ. Toledo's quarterback this
season is J.Richter in the plays and John Alan Richter in the box score. Since 2009, that left 581 team-games with no known
starting quarterback, and in 413 more, a backup was taken for the starter. Names now match on initials, on any part of a last
name, or on the number of passes, runs, and catches. From 2009 to 2013, passes with no known passer fell from 7.9 percent to
0.2. Since then, they fell from 1.6 percent to 0.1.

Betting lines had holes too. They don't feed the forecasts, but they're what we grade against. 2024 had none, and 2025 had
about 100 in each league, though ESPN's odds history had them all along. The NFL's lines for 2012 and 2013 named the wrong
favorite in 86 of 534 games, so those now come from nflverse. NFL closing lines are complete for 2012 to 2025, minus four
games. ESPN's agree with nflverse's to about half a point or better, on average, in every season.

That changes one published claim. The README said the closing line beat our forecasts by 0.004 in log loss, in both leagues.
With every season's real closing line, it's 0.009 in the NFL and 0.001 in college.

The NFL's roster value had a quieter hole. It prices each player by a contract's share of the salary cap. The contract file
has no dates, so an extension counts from the season after it's signed. But the file also ends the old contract a year
early. That left the player with no contract in the season between, which counted as the minimum salary. It happened to about
15 players a season, and many are stars: Aaron Donald and Khalil Mack in 2018, Nick Bosa in 2023, and Ja'Marr Chase and Micah
Parsons in 2025. Now the old contract covers that season. The backtest scores the same either way, but this week's Ravens and
Buccaneers each gain 0.4 points.

The other inputs have blanks that should be blank. Roster value starts in 2016, because older weekly rosters list only the
players active on game day, and a forecast wouldn't know those yet. A college team's experience is blank before its first
game, since it counts the players who have played. Recruiting talent is zero for about 70 percent of FCS teams, because
nobody they signed was graded high enough to count. And 86 college games have no weather, mostly at Morehead State, which
has no airport station within 40 miles.

## Values that were wrong

The worst was NFL field position. For plays that don't move the ball, ESPN often lists the wrong distance to the end zone.
Incompletions were off 9 percent of the time in 2014, 19 percent in 2019, and about 80 percent in 2022 and 2023. The yard
line, listed right beside it, is correct. Reading that instead drops bad spots from 7.6 percent of plays to 0.04, checked
against nflverse on 324,689 plays. From 2021 to 2023, our EPA now agrees with nflverse's at a correlation of 0.98, up from
0.77. A typical quarterback's season moves by 0.02 EPA per dropback, and the most by 0.10.

Win probability added moves more, because it adds up small changes. A typical quarterback's season moves by 0.1 wins. Josh
Allen's 2022 moves the most, from 1.9 wins to 1.5. The new numbers are better. On quarterbacks' plays in 2022, the
correlation with nflverse's own version goes from 0.72 to 0.93.

College had two like it. Kickoffs were listed as first and ten at the kicker's own 35, 105,831 of them. That made a first
down there look a point worse than it is. It also told the win probability model that the wrong team got the opening kickoff
in most games. And goal to go was listed as 0 yards on about 125,000 plays, which priced them as if a yard didn't matter.

Nineteen NFL games were played somewhere else without a neutral-site flag: London, Toronto, and games moved by snow, fires,
a hurricane, and COVID rules. They're marked by distance from the home stadium now.

Scales are steady otherwise. Across seasons, no input's spread changes by more than 1.6 times in the NFL or 2 in college.
Expected points do drift: the NFL's are 0.1 to 0.2 too high before 2014 and 0.1 to 0.2 too low since 2020. That cancels
out in the ratings, which only compare teams in the same season.

## Overlapping inputs

An input's variance inflation says how much of it the other inputs already cover. Over 10 is a lot. In the NFL, Elo and the
margin rating are at 12 and 14, and they're 0.96 correlated. Everything else is under 3. Redraw the training seasons 200
times and no rating's weight changes sign.

College was worse. It had eight ratings for this season's and last season's points and EPA, at 21 to 47 before these fixes
and 52 to 82 after. Their weights fought each other: last season's EPA got −3.0 points and its twin got +2.1. Keeping only
last season's EPA scores the same as all eight (0.4886 both ways, interval −0.0003 to +0.0002). The highest is now 12, and no
rating changes sign.

None of this hurt a forecast, since the inputs move together. It matters for reading one weight by itself, which the site
never does. The Matchups page adds all the strength ratings into one bar. The quarterback inputs, which do get changed on
their own when a starter is out, are at 2.8 or less.

## Outliers

Blowouts are real, and the models handle them. The biggest misses since 2012 are games like Lindenwood 64, St. Thomas 0.
Misses follow a bell curve almost exactly: 4.7 percent are more than two standard deviations out in college and 5.5 in the
NFL, where a bell curve has 4.6. We tried capping margins at 21, 28, and 35 points, dropping the games the model missed by
the most, and a loss that forgives big misses. None of them changes log loss by more than 0.0003 in either league, which
is inside the noise. The most any one game pulls on its own forecast is 8 percent.

The outliers that did matter were bad data. Nineteen of the 37 college team-games past one EPA per play came from lists that
had only the scoring plays.

## Splits, tuning, and overfitting

Every published number is season-ahead. A model fit on 2009 to 2018 forecasts 2019, then one fit through 2019 forecasts
2020, and so on. A random split would be wrong here, since it trains on games played after the ones it's tested on. Within a
season, a game's inputs only use what came before it.

The ridge penalty is picked by leave-one-out cross-validation on the training seasons. A search that respects time order
picks other penalties and forecasts the same (12.98 points against 12.97 in the NFL). Anything from 0.1 to 300 is within
0.02.

The models barely overfit. On the same games, a linear model that has already seen them misses by 12.94 points in the NFL,
and the season-ahead one misses by 12.97. In college it's 15.65 and 15.67. That's what you'd expect from 11 and 17 inputs
on thousands of games.

The neural network stops training when its error on a held-out 15 percent of games stops falling. That split had a flaw.
Each game goes in twice, once from each side, so a game's mirror image could be on both sides of the split. Splitting by
whole games stops it sooner (after 28 passes instead of 53 in college), and the forecasts come out the same. Its share of
the blend is zero anyway.

The in-game model averages a set of decision trees with an eight-number formula. The trees memorize a little. On NFL plays
they've already seen, they score 0.4430, and on a new season they score 0.4516. The formula barely does (0.4476 and 0.4486),
which is part of why averaging the two helps. The trees' settings were never searched, so `ingame.py` changes them one at a
time. It also changes the formula's share of the average. Nothing it tries improves the score by more than 0.0001.

The settings behind the ratings are the soft spot. How fast Elo moves, how much carries over between seasons, and 16 others
were picked by people looking at this same backtest. `settings.py` draws random sets of them. In the NFL, ours beats all 400
sets, and the whole range from best to worst is only 0.6169 to 0.6210. In college it beats 99 percent of 200. Then the script
lets earlier seasons pick the settings for each season from 2017 on. In the NFL, that scores 0.6186 against our 0.6163. So
the backtest flatters us by about 0.002 there.

College goes the other way. The search picks the same set every year, and it scores 0.4940 against our 0.4944. In 2026, it's
0.4989 against 0.5013. Over all ten seasons that's 0.0006 better than ours (0.0001 to 0.0011). So college's settings don't
flatter us, and a proper search has a little to gain. That search came next. It gained 0.003, and college uses its settings
now (`research/college_settings.md`).

2026 is the cleaner test of ours, since nothing was picked on it. They still beat most random sets there (64 percent in the
NFL and 74 in college), but no longer nearly all of them.

## The spread of the forecasts

The forecasts look the way they should. For every point we forecast, teams win by 1.01 points in the NFL and 0.99 in
college. Our forecasts spread out about as much as the closing line does: 6.0 points against 5.9 in the NFL, and 15.8
against 15.6 in college. Sort games by win probability into tenths, and the average gap between forecast and result is 1.5
points in the NFL and 0.5 in college. Luck alone would make it 1.6 and 0.7.

## Leakage

The main test is blunt. Pick a date, replace every score, play, and box score from then on with noise, and let the pipeline
rebuild its inputs. Every earlier game's inputs have to come out exactly the same. `leakage.py` does that.

The first runs caught two small leaks, both in the quarterback numbers. Passers were measured against the whole season's
league average, so a September game knew a little about December. That was worth 0.05 points at most. And a team's usual
quarterback play counted what an old starter of theirs did for someone else earlier the same day, or even at the same
hour. That moved 305 NFL team-games since 2008, the most by 0.3 points. Both are fixed. Now all 47 inputs match for every
earlier game, and for the games on the first scrambled day, on four NFL dates (up to 4,839 earlier games) and two college
dates (up to 24,143).

The test can't see leaks that come in through a fitted model, so those were checked one at a time. Expected points are fit on
every season, including the ones being tested. Fitting them only on seasons through 2016 and scoring 2017 to 2025 changes
log loss by 0.0002 in the NFL (−0.0002 to +0.0005) and by less than 0.0001 in college. Total QBR's opponent adjustment might
use full seasons. Dropping QBR altogether changes nothing (0.6176 both ways). And a model trained on shuffled results learns
nothing: it misses by 14.46 points, the same as always guessing a tie.

The last review listed two more small ones, and neither is a problem. An NFL team with no roster value takes its season's
average. Since 2016, that's only 14 early games of 2016 where neither team has one, so it cancels out. And a passer counts
as a quarterback by career dropbacks, future ones included. That only stands in for the position, which everyone knows
before the game.

The backtest does know one thing that a forecast made days early might not: who starts at quarterback. The closing line
knows it too. Weather inputs are the forecast from the day before, out of an archive, not what happened.

`tests/test_leakage.py` runs the scramble on a made-up league with every change to the code. It fails if you put either
leak back, or let a rating include the game's own week.

## What it all adds up to

These are the same games before and after, each forecast by models that saw only earlier seasons. Lower is better.

| | NFL before | NFL after | College before | College after |
|---|---|---|---|---|
| Log loss, 2012 to 2025 | 0.6179 | 0.6176 | 0.4878 | 0.4869 |
| Margin miss, in points | 13.04 | 13.03 | 15.72 | 15.70 |
| Total miss, in points | 13.42 | 13.40 | 16.60 | 16.60 |
| In-game log loss, 2016 to 2025 | 0.4492 | 0.4489 | 0.3572 | 0.3551 |
| Log loss, 2026 | 0.5982 | 0.6004 | 0.5006 | 0.5013 |

College gets a little better, both before a game (−0.0017 to −0.0001) and during it (−0.0032 to −0.0009). The NFL's gain
is small enough to be luck (−0.0009 to +0.0004). So is the loss in 2026 in both leagues. The numbers built from single plays
change more, and they're better.

Two things change downstream. Closing lines for more games moved the slopes behind the simulated bets. NFL totals went
from 0.06 to 0.18 (standard error 0.09), so those bets will start to show up. Replayed on past seasons they went 153-154,
which loses money. And win probability added changes enough to reorder close seasons: three of the top 30 since 2013 are
new.

Some holes can't be filled. From 2009 to 2013, 866 college games still have no plays. Since 2014, 49 have none, and 580 more
list little but the scoring plays. More than 90 percent of all these are between two FCS teams, and none are from 2026. A few
box scores leave out the quarterback, and those starters are still unknown.
