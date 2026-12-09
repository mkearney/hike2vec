# Weather and stadiums

Written 2026-12-05. The question was whether weather and stadium type change football games, whether that differs by
team and by player, and whether any of it should go into the models. The code is in `research/weather/`, and the
shipped parts are in `hike2vec/weather.py`.

## The data

Every NFL and Division I college game since 2008 gets its venue's roof and elevation and the weather over the first
three and a half hours after kickoff. The roof comes from ESPN's indoor flag (fixed for SoFi Stadium and the old
Giants Stadium). Retractable roofs count as indoor, since they close in bad weather. The weather comes from the
nearest airport station within 40 miles (the Iowa Environmental Mesonet's archive of ASOS reports), and the next
nearest when a station has a gap. That gives the mean temperature, mean wind, and whether any report showed rain or
snow.

Station positions and elevations come from the archive's own station lists, keeping US stations that have reported
since before the 2008 season. A first version used a general-purpose station list instead. It placed 65 US airports up
to 30 miles from where they are and left out others, like Baton Rouge's and Laramie's. That cost LSU its weather and
put Wyoming on a mountaintop station at 8,400 feet.

In the NFL, 3,591 of 5,076 games since 2008 were in the open air and 1,482 were indoors. Three outdoor games have no
station record and get the venue's normal weather instead. In college, 26,202 of 27,669 games were outdoors, and 222 of
those (under 1 percent) have no station record, mostly Morehead State's and some of BYU's.

Airport readings aren't stadium readings. Against the NFL gamebooks' own kickoff numbers, the station temperature
matches closely (correlation 0.98, 0.1 degrees warmer on average). Wind matches less well (correlation 0.70). An
airport is flat and open, and a stadium bowl blocks some wind, but the averages are about the same (8.6 and 8.4 mph).

Each station's normal weather by week of the season and kickoff time of day comes from the same archive, 2008 to
2025. The normals stand in for weather in two places: a team's home climate, and games too far off for a forecast.

## Weather moves scoring

Scoring is where weather shows up. Here are NFL games since 2009, with the total points and how far that
landed from what the two teams' strength alone predicts (the totals model fitted without weather).

| Conditions | Games | Total points | Against strength alone |
|---|---|---|---|
| Indoors | 1,353 | 47.5 | +1.6 |
| Outdoors, wind under 10 mph | 2,176 | 45.6 | +0.1 |
| Outdoors, wind 10 to 15 mph | 803 | 43.0 | -2.5 |
| Outdoors, wind 15 to 20 mph | 225 | 42.2 | -2.9 |
| Outdoors, wind 20 mph or more | 73 | 39.9 | -5.2 |
| Outdoors, rain | 388 | 41.6 | -3.4 |
| Outdoors, under 25 degrees | 112 | 43.6 | -2.7 |

Fitted together, holding team strength fixed, each 10 mph of wind above 5 costs about 4 points of combined scoring.
Rain costs about 3.5. Each 10 degrees below 45 costs about 1.3. Snow, heat, and elevation don't add much once wind and
rain are in.

That makes a better totals model. In the season-ahead backtest (3,829 games, 2012 to 2025), the error of the
predicted total drops from 13.67 points to 13.57. The 95 percent interval on the change in squared error is -4.3 to
-1.1, so it's clear of zero.

The live site can't know the weather a game will have, only a forecast of it. Two checks bracket what that costs. With
forecast-sized errors added to the observed weather (temperature off by 3 degrees on average, wind by 3.5 mph, and
rain and snow pulled a third of the way toward the normal chance), the error is 13.60, still clear of zero (-3.6 to
-0.3). With only each venue's normal weather for that date, the error is 13.65 and the interval crosses zero. So a
forecast keeps most of the gain, and normals keep little.

## In the NFL, it barely moves who wins

The theory has a clean version: a team used to warm weather or a dome should do worse in the cold, and a team built
on passing should lose more of its edge in the wind. The signs mostly point that way. The effects are small, and none
of them makes the forecasts better.

Each idea below was added to the linear game model and graded season-ahead against the same model without it. Lower
log loss is better, and the baseline is 0.6175.

| Added to the linear model | Change in log loss | 95% interval | Seasons better |
|---|---|---|---|
| Game weather (roof, cold, heat, wind, rain, snow, elevation) | +0.0017 | -0.0002 to +0.0036 | 4 of 14 |
| Cold and heat shock: how far the game is from each team's home normal | +0.0004 | -0.0008 to +0.0015 | 7 of 14 |
| Dome team playing outdoors | +0.0006 | +0.0002 to +0.0010 | 4 of 14 |
| Dome team playing outdoors in bad weather | +0.0008 | -0.0006 to +0.0020 | 5 of 14 |
| Altitude above the team's home | +0.0001 | -0.0006 to +0.0007 | 6 of 14 |
| Turf or grass the team doesn't play on at home | -0.0001 | -0.0010 to +0.0007 | 6 of 14 |
| Wind times each team's passing and running edge | +0.0000 | -0.0009 to +0.0009 | 6 of 14 |
| Bad weather times the quarterback gap | +0.0001 | -0.0007 to +0.0011 | 9 of 14 |
| All the familiarity terms together | +0.0004 | -0.0012 to +0.0020 | 6 of 14 |

The matchup network, which can find interactions the linear model can't, did no better. Game weather as context
changed its log loss by +0.0016 (+0.0001 to +0.0030), and each team's climate shock, dome, altitude, and turf
terms by +0.0003 (-0.0019 to +0.0027).

The fitted effects mostly point the way the theory says. A team loses about 0.4 points for every 10 degrees colder
than its home normal. In the wind, a running edge counts for more and a passing edge for less. The home team at Denver
gets about 2 points more than the model's usual home edge. Each is small next to the 13.5-point spread of NFL results,
and the season-ahead test can't tell them from noise.

The site's own backtest residuals tell the same story. Positive numbers are points better than the site's
season-ahead forecast, from the named team's side.

| Group | Games | Against the forecast | Against the closing line |
|---|---|---|---|
| Home team, outdoors under 35 degrees | 278 | +0.9 (se 0.7) | +0.5 |
| Dome team visiting, outdoors under 35 degrees | 68 | -0.7 (se 1.4) | -0.3 |
| Warm-weather visitor, outdoors under 35 degrees | 29 | -3.3 (se 2.2) | -1.0 |
| Visitor playing 20+ degrees colder than its home normal | 424 | -0.7 (se 0.6) | -0.7 |
| Dome team visiting, any outdoor game | 810 | +0.1 (se 0.5) | +0.3 |
| Visitor from under 2,000 feet playing at 4,000+ | 121 | -2.1 (se 1.1) | -0.7 |

Every cold-weather group leans the expected way, and the closing line misses in the same direction by a little less.
None is more than two standard errors from zero. A warm-weather team in the cold has played only 29 such games in 17
seasons.

Adding the pregame expected total to the in-game win probability didn't help either. In a low-scoring game a lead
should be safer, so the trees got the season-ahead expected total, with and without weather. Log loss per play went
from 0.4548 to 0.4559 without weather and 0.4549 with it (intervals -0.0020 to +0.0032).

## Teams and quarterbacks don't have their own weather effects

If some teams or players handle weather better, a team's (or quarterback's) bad-weather edge in one half of its games
should predict its edge in the other half. It doesn't.

Quarterbacks as a group do worse in bad weather, measured as EPA per dropback beyond what the opponent allows. Wind of
15 mph or more costs 0.070, and rain or snow 0.077. But each quarterback's own drop is noise: across 22 to 77
quarterbacks with enough games, the split-half correlation runs from -0.12 to +0.11, and the spread across random
splits is just as wide.

Teams are the same. Using the site's own season-ahead residuals, with each team-season's home and road games
centered apart (so a team's own home edge or a bad season doesn't count as a weather effect), each team's result in
cold, windy, or wet games beyond the forecast correlates with the other half of its games at -0.09 to +0.08. From one
season to the next it's -0.36 to +0.04, on small samples.

So the weather effects that exist are league-wide, and a per-team or per-player adjustment would only add noise.

## College

College has about five times as many games, a wider spread of climates, and more mismatched teams. The same
tests ran on 20,425 games (season-ahead, 2012 to 2025).

Weather moves college scoring the same way, a little less per mph.

| Conditions | Games | Total points | Against strength alone |
|---|---|---|---|
| Indoors | 1,332 | 56.2 | +1.0 |
| Outdoors, wind under 10 mph | 16,997 | 54.8 | +0.5 |
| Outdoors, wind 10 to 15 mph | 4,701 | 53.1 | -1.0 |
| Outdoors, wind 15 to 20 mph | 1,299 | 50.9 | -3.2 |
| Outdoors, wind 20 mph or more | 357 | 50.1 | -4.3 |
| Outdoors, rain | 2,413 | 51.9 | -2.5 |
| Outdoors, snow | 157 | 48.8 | -5.2 |

Each 10 mph of wind above 5 costs about 2.7 points, rain about 2.3, and snow about 3.6. Hot games score a little
more (2.3 points per 10 degrees above 80). The totals model's error drops from 16.85 to 16.78 (change in squared error
-2.9 to -1.4). With forecast-sized errors it's 16.81 (-2.1 to -0.6), and with normals only 16.84 (-0.8 to +0.1).

Unlike the NFL, two of the margin ideas also helped a little on their own. Baseline log loss is 0.4975.

| Added to the linear model | Change in log loss | 95% interval | Seasons better |
|---|---|---|---|
| Game weather (roof, cold, heat, wind, rain, snow, elevation) | +0.0001 | -0.0003 to +0.0005 | 7 of 14 |
| Cold and heat shock | -0.0003 | -0.0007 to 0.0000 | 9 of 14 |
| Dome team playing outdoors | 0.0000 | 0.0000 to +0.0001 | 5 of 14 |
| Altitude above the team's home | +0.0001 | -0.0001 to +0.0002 | 6 of 14 |
| Turf or grass the team doesn't play on at home | 0.0000 | 0.0000 to 0.0000 | 10 of 14 |
| Wind times each team's passing and running edge | -0.0004 | -0.0007 to 0.0000 | 9 of 14 |
| Bad weather times each team's passing and running edge | -0.0003 | -0.0007 to +0.0001 | 8 of 14 |
| Bad weather times the quarterback gap | 0.0000 | 0.0000 to +0.0001 | 7 of 14 |

Those two were picked as the best of about ten tries, so the same backtest can't fully vouch for them. Three things
make them more than luck. Both are what the theory predicted before the test, and both lean the same way in the NFL.
Together they gain -0.0007 (-0.0012 to -0.0003). And the site's own residuals show the cold effect without any model
fitting: a college visitor playing 20 or more degrees colder than its home normal does 1.2 points worse than the
site's forecast (941 games, se 0.6), and 1.7 points worse than the closing line.

| Group (college) | Games | Against the forecast | Against the closing line |
|---|---|---|---|
| Home team, outdoors under 35 degrees | 531 | +1.1 (se 0.7) | +0.8 |
| Warm-weather visitor, outdoors under 35 degrees | 61 | -2.6 (se 2.1) | -4.1 |
| Visitor playing 20+ degrees colder than its home normal | 941 | -1.2 (se 0.6) | -1.7 |
| Dome team visiting, any outdoor game | 716 | +0.6 (se 0.6) | +0.4 |
| Visitor from under 2,000 feet playing at 4,000+ | 697 | -0.9 (se 0.6) | -1.0 |

The live site doesn't know a game's weather, so the real test uses what it would have. Trained on observed weather and
graded on forecast-sized errors, the pair still gains -0.0005 (-0.0010 to 0.0000, 10 of 14 seasons). Added to the
site's blended forecast at the linear model's share, log loss goes from 0.4971 to 0.4966 (-0.0008 to -0.0001, 10 of
14 seasons). Predicted margins move 0.4 points on average. For games more than a week off, which get the venue's
normal weather, the gain is about -0.0004 (-0.0008 to 0.0000).

The fitted effects: a team loses about 1 point for every 10 degrees colder than its home normal, and heat doesn't
matter. In the wind, a passing edge counts for less and a running edge for more. A team's passing edge here is its
passing offense minus its passing defense, against the same for its opponent, in EPA per pass play. A typical edge of
0.2 gives back about 1.4 points in a 25 mph wind, and a running edge of 0.1 per run gains about as much.

The matchup network again didn't find them on its own: game weather changed its log loss by +0.0006 (0.0000 to
+0.0012), and team climate by -0.0001 (-0.0010 to +0.0008).

Players and teams look like the NFL. College quarterbacks lose 0.046 EPA per dropback in wind of 15 mph or more and
0.051 in rain or snow. Too few play enough cold or windy games for a split-half test, and in rain or snow the
correlation is +0.05 across 25 quarterbacks. A team's bad-weather results beyond the forecast are faintly consistent
across the whole period (+0.10 across 257 teams, with home and road centered apart, and the same with the new inputs
in the forecast). But a team's bad-weather edge in one season says nothing about the next (+0.02 across 1,303
team-seasons), so it isn't something a forecast can use.

## What shipped

Three things changed on the site.

The totals model in both leagues takes the conditions as inputs: roof, temperature, wind, rain, snow, and elevation.
It turns a game's predicted margin into predicted final scores, so those move with the weather. A finished game uses
the weather the nearest station recorded. (Since December 2026 a finished game's inputs are the forecast made the
day before, so the models learn only what a forecast could know; `research/review.md`. The site still shows what was
recorded.) A game in the coming week uses the hourly forecast for its kickoff window.
A later game, or one outside the US, uses the venue's normal weather for that date and time of day.

The college linear game model adds the two weather inputs above: each team's cold or heat shock against its home
normal, and the wind times each side's passing and running edges. The NFL models are unchanged, and so are the
matchup network and the in-game win probability. The Matchups page and the season simulations play made-up games with
no weather, so for them the new inputs are zero.

Game pages show the conditions: "Indoors," or the temperature, wind, and chance of rain or snow at kickoff. Game cards
flag upcoming outdoor games with strong wind, freezing or very hot temperatures, or a good chance of rain or snow.

Nothing gives a team or a player its own weather adjustment. The tests found no stable one to give.
