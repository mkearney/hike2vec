# Player and prospect audit

Written 2026-12-24. This asks the player and prospect models what `research/model_audit.md` asked the game models:
what's missing, what overlaps, what jumps around, whether outliers matter, how the models are tested and tuned, and
whether anything leaks. It covers the draft model, the NFL regular model, the drafted comps, player and defender
values, quarterback return odds, and the Deal rating. The checks are in `research/prospect_audit/`.
`tests/test_prospects.py` and `tests/test_player_values.py` keep the main ones running on every change.

The short version is that the data was the problem again, and this time it broke something. The draft model had learned
who got drafted from who had a birth date on file. This season's players don't have one, so the model expected 57 draft
picks this spring. A usual draft takes 200 of the players it ranks. Now it expects 199. The player values had smaller
problems. The biggest was that they ignored the opponent.

## Missing data

The worst hole was birth dates. ESPN has one for 84 percent of drafted players, 15 percent of the rest, and nobody
still playing in college this season. Age was an input, so any age at all looked like a pro. That flattered the
backtest and sank the live board. Age is out now. So is class, which ESPN only lists as of today. Seasons played and
years since high school cover the same ground.

Next were defenders. College box scores didn't list every defender until 2024 in the FBS and 2026 in the FCS. Players
needed three games to make the table, so a lot of good ones never did. It had 76 percent of drafted players, leaving
out linemen, and only 63 percent of defenders. Nick Bosa, Von Miller, and Aidan Hutchinson's last seasons were all
missing. ESPN's season stat pages have most of them, so now it's 94 and 93 percent.

NFL careers had holes too. From the 2008 to 2021 classes, 1,557 players became NFL regulars, which here means 34 or
more games in their first four seasons. The old table counted 315 of them as busts, and 107 weren't in it. Some had
lost their last college season, like J.J. Watt. Others sat out a year before the draft, like Ja'Marr Chase, or went
undrafted.

College receivers were missing incompletions. The play text left the receiver off about a quarter of them through 2020,
and 68 percent in 2024. Since 2025 it's 6 or 7 percent, which we take to be throwaways. Nobody was charged for the
unnamed ones, so a receiver looked better if the home scorer skipped them. Now they're shared among the receivers thrown
to in that game. The NFL's text is fine. Since 2014 it has named 99.7 percent of the targets in the box scores.

Defender values need the play text to name who made the play. The NFL's names someone on 93 to 97 percent of sacks.
College text named tacklers in only 45 percent of games in 2025, so that season leaves games out. This season it's
nearly all of them.

We had the wrong number of years left on 72 NFL contracts. Most were a year short, like Joe Burrow's and Justin
Herbert's, whose extensions started later than the code assumed. Nine more players have a salary now, and three of them
are first-round picks on a fifth-year option. About 5 percent of players still have none, mostly ones with three games
or fewer.

Some blanks are right. ESPN didn't keep passes defended before 2016, and its FCS pages are nearly empty before 2022.
Those are blank now instead of zero. Tackles for loss came and went over the years, so they're out. The recruiting
class is blank for players no service graded. That's a hint about talent, but one that was there before the draft.

## Values that were wrong

Player values ignored the opponent. That matters most in college, because FCS teams mostly play each other. Ten of this
season's top 25 quarterbacks by Impact were in the FCS. Each play is now compared with what that defense usually
allows, and each level has its own average. To test it, we split every season into odd and even games and predicted one
half from the other. Knowing the defenses cuts the miss by 11 percent for college quarterbacks and 5 for the NFL's.
It's 4 percent for college runners and under 2 for everyone else.

Height, weight, and position are listed as of today, which is a small worry. Players who turn pro get an exact weight,
and college listings usually round to 5 pounds. So 46 percent of drafted players have a weight ending in 0 or 5,
against 63 percent of the rest. Weight is rounded to 5 pounds now, and that hint is gone. The listed positions match
the draft's 98.6 percent of the time, and the weights are a pound heavier on average.

The rest is steady. Of 78 inputs, only the share of games played looks different this season than in the last four. It
used to be blank for most defenders, and blanking it again doesn't change the forecasts.

## Overlapping inputs

There's a lot of overlap. Leaving positions aside, 34 of the 70 inputs are at least 90 percent explained by the others.
Decision trees don't mind that, and a ridge regression splits the weight between twins. It could matter for the ten
weights the Prospects page shows. So we redrew the classes 20 times, and all ten kept the same sign every time.

## Outliers

Small samples are the outliers that matter here. A quarterback can average anything over 40 dropbacks, so every value
is pulled toward a little below average. How hard was set by hand. Now it's whatever best predicts one half of a season
from the other. That's 140 dropbacks' worth in the NFL and 100 in college, down from 250. When earlier seasons pick the
numbers, they still beat the old ones, by 2.4 percent for NFL quarterbacks and 4.8 percent for college ones.

What a backup is worth was set by hand too. Passers behind a team's main one have averaged −0.135 EPA per play in both
leagues, and we had −0.08. So Impact goes up by about 2 points a game for NFL quarterbacks. It drops a little for
runners, since their backups have been about average.

Big plays are fine as they are. Capping each play at 2, 3, or 4 points of EPA changes how well one season tracks the
next by 0.02 at most.

## Splits, tuning, and overfitting

Every draft is predicted by models that saw only earlier ones. The NFL regular model bent that rule. It takes four
seasons to find out who became a regular, but its test trained on every class before the one it predicted. So it
learned from careers nobody could have known about yet. That made its log loss 0.110. With a four-year gap, the same
model scores 0.116.

None of these models had been tuned. `settings.py` tries sets of tree settings and mixes each with a linear model. Then
it lets earlier seasons pick the settings for each later one. It picks small steps, a limit on how many inputs a tree
can choose from at once, and a linear model for 30 to 50 percent of the mix. On those later seasons, log loss drops
from 0.0719 to 0.0698 for who gets drafted, and from 0.124 to 0.116 for who becomes a regular. The miss on where
players get picked drops 1 percent. The models now use settings that score the same as the search's picks, within
0.0004.

The trees memorize some. On the same players, a draft model that has already seen them scores 0.061, and the
season-ahead one scores 0.072. For the regular model it's 0.099 and 0.108. That's why every number here is
season-ahead. Simpler isn't better, though. A linear model alone scores 0.078 on new drafts.

The tackle weight in Defender EPA was picked on the same seasons that graded it. It hardly matters. Anything from zero
to half tracks next season's team defense about as well (0.32 to 0.33).

## The spread of the forecasts

A draft has a fixed number of picks, so the chances should add up to about the same totals every year. The old ones put
3 players a draft in the top 10. Without linemen, the real number is 8. The model now works on a bell curve of picks. It
expects 7 in the top 10, 23 in the first round, 77 in the top 100, and 197 drafted. The real averages are 8, 25, 79, and
200. Each season is also held to a usual draft's total, but that's a small step. Without it, the model expects 201 a
draft, and 211 this spring.

The single chances are close too. Players we gave 28 percent were drafted 31 percent of the time. At 48 percent it was
49, and at 85 it was 90. First-round chances run low for the best players. The ones we gave 27 percent went that high 37
percent of the time. We tried corrections learned from earlier drafts, and none of them fixed it.

The chances of becoming an NFL regular run low. They add up to 88 percent of the real total. Through the class of 2019
it's 94 percent, and for 2020 and 2021 it's 69. Those two classes are odd, probably because the extra COVID year
changed who left and when. Expected games are close. Players we gave 38 games played 40.

Quarterback return odds hold up. Each season's absences were forecast from earlier ones. We said a starter would be
back within two weeks 57 percent of the time, and it was 55. For four weeks it's 67 and 70.

## Leakage

The main test is the blunt one from last time. Pick a season, scramble everything after it, and rebuild the table.
Every input has to come out the same for every season up to then. All 78 do, and so does who's eligible for the draft.
That covers 86,274 player-seasons through 2019 and 48,974 through 2014. They all change in the season after that, so the
test can see a leak. It caught one small one. Recruits were matched on a player's latest listed name and position, which
moved 4 rows. Now it's the first season's.

We also dealt out each season's draft results at random and refit the model. It learned nothing. The AUC averaged 0.47
over 33 tries, where 0.5 is a coin flip.

The scramble can't see something that's only on file as of today. That's how birth dates got through, and it's why age
and class are gone. Height, weight, and position are the only inputs like that left.

## What it all adds up to

These are the 2013 to 2026 drafts, each predicted by models that saw only earlier ones. The first column is the
backtest we published. The second is the same model without birth dates, which is what this season's board really was.

| | Published | Without birth dates | Now |
|---|---|---|---|
| First-round picks in our top 32 | 9.5 | 8.8 | 11.0 |
| Share of a draft in our top 200, without linemen | 44% | 42% | 48% |
| Expected to be drafted (200 really are) | 164 | 94 | 197 |
| Log loss on the same players | 0.0570 | 0.0691 | 0.0583 |
| Order of the drafted players (1 is perfect) | 0.49 | 0.45 | 0.50 |

ESPN's current list is an outside check, since no model sees it. As of December 24, 28 of its top 32 players aren't
offensive linemen. Our top 32 has 18 of them, up from 11.

Player values improve too, mostly in college. There, a quarterback's Value in one season now correlates with the next
one's at 0.49, up from 0.45. In the NFL it's 0.47, up from 0.46.

Scouts are still far ahead. On the players it ranks, ESPN's final board gets the order at 0.83, and ours gets 0.44.
Mixing ours in didn't help in any of 12 drafts. About 12 picks a year outside the offensive line still aren't in our
table. Some sat out their last season. Others had few stats in it, or played below Division I.

One thing we left alone is the Questionable tag. The game forecasts say a quarterback listed that way starts 61 percent
of the time. It was 70 percent from 2016 to 2020 and has been 50 since. There are only about 17 cases a season, and
using just the recent ones barely predicts better.
