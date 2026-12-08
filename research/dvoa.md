# A home-built DVOA

Written 2026-12-08. DVOA is Football Outsiders' team rating, now kept by FTN. It grades every play against the
league average for the same situation, then adjusts for the opponent. The formula is proprietary, but the public
descriptions are detailed enough to build a close cousin. This note builds one for the NFL from our play-by-play and
tests whether it makes the forecast better. It doesn't. The code is in `research/dvoa/`.

## How it's built

There are four steps. The first gives every pass and run a success value. A play is a success if it gains 45
percent of the yards to go on first down, 60 percent on second, and all of them on third or fourth. A success is
worth 1. It gets 0.075 more for each yard past the mark (up to 40 yards), 0.3 more for a first down, and 1 more for a
touchdown. An interception costs 3.75. Every fumble costs 1.8, whoever recovers it, because recoveries are close to
random. That's the 3.3 a lost fumble costs times the 55 percent of fumbles the defense recovers. These numbers come
from a regression of EPA on the same pieces, fit on 2008 to 2011 only, then scaled so a plain success is 1.

The second step sets the baseline. A boosted-tree model predicts a play's success value from down, distance, field
position, the score margin, time left in the game, and the half. Each season's baseline is fit only on earlier
seasons, so nothing leaks from the future. The score and clock matter here. A 6-yard run while down 20 in the fourth
quarter is graded against what offenses usually get in that spot.

The third step takes each play's value minus its baseline and averages it per team and game. That's value over
average, for the offense, and the same plays seen from the defense's side.

The fourth step adjusts for the opponent. It uses the same weighted ridge regression as the site's adjusted points
and EPA. Each team gets an offense and a defense number, plus a home field term, solved before every week from that
season's games so far. Games count less as they get older, with a four-week half-life. Ratings are shown as a percent
of the league's average success value per play, like DVOA. A special teams piece uses EPA on punts and field goals,
and for kickoffs the receiving team's expected points at its first snap, each compared with the average kick of its
type in earlier seasons.

The 2025 ratings pass a smell test. Seattle is first at +31 percent (+9 offense, −21 defense), then the Rams, New
England, Jacksonville, and Buffalo. The Jets are last at −36 percent.

## How it compares with the site's ratings

Across team-seasons from 2008 to 2025, the season-final rating correlates 0.91 with adjusted EPA, 0.88 with adjusted
points, and 0.82 with adjusted success rate. It's about as stable from one year to the next as the others (0.38,
against 0.36 to 0.38). A rating taken before week 10 predicts a team's average margin over the rest of the season
about as well as adjusted points do (correlation 0.494 against 0.499; EPA is 0.492).

Then each rating went into its own season-ahead model: this season's rating, last season's, both scaled by games
played, and home field. Each season's fit and win probability spread come only from earlier seasons. Log loss scores
the win probabilities; lower is better, and a coin flip scores 0.693. 2012 to 2025, 3,829 games.

| Rating alone | Log loss | Weeks 1 to 4 | Weeks 5 to 13 | Week 14 on | Picks the winner |
|---|---|---|---|---|---|
| Kalman rating | 0.6311 | 0.6485 | 0.6285 | 0.6217 | 64.7 percent |
| Elo | 0.6315 | 0.6464 | 0.6299 | 0.6224 | 64.6 percent |
| Adjusted points | 0.6359 | 0.6608 | 0.6300 | 0.6258 | 64.1 percent |
| Adjusted EPA | 0.6389 | 0.6591 | 0.6364 | 0.6270 | 63.1 percent |
| DVOA, eight-week half-life | 0.6389 | 0.6616 | 0.6369 | 0.6242 | 63.1 percent |
| DVOA plus special teams | 0.6390 | 0.6663 | 0.6338 | 0.6260 | 62.8 percent |
| DVOA | 0.6403 | 0.6657 | 0.6369 | 0.6257 | 62.8 percent |
| Adjusted success rate | 0.6524 | 0.6645 | 0.6545 | 0.6394 | 61.7 percent |

DVOA lands next to adjusted EPA. The gap between them is 0.0014, and its interval runs from −0.0032 to +0.0063.
Both trail adjusted points, and all three trail Elo and the Kalman rating, which carry ratings over from last
season. From week 14 on, DVOA edges adjusted points and EPA, but it still trails Elo and the Kalman rating.

## As an input to the forecast

The real test adds the rating to the NFL linear game model, the same way adjusted points and EPA go in: the
difference in net rating, this season and last, each also scaled by games played. The blend is rebuilt season-ahead.
The baseline is the current model rebuilt from the same cached data. It matches the stored backtest (its predicted
margins correlate 0.99997) and scores 0.6193. Negative changes are better. The interval resamples whole seasons.

| Change | Log loss change | 95% interval | Seasons better | With a closing line |
|---|---|---|---|---|
| Add DVOA | −0.0002 | −0.0014 to +0.0010 | 9 of 14 | −0.0002 |
| Add DVOA and special teams | −0.0004 | −0.0015 to +0.0007 | 9 of 14 | −0.0005 |
| Add DVOA, pass and run split | 0.0000 | −0.0016 to +0.0015 | 7 of 14 | +0.0002 |
| Add DVOA, baseline without score and clock | −0.0003 | −0.0015 to +0.0010 | 9 of 14 | −0.0003 |
| Add DVOA, lost fumbles only | −0.0003 | −0.0016 to +0.0011 | 9 of 14 | −0.0001 |
| Add DVOA, eight-week half-life | −0.0002 | −0.0014 to +0.0010 | 8 of 14 | −0.0002 |
| Add DVOA, no half-life | 0.0000 | −0.0011 to +0.0011 | 8 of 14 | 0.0000 |
| Add special teams only | 0.0000 | −0.0008 to +0.0008 | 6 of 14 | −0.0001 |
| DVOA in place of EPA | −0.0005 | −0.0019 to +0.0008 | 9 of 14 | −0.0005 |
| Drop EPA, add nothing | −0.0007 | −0.0012 to 0.0000 | 9 of 14 | −0.0007 |

No version helps by more than the noise. Taking out the score and clock baseline, or counting only lost fumbles,
moves the result by 0.0001. The model already has adjusted points and EPA, and DVOA correlates about 0.9 with both,
so there's little left for it to add.

The last two rows point at something else. Swapping DVOA in for EPA looks like a small gain, but dropping EPA and
adding nothing does slightly better. So the gain comes from taking EPA out, not from DVOA. The EPA terms may not be
earning their place in the linear model, with adjusted points, Elo, and the Kalman rating already in it. That's a
separate test with its own risk of chasing noise, and this note doesn't change the model.

## Running it

The data is the cached NFL summaries, pulled with `scripts/s3_data.sh pull nfl`. Then, from the repository root:

```bash
python research/dvoa/build.py /tmp/dvoa/base.pkl          # model table and plays with EPA (about 2 minutes)
python research/dvoa/baseline.py /tmp/dvoa/base.pkl /tmp/dvoa/bt_base.pkl
python research/dvoa/ratings_build.py /tmp/dvoa/base.pkl /tmp/dvoa/dv.pkl   # success values, baselines, ratings
python research/dvoa/evaluate.py /tmp/dvoa/base.pkl /tmp/dvoa/dv.pkl /tmp/dvoa/bt_base.pkl
python research/dvoa/describe.py /tmp/dvoa/base.pkl /tmp/dvoa/dv.pkl
```

`research/dvoa/results.json` has every number in the tables, with season-by-season changes.
