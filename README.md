# hike2vec

Football ratings and forecasts: NFL and college. [hike2vec.com](https://hike2vec.com)

## Run

```bash
pip install -r requirements.txt

# NFL by default; add --cfb for college
python -m hike2vec daily       # refresh the season, rebuild site data
python -m hike2vec live        # same, as games finish
python -m hike2vec train       # retrain the models
python -m hike2vec backtest    # season-ahead backtest
python -m hike2vec site        # build the pages
```

## Preview

```bash
scripts/site_data.sh pull
python -m hike2vec site
cd docs && python -m http.server
```

## Where things are

- `hike2vec/`: pipeline and models
- `docs/`: site
- `design/`: [S3 data](design/s3_data.md)
- `research/`: experiments
- `site-data` branch: site data
- [hoop2vec](https://github.com/mkearney/hoop2vec) `bets` branch: betting record

## Data

- [ESPN](https://www.espn.com)
- nflverse
- [Over the Cap](https://overthecap.com)
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu)
- [National Weather Service](https://www.weather.gov/documentation/services-web-api)
- [Meteostat](https://meteostat.net)
- [US Cities Database](https://github.com/kelvins/US-Cities-Database)
