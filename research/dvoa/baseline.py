"""The current models' season-ahead backtest on build.py's table, to compare against (matches the stored
artifacts/nfl/backtest.pkl to a correlation of 0.99997).
usage: python research/dvoa/baseline.py base.pkl bt_base.pkl"""
import os, sys, pickle
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hike2vec import model

T = pickle.load(open(sys.argv[1], "rb"))["T"]
bt, _ = model.add_blend(model.backtest(T, 2025))
bt.to_pickle(sys.argv[2])
y = model.outcome(bt["margin"])
print({k: round(float(model.log_loss(y, model.prob(bt[k], bt["sigma"])).mean()), 4) for k in ("linear", "blend", "elo", "kalman")})
