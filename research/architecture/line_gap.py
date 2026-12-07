# Run from the repo root: PYTHONPATH=. python research/architecture/line_gap.py
import numpy as np, pandas as pd
from scipy.stats import norm
for L,LS in (('nfl',None),('cfb',None)):
    b=pd.read_pickle(f'artifacts/{L}/backtest.pkl'); b['home_line']=pd.to_numeric(b.home_line,errors='coerce')
    x=b[b.home_line.notna()].copy()
    import json; LS=json.load(open(f'artifacts/{L}/backtest.json'))['line_sigma']
    y=np.where(x.margin>0,1.,np.where(x.margin<0,0.,.5))
    f=lambda p: -(y*np.log(np.clip(p,1e-4,1))+(1-y)*np.log(np.clip(1-p,1e-4,1)))
    x['g']=f(norm.cdf(x.blend/x.sigma))-f(norm.cdf(-x.home_line/LS))
    x['ab']=pd.cut(x.home_line.abs(),[-1,3,7,14,24,99])
    x['dis']=pd.cut((x.blend+x.home_line).abs(),[-1,1.5,3,5,8,99])
    print(L,'line sigma',LS,'total gap',x.g.mean().round(4))
    print(' by |line|:', x.groupby('ab',observed=True).g.agg(['mean','size']).round(4).T.to_dict())
    print(' by |model-line|:', x.groupby('dis',observed=True).g.agg(['mean','size']).round(4).T.to_dict())
    print(' by season:', x.groupby('season').g.mean().round(4).to_dict())
    print(' playoff/post:', x.groupby('stype').g.agg(['mean','size']).round(4).T.to_dict())
