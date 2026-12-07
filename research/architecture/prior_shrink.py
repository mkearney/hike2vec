# Run from the repo root: PYTHONPATH=. python research/architecture/prior_shrink.py nfl|cfb (uses artifacts/<league>/backtest.pkl only)
# Proxy test on scores only: early-season ratings shrunk toward zero (prior as a separate input, like today)
# vs shrunk toward last season's rating. Margin-only ridge, home field as one shared term.
import sys, numpy as np, pandas as pd
from scipy.stats import norm
L=sys.argv[1]
b=pd.read_pickle(f'artifacts/{L}/backtest.pkl')
b=b.sort_values(['season','wk']).reset_index(drop=True)
GP=12.0
def solve(d, teams, lam, prior):
    idx={t:i for i,t in enumerate(teams)}; T=len(teams); n=len(d)
    X=np.zeros((n,T+1)); r=np.arange(n)
    X[r,d.a_team.map(idx).values]=1; X[r,d.b_team.map(idx).values]=-1; X[:,T]=1
    p0=np.r_[np.array([prior.get(t,0.0) for t in teams]),0]
    A=X.T@X; pen=np.full(T+1,lam); pen[T]=1e-6; A[np.diag_indices_from(A)]+=pen
    y=d.margin.values - X@p0
    beta=np.linalg.solve(A,X.T@y)+p0
    return {t:beta[i] for t,i in idx.items()}
rows=[]
finals={}
lamA=float(sys.argv[2]) if len(sys.argv)>2 else 3.0
for S,d in b.groupby('season'):
    teams=sorted(set(d.a_team)|set(d.b_team))
    prev=finals.get(S-1,{})
    for k in (0.4,0.6,0.8):
        pass
    for w in sorted(d.wk.unique()):
        past=d[d.wk<w]; cur=d[d.wk==w]
        gp=pd.concat([past.a_team,past.b_team]).value_counts()
        rA=solve(past,teams,lamA,{}) if len(past) else {}
        out=dict(season=S,wk=w)
        res={}
        for lamB in (3.0,6.0,12.0):
            for k in (0.5,0.7):
                pr={t:k*v for t,v in prev.items()}
                res[(lamB,k)]=solve(past,teams,lamB,pr) if len(past) else pr
        for _,g in cur.iterrows():
            ga=(gp.get(g.a_team,0)+gp.get(g.b_team,0))/2/GP; ga=min(ga,1)
            row=dict(season=S,wk=w,event_id=g.event_id,margin=g.margin,g=ga,
                     rA=rA.get(g.a_team,0)-rA.get(g.b_team,0), pA=prev.get(g.a_team,0)-prev.get(g.b_team,0),
                     linear=g.linear, blend=g.blend, sigma=g.sigma)
            for (lb,k),r in res.items(): row[f'B_{lb}_{k}']=r.get(g.a_team,0)-r.get(g.b_team,0)
            rows.append(row)
    f=solve(d,teams,lamA,{}); finals[S]=f
t=pd.DataFrame(rows)
y=np.where(t.margin>0,1.,np.where(t.margin<0,0.,.5))
def ll(p): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
from hike2vec.model import fit_sigma
def ahead(Xf):
    X=Xf(t); pred=np.full(len(t),np.nan); sig=np.full(len(t),np.nan)
    for S in sorted(t.season.unique()):
        tr=((t.season<S)&(t.season>t.season.min())).values; te=(t.season==S).values
        if tr.sum()<300: continue
        beta=np.linalg.lstsq(X[tr],t.margin.values[tr],rcond=None)[0]
        pr=X[tr]@beta; s=fit_sigma(pr,t.margin.values[tr]); pred[te]=X[te]@beta; sig[te]=s
    return norm.cdf(pred/sig)
one=np.ones(len(t))
A=ahead(lambda t: np.c_[t.rA,t.pA,t.g*t.rA,t.g*t.pA,one])
m=~np.isnan(A); wkb=pd.cut(t.wk,[0,2,4,8,13,30]).values
def show(name,p):
    l=ll(p); d=pd.Series((l-ll(A))[m]).groupby(wkb[m],observed=True).mean().round(4)
    print(f'{name:22s} ll {l[m].mean():.4f}  vs A by week {d.to_dict()}')
show('A (today-style)',A)
for c in t.columns:
    if c.startswith('B_'):
        show(c, ahead(lambda t,c=c: np.c_[t[c],one]))
        show(c+'+gA', ahead(lambda t,c=c: np.c_[t[c],t.g*t.rA,one]))
print('--- stacked with the real linear model (season-ahead OLS on margin, then sigma)')
base=ahead(lambda t: np.c_[t.linear])
print('linear recalibrated     ll', ll(base)[m].mean().round(4), ' stored blend', ll(norm.cdf(t.blend/t.sigma))[m].mean().round(4))
for c in ['B_3.0_0.7','B_6.0_0.7','B_6.0_0.5','B_12.0_0.5']:
    p=ahead(lambda t,c=c: np.c_[t.linear,t[c]])
    d=(ll(p)-ll(base))[m]; by=pd.Series(d).groupby(t.season.values[m]).mean()
    rng=np.random.default_rng(0); bs=d[rng.integers(0,len(d),(2000,len(d)))].mean(1)
    print(f'linear+{c:12s} d {d.mean():+.4f} ci {np.quantile(bs,[.025,.975]).round(4)} seasons better {(by<0).sum()}/{len(by)}', pd.Series(d).groupby(wkb[m],observed=True).mean().round(4).to_dict())
pA=ahead(lambda t: np.c_[t.linear,t.rA,t.pA,t.g*t.rA,t.g*t.pA])
print('linear+A-style      d', ((ll(pA)-ll(base))[m]).mean().round(4))
