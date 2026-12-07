# Run from the repo root: PYTHONPATH=. python research/architecture/posthoc.py nfl|cfb (uses artifacts/<league>/backtest.pkl only)
import sys, numpy as np, pandas as pd
from scipy.stats import norm
L=sys.argv[1]
b=pd.read_pickle(f'artifacts/{L}/backtest.pkl')
b['home_line']=pd.to_numeric(b.home_line,errors='coerce')
y=np.where(b.margin>0,1.,np.where(b.margin<0,0.,.5))
def ll(p): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
base=ll(norm.cdf(b.blend/b.sigma)); lin=ll(norm.cdf(b.linear/b.sigma))
print(L,'n',len(b),'blend',base.mean().round(4),'linear',lin.mean().round(4))
print(b.groupby('season').w_net.first().to_dict())
def boot(d,n=2000):
    r=np.random.default_rng(0); m=d[r.integers(0,len(d),(n,len(d)))].mean(1); return np.quantile(m,[.025,.975]).round(4)
def report(name,p,mask=None):
    l=ll(p); d=l-base
    by=pd.Series(d).groupby(b.season.values).mean()
    print(f'{name:40s} ll {l.mean():.4f} d {d.mean():+.4f} ci {boot(d)} better seasons {(by<0).sum()}/{len(by)}')
seasons=sorted(b.season.unique())
# season-ahead helpers
def ahead(fitfn, predfn, minprev=1):
    out=np.full(len(b),np.nan)
    for S in seasons:
        tr=b.season<S; te=b.season==S
        if tr.sum()<500: out[te]=norm.cdf(b.blend[te]/b.sigma[te]); continue
        prm=fitfn(b[tr]); out[te]=predfn(b[te],prm)
    return out
# 1 sigma refit on blend instead of linear
from scipy.optimize import minimize_scalar, minimize
def fsig(d,col='blend'):
    yy=np.where(d.margin>0,1.,np.where(d.margin<0,0.,.5))
    f=lambda s: -(yy*np.log(np.clip(norm.cdf(d[col]/s),1e-4,1))+(1-yy)*np.log(np.clip(1-norm.cdf(d[col]/s),1e-4,1))).mean()
    return minimize_scalar(f,bounds=(5,30),method='bounded').x
report('sigma fit on blend', ahead(lambda d:fsig(d), lambda d,s: norm.cdf(d.blend/s)))
# 2 stacking: logistic on preds of all models
from sklearn.linear_model import LogisticRegression, Ridge
cols=['elo','points','kalman','linear','net']
def stack_fit(d,cols=cols):
    m=d.margin!=0
    return LogisticRegression(C=1.0,fit_intercept=False).fit(d.loc[m,cols]/10,(d.margin[m]>0).astype(int))
report('logit stack all 5', ahead(stack_fit, lambda d,m: m.predict_proba(d[cols]/10)[:,1]))
for cs in (['linear','net'],['linear','kalman'],['linear','net','kalman'],['linear']):
    report('logit stack '+'+'.join(cs), ahead(lambda d,cs=cs: stack_fit(d,cs), lambda d,m,cs=cs: m.predict_proba(d[cs]/10)[:,1]))
# 3 ridge stack on margin then sigma
def rfit(d):
    r=Ridge(alpha=1,fit_intercept=False).fit(d[cols],d.margin); pr=r.predict(d[cols]); 
    s=fsig(d.assign(_p=pr),'_p'); return r,s
report('ridge margin stack all5 + sigma', ahead(rfit, lambda d,p: norm.cdf(p[0].predict(d[cols])/p[1])))
# 4 week-dependent sigma (early season)
def wfit(d):
    yy=np.where(d.margin>0,1.,np.where(d.margin<0,0.,.5)); e=(d.wk<=4).astype(float).values
    def f(th):
        s=th[0]+th[1]*e; p=np.clip(norm.cdf(d.blend/s),1e-4,1-1e-4); return -(yy*np.log(p)+(1-yy)*np.log(1-p)).mean()
    return minimize(f,[13,0],method='Nelder-Mead').x
report('sigma larger wk<=4', ahead(wfit, lambda d,th: norm.cdf(d.blend/(th[0]+th[1]*(d.wk<=4)))))
# 5 student-t / logistic link
def lfit(d):
    m=d.margin!=0; return LogisticRegression(C=100,fit_intercept=False).fit(d.loc[m,['blend']],(d.margin[m]>0).astype(int))
report('logistic link on blend', ahead(lfit, lambda d,m: m.predict_proba(d[['blend']])[:,1]))
# per-week diagnostics vs line
lm=b.home_line.notna()
d=pd.DataFrame({'wk':b.wk,'blend':base,'line':ll(norm.cdf(-b.home_line/ (12.4 if L=='nfl' else 15.5))),'lm':lm})
d=d[d.lm]; d['wkb']=pd.cut(d.wk,[0,2,4,8,13,30])
print(d.groupby('wkb',observed=True)[['blend','line']].mean().assign(gap=lambda x:x.blend-x.line,n=d.groupby('wkb',observed=True).size()).round(4))
# residual corr: model error vs line
x=b[lm]; print('corr(blend-line, margin-line)', np.corrcoef(x.blend+x.home_line, x.margin+x.home_line)[0,1].round(3), 'rmse blend',np.sqrt(((x.blend-x.margin)**2).mean()).round(2),'line',np.sqrt(((-x.home_line-x.margin)**2).mean()).round(2))
print('pred sd blend', x.blend.std().round(2), 'line', x.home_line.std().round(2))
# calibration slope: regress margin on blend
print('margin ~ blend slope', np.polyfit(b.blend,b.margin,1).round(3), 'margin~linear', np.polyfit(b.linear,b.margin,1).round(3), 'net', np.polyfit(b.net,b.margin,1).round(3))
