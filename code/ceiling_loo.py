"""Ceiling without the test window: one limit per turbine and test window from ALL other operating data after day 180, leaving out the window and 28 days on
each side. Exploratory, 27 December 2026. Also: 144 or 2016 random scores from the past only are in review_checks.py."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.chdir(os.environ.get('KF_ROOT','.'))
import numpy as np,pandas as pd
import checked as K, review_checks as R, zipfile
from concurrent.futures import ProcessPoolExecutor
W=K.W; DAY,TEST=W.DAY,W.TEST
def g2(F,e,new,A,tag,det,w,Ps,yr,g):
    k=np.ones(len(F),bool); k[:A]=False; k[max(0,e-28*DAY):e+TEST+28*DAY]=False; m=F[k].mean(0) if new else np.zeros(F.shape[1]); return dict(loo=(np.abs(F[e:e+TEST]-m).max(1)>W.limit(np.abs(F[k]-m).max(1))).mean(),others=k.sum()/DAY)
R.grab=g2
def main():
    z=zipfile.ZipFile('data/care/care.zip'); skip={}; yes=lambda x:x.astype(str).str.strip().str.lower().isin(["true","1","1.0","yes"])
    for f in "ABC": d=W.table(z,f,"feature_description.csv",{"sensor_name","is_angle","is_counter"}); skip[f]=set(d["sensor_name"][yes(d["is_angle"])|yes(d["is_counter"])])
    with ProcessPoolExecutor(2) as ex:
        J=[('CARE',ex.submit(K.care,'data/care/care.zip',n,skip[n.split("Wind Farm ")[1][0]])) for n in sorted(z.namelist()) if "/datasets/" in n and n.endswith(".csv")]+[('fresh',ex.submit(K.farms,p[:-4],None,None,'data/cache')) for p in sorted(os.listdir('data/cache'))]
        A=pd.concat([pd.DataFrame(j.result()).assign(set=s) for s,j in J])
    A=A[A.loo.notna()]; A.to_csv('runs/checked/ceiling_loo.csv',index=False); g=np.random.default_rng(9)
    for k,d in A.groupby(['set','detector']):
        G=[(100*(x.loo<=.02)).to_numpy() for _,x in d.groupby('turbine')]; b=np.percentile([np.concatenate([G[i] for i in g.integers(0,len(G),len(G))]).mean() for _ in range(1000)],[2.5,97.5]).round(1); print(k,len(d),'reliable',round(100*(d.loo<=.02).mean(),1),b,'mean FA',round(100*d.loo.mean(),2),'median days used',round(d.others.median()))
        if k[0]=='fresh': print(d.assign(ok=100*(d.loo<=.02)).groupby('farm').ok.mean().round(1).to_dict())
if __name__=='__main__': main()
