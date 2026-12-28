#!/usr/bin/env python3
"""TWO CHECKS PROMPTED BY AN OUTSIDE REVIEW. Written 27 December 2026 before being run; data are not fresh, so everything here is exploratory.
A  CEILING. How often can ANY single limit pass the test 'at most 2% false alarms in the next 28 days'?  For each turbine one limit (and one set of means)
   is set from ALL its operating data after day 180, past and future, so its long-run false alarm rate is 1% by construction. It is judged on the same
   28-day test windows as in the paper. 'year' does the same with the 365 days centred on the test window (fresh turbines only).
   Expectation: below 90% on the fresh turbines. If the ceiling is within 5 points of the reliable share with 365 days, the levelling off near 80%
   reflects month-to-month variation of the scores and not a defect of the way the limit was set.
B  RANDOM SCORES FROM THE PAST ONLY. 144 scores from random times of the last P days before the test window against the last 144 consecutive scores,
   same means (from the last P days), test window excluded. P = 28, 56, 365 (fresh), 56 (CARE). Expectation: random gives less than half the false alarms.
C  RULE (keep the limit if it passed, set it again from the whole record if it failed) against no check, from the stored checked.csv.
"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.chdir(os.environ.get('KF_ROOT','.'))
import numpy as np,pandas as pd,re,zipfile
import checked as K
from concurrent.futures import ProcessPoolExecutor
W,Z=K.W,K.Z; DAY,TEST=W.DAY,W.TEST; HITS={}
def grab(F,e,new,A,tag,det,w,Ps,yr,g):
    """A: start index of usable data; e: start of the test window"""
    N=len(F); o={}; sc=lambda m,a,b:np.abs(F[a:b]-m).max(1); z=np.zeros(F.shape[1])
    T=slice(e,e+TEST)
    key=(tuple(tag.values()),det)
    if key not in HITS: m=F[A:].mean(0) if new else z; HITS[key]=(m,W.limit(sc(m,A,N)))
    m,l=HITS[key]; o['ceil_all']=(sc(m,e,e+TEST)>l).mean()
    if yr:
        c=e+TEST//2; a=min(max(A,c-365*DAY//2),N-365*DAY); m=F[a:a+365*DAY].mean(0) if new else z; o['ceil_year']=(sc(m,e,e+TEST)>W.limit(sc(m,a,a+365*DAY))).mean()
    for P in Ps:
        a=e-P*DAY; m=F[a:e].mean(0) if new else z; S=sc(m,a,e+TEST); C,Q=S[:P*DAY],S[P*DAY:]
        o[f'cons{P}']=(Q>W.limit(C[-DAY:])).mean(); q=[(Q>W.limit(g.choice(C,DAY,replace=False))).mean() for _ in range(20)]; o[f'rand{P}']=np.mean(q); o[f'randok{P}']=np.mean(np.array(q)<=.02); o[f'consok{P}']=o[f'cons{P}']<=.02
    return o
# reuse the data preparation of checked.py: its row() is replaced by a hook that hands over F and the record
def hook(sc,s,D):
    f=sys._getframe(1)
    while 'F' not in f.f_locals: f=f.f_back
    L=f.f_locals; care='recording' in L['info'] if 'info' in L else False
    if D!=(28 if not care else 56): return {}
    e=s+D*DAY; F=L['F']; new=L['new']; tag=dict(turbine=L['info']['turbine'],rec=L['info']['recording']) if care else dict(turbine=L['tag'],rec=0)
    k=L.get('k') if care else L['w']; return grab(F,e,new,0 if care else 180*DAY,tag,L['det'],k,[56] if care else [28,56,365],not care,np.random.default_rng([7,int(e)]))
K.row=hook
def main():
    z=zipfile.ZipFile('data/care/care.zip'); skip={}; yes=lambda x:x.astype(str).str.strip().str.lower().isin(["true","1","1.0","yes"])
    for f in "ABC": d=W.table(z,f,"feature_description.csv",{"sensor_name","is_angle","is_counter"}); skip[f]=set(d["sensor_name"][yes(d["is_angle"])|yes(d["is_counter"])])
    with ProcessPoolExecutor(2) as ex:
        J=[('CARE',ex.submit(K.care,'data/care/care.zip',n,skip[n.split("Wind Farm ")[1][0]])) for n in sorted(z.namelist()) if "/datasets/" in n and n.endswith(".csv")]+[('fresh',ex.submit(K.farms,p[:-4],None,None,'data/cache')) for p in sorted(os.listdir('data/cache'))]
        A=pd.concat([pd.DataFrame(j.result()).assign(set=s) for s,j in J])
    A=A[A.ceil_all.notna()]; A.to_csv('runs/checked/review_checks.csv',index=False); print(len(A)); g=np.random.default_rng(8)
    ci=lambda d,f:(lambda G:np.percentile([f(pd.concat([G[i] for i in g.integers(0,len(G),len(G))])) for _ in range(500)],[2.5,97.5]).round(1))([x for _,x in d.groupby('turbine')])
    for (s,det),d in A.groupby(["set","detector"]):
        print('\n',s,'|',det)
        for c in ('ceil_all','ceil_year'):
            if d[c].notna().any(): f=lambda q:100*(q[c]<=.02).mean(); print(f'  {c}: reliable {f(d):.1f} {ci(d,f)}  mean FA {100*d[c].mean():.2f}')
        for P in (28,56,365):
            if f'cons{P}' in d and d[f'cons{P}'].notna().any(): print(f"  past {P} d: FA consecutive {100*d[f'cons{P}'].mean():.1f}, random {100*d[f'rand{P}'].mean():.1f}; reliable {100*d[f'consok{P}'].astype(float).mean():.1f} vs {100*d[f'randok{P}'].mean():.1f}")
    C=pd.read_csv('runs/checked/checked.csv'); C=C[C.days.isin([14,28])]; C['rule']=np.where(C.check<=.02,C.checked,C.whole)<=.02; C['w']=C.whole<=.02; print('\nRULE minus no check')
    for k,d in C.groupby(['data','detector','days']): f=lambda q:100*(q.rule.mean()-q.w.mean()); print(k,round(100*d.rule.mean(),1),round(f(d),1),ci(d,f))
    C=C[(C.data=='CARE')&(C.detector=='first study')]; r=C.groupby(['days','turbine','recording']).w.mean().groupby(['days','turbine']).mean().groupby('days').mean(); print('CARE reliable, mean over turbines',(100*r).round(1).to_dict())
if __name__=='__main__': main()
