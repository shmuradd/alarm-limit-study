#!/usr/bin/env python3
"""THREE LAST CHECKS: other limit rules, other thresholds, height of the limits. Written 27 December 2026 before being run, after an outside review.
The data are not fresh. Same turbines, random moments, detectors, means and 28-day test periods as in the paper.
MAIN CASES: detector of the first study, 14 and 28 days, CARE and fresh turbines (four cases).
1 RULES      plain    99% quantile of the whole record (the paper)
             upper    upper 95% confidence bound of that quantile, block bootstrap over days (200 samples)
             sliding  sliding conformal: means and 99% limit renewed at the start of every day from the last D days
  R1 'upper' raises the reliable share by at least 5 points in all four cases      R2 it stays below 90% in all four cases
  R3 'sliding' lowers the mean false alarm rate in all four cases and stays below 90% reliable in all four
  Price: fault windows of CARE, record = first 28 days of the 56 days before the window; an event is found if on one day at least 25% of the scores exceed.
2 THRESHOLDS targets 0.5, 1, 5%; reliable = at most 1.5, 2, 3, 5 times the target.  Fresh turbines, first detector.
  G1 for every combination the gain from 1 to 56 days is larger than from 56 to 365 days
  G2 for every combination with a tolerance of 2 or less, fewer than 90% of limits are reliable even with 365 days
3 HEIGHT     limit kept after a passed check divided by the limit set again from the whole record
  H1 the median ratio after a passed check lies between 0.95 and 1.05 in all four cases (passed limits do not win only by being higher)
"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.chdir(os.environ.get('KF_ROOT','.')); os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,pandas as pd,re,zipfile
import checked as K, review_checks as R
from concurrent.futures import ProcessPoolExecutor
W=K.W; DAY,TEST=W.DAY,W.TEST; TG=(.005,.01,.05); GD=(1,7,14,28,56,112,182,365)
def q(x,a): x=np.sort(x); return x[min(len(x),int(np.ceil((len(x)+1)*(1-a))))-1]
def upper(S,g,B=200):
    n=len(S); D=n//DAY; o=np.argsort(-S)[:max(n//8,60)]; w=np.stack([np.bincount(g.integers(0,D,D),minlength=D) for _ in range(B)])[:,o//DAY]
    c=w.cumsum(1); k=n-min(n,int(np.ceil((n+1)*.99)))+1; i=np.where((c>=k).any(1),(c>=k).argmax(1),len(o)-1); return np.quantile(S[o][i],.95)
def score(F,new,a,b,c,d): return np.abs(F[c:d]-(F[a:b].mean(0) if new else 0)).max(1)
def slide(F,new,D,a,b):
    out=[]
    for t in range(a,b,DAY): lo=max(0,t-D*DAY); out.append(score(F,new,lo,t,t,min(t+DAY,b))>q(score(F,new,lo,t,lo,t),.01))
    return out
def grab(F,e,new,A,tag,det,w,Ps,yr,g):
    care=not yr; o={}
    for D in ((14,28) if care else (14,28,56,365)):
        s=e-56*DAY if care else e-D*DAY; t=s+D*DAY; h=s+D*DAY//2
        S=score(F,new,s,t,s,t+TEST); C,Q=S[:D*DAY],S[D*DAY:]; x=q(C,.01); u=upper(C,g); y=q(score(F,new,s,h,s,h),.01)
        o.update({f'plain{D}':(Q>x).mean(),f'upper{D}':(Q>u).mean(),f'ur{D}':u/x,f'hr{D}':y/x,f'pass{D}':(score(F,new,s,h,h,t)>y).mean()<=.02,f'kept{D}':(score(F,new,s,h,t,t+TEST)>y).mean()})
        if D<=56: o[f'slide{D}']=np.concatenate(slide(F,new,D,t,t+TEST)).mean()
    if not care:
        for D in GD:
            S=score(F,new,e-D*DAY,e,e-D*DAY,e+TEST)
            for a in TG: o[f'g{D}_{a}']=(S[D*DAY:]>q(S[:D*DAY],a)).mean()
    return o
def fault(path,name,skip,ev):
    f,num=re.search(r"Wind Farm (\w)/datasets/(\d+)\.csv",name).groups(); z=zipfile.ZipFile(path); head=pd.read_csv(z.open(name),sep=";",nrows=0).columns; cols=[c for c in head if c.endswith("_avg") and c[:-4] not in skip]
    d=pd.read_csv(z.open(name),sep=";",usecols=["time_stamp","train_test","status_type_id"]+cols,dtype={c:"float32" for c in cols}); tt=pd.to_datetime(d.time_stamp); d=d[(d.status_type_id==0)|((f=="A")&(d.train_test!="train")&(tt>=ev['start'])&(tt<=ev['end']))]
    T=pd.to_datetime(d.time_stamp).to_numpy(); a=d[cols].iloc[:W.F60]; keep=[c for c in cols if a[c].isna().mean()<.05 and a[c].nunique()>=50 and a[c].std()>1e-6]; X=d[keep].ffill().bfill().to_numpy(float); r=W.ridge(X,W.F60); F=(r-r[:W.F60].mean(0))/np.maximum(r[:W.F60].std(0),.01)
    i,j=np.searchsorted(T,np.datetime64(ev['start'])),np.searchsorted(T,np.datetime64(ev['end']),side='right'); s=i-56*DAY; D=28*DAY
    if s<W.F60 or j-i<DAY//2: return None
    g=np.random.default_rng(int(num)); C=score(F,True,s,s+D,s,s+D); V=score(F,True,s,s+D,i,j); day=lambda b:max(b[k:k+DAY].mean() for k in range(0,len(b),DAY) if len(b)-k>=DAY//2)
    o=dict(farm=f,num=int(num),label=ev['label']); 
    for n,l in (('plain',q(C,.01)),('upper',upper(C,g))): o[n]=day(V>l)
    o['sliding']=max(b.mean() for b in slide(F,True,28,i,j)); return o
def main():
    pth='data/care/care.zip'; z=zipfile.ZipFile(pth); skip={}; EV={}; yes=lambda x:x.astype(str).str.strip().str.lower().isin(["true","1","1.0","yes"]); R.grab=grab
    for f in "ABC":
        d=W.table(z,f,"feature_description.csv",{"sensor_name","is_angle","is_counter"}); skip[f]=set(d["sensor_name"][yes(d["is_angle"])|yes(d["is_counter"])])
        for _,e in W.table(z,f,"event_info.csv",{"event_id"}).iterrows(): EV[(f,int(e.event_id))]=dict(label=str(e.event_label).strip().lower(),start=pd.to_datetime(e.event_start),end=pd.to_datetime(e.event_end))
    N=[(n,n.split("Wind Farm ")[1][0],int(re.search(r"(\d+)\.csv",n)[1])) for n in sorted(z.namelist()) if "/datasets/" in n and n.endswith(".csv")]
    with ProcessPoolExecutor(2) as ex:
        J=[('fresh',ex.submit(K.farms,p[:-4],None,None,'data/cache')) for p in sorted(os.listdir('data/cache'))]+[('CARE',ex.submit(K.care,pth,n,skip[f])) for n,f,_ in N]; E=[ex.submit(fault,pth,n,skip[f],EV[(f,k)]) for n,f,k in N]
        A=pd.concat([pd.DataFrame(j.result()).assign(set=s) for s,j in J]); E=pd.DataFrame([e.result() for e in E if e.result()])
    A=A[A.plain14.notna()]; A.to_csv('runs/checked/rules.csv',index=False); E.to_csv('runs/checked/rules_faults.csv',index=False); report(A,E)
def report(A,E):
    st=pd.read_csv('runs/checked/checked.csv').rename(columns={'data':'set'}); g=np.random.default_rng(3)
    for D in (14,28): m=A.merge(st[st.days==D][['set','turbine','recording','detector','draw','whole','checked']],on=['set','turbine','recording','detector','draw']); print('reproduces stored',D,len(m),abs(m[f'plain{D}']-m.whole).max(),abs(m[f'kept{D}']-m.checked).max())
    ci=lambda d,f:(lambda G:np.percentile([f(pd.concat([G[i] for i in g.integers(0,len(G),len(G))])) for _ in range(500)],[2.5,97.5]).round(1))([x for _,x in d.groupby('turbine')])
    ok=lambda x:100*(x<=.02).mean()
    for (s,det),d in A.groupby(['set','detector']):
        for D in ((14,28) if s=='CARE' else (14,28,56,365)):
            r=[f"{s} {det[:8]} {D:3d}d"]
            for n in ('plain','upper','slide'):
                if f'{n}{D}' in d and d[f'{n}{D}'].notna().any(): c=f'{n}{D}'; r.append(f"{n}: FA {100*d[c].mean():.1f} ok {ok(d[c]):.1f} diff {ok(d[c])-ok(d[f'plain{D}']):+.1f} {ci(d,lambda x:ok(x[c])-ok(x[f'plain{D}']))}")
            p=d[f'pass{D}'].astype(bool); h=d[f'hr{D}']; r.append(f"| upper/plain height {d[f'ur{D}'].median():.2f} | kept/reset height: passed {h[p].median():.3f} (share higher {100*(h[p]>1).mean():.0f}%), failed {h[~p].median():.3f}"); print('\n   '.join(r))
    d=A[(A.set=='fresh')&(A.detector=='first study')]; print('\nTHRESHOLDS fresh first study: reliable % by days',GD)
    for a in TG:
        for k in (1.5,2,3,5): v=[100*(d[f'g{D}_{a}']<=k*a+1e-12).mean() for D in GD]; print(a,k,np.round(v,1),'G1',v[4]-v[0]>v[7]-v[4],'G2',v[7]<90)
    print('\nFAULTS found if peak day >= 25%'); L=E.label=='anomaly'; print(E.groupby(['farm','label']).size().to_dict())
    for n in ('plain','upper','sliding'): r=E[n].rank(); a=(r[L].sum()-L.sum()*(L.sum()+1)/2)/(L.sum()*(~L).sum()); print(n,f"found {100*(E[n][L]>=.25).mean():.0f}% of {L.sum()}  false finds {100*(E[n][~L]>=.25).mean():.0f}% of {(~L).sum()}  AUC {a:.2f}")
if __name__=='__main__': main()
