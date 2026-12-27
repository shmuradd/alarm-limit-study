import sys; sys.path.insert(0,'pipeline')
try: import torch
except ImportError:
    import types; torch=types.ModuleType('torch'); nn=types.ModuleType('torch.nn'); torch.nn=nn; torch.no_grad=lambda:(lambda f:f); sys.modules['torch']=torch; sys.modules['torch.nn']=nn
import numpy as np,pandas as pd,pipeline_test as Q
dem=pd.read_csv('pipeline/gb_demand_2017_2018.csv')["gb_demand_kWh_cleaned"].to_numpy(float); rng=np.random.default_rng(1)
D={m:Q.measure(dem,m,None,rng) for m in range(6)}; M0=D[0]; T=Q.TEST; day=288; out=[]
st=np.random.default_rng(2).integers(0,len(M0)-28*day-T,60)
for name,det in [(k,Q.Twin(M0,k)) for k in('sigma','ewma','cusum')]+[('pca',Q.PCA(M0))]:
  for m in range(1,6):
    F=det.feat(D[m])
    for s in st:
      for d in (14,28):
        n=d*day;h=n//2; A=det.score(F[s:s+n+T],F[s:s+h].mean(0)); l=Q.limit(A[:h]); B=det.score(F[s:s+n+T],F[s:s+n].mean(0)); w=Q.limit(B[:n])
        out.append((name,m,s,d,(A[h:n]>l).mean()<=.02,(B[n:]>w).mean()<=.02,(A[n:]>l).mean()<=.02))
o=pd.DataFrame(out,columns='det mode s d passed whole first'.split())
g=o.groupby(['det','d','passed'])[['whole','first']].mean().unstack()*100; g['n_pass']=o.groupby(['det','d']).passed.mean()*100; print(g.round(0).to_string())
