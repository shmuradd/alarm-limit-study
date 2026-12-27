import pandas as pd, numpy as np
def run(d,det,H,p):
    G=[(g[p].to_numpy(bool),g.ok.to_numpy(bool)) for _,g in d.groupby("turbine")]; n=np.array([[a.sum(),(a&o).sum(),(~a).sum(),(~a&o).sum()] for a,o in G],float)
    f=lambda m:100*(m[1]/m[0]-m[3]/m[2]); r=np.random.default_rng(0); b=[f(n[r.integers(0,len(n),len(n))].sum(0)) for _ in range(10000)]
    # within-turbine (Mantel-Haenszel weights)
    k=n[(n[:,0]>0)&(n[:,2]>0)]; mh=lambda k:100*np.sum((k[:,1]/k[:,0]-k[:,3]/k[:,2])*k[:,0]*k[:,2]/(k[:,0]+k[:,2]))/np.sum(k[:,0]*k[:,2]/(k[:,0]+k[:,2]))
    bm=[mh(k[r.integers(0,len(k),len(k))]) for _ in range(10000)]
    print(f"{det:25s}{H:4d} diff {f(n.sum(0)):6.1f} [{np.quantile(b,.025):.1f},{np.quantile(b,.975):.1f}]  within {mh(k):6.1f} [{np.quantile(bm,.025):.1f},{np.quantile(bm,.975):.1f}]")
d=pd.read_csv("runs/fresh/draws.csv"); r=pd.read_csv("runs/ready/ready.csv")
for (k,H),g in d.groupby(["detector","H"]): run(g,k,H,"passed")
print("first set")
for (k,H),g in r.groupby(["detector","days"]): run(g,k,H,"ready")
