import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score as A
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
d=pd.read_csv("runs/fresh/draws.csv"); print("FRESH",d.shape,d.turbine.nunique(),d.isna().sum().sum(),d.duplicated(["turbine","detector","draw","H"]).sum(), d.groupby(["turbine","detector","H"]).size().unique())
assert (d.ok==(d.false_alarm<=.02)).all() and (d.passed==(d.check<=.02)).all()
o=[]
for (k,H),g in d.groupby(["detector","H"]):
    o.append((k,H,100*g.false_alarm.mean(),100*g.false_alarm.median(),100*g.ok.mean(),100*g.ok[g.passed].mean(),100*g.ok[~g.passed].mean(),A(~g.ok,g.check),g.passed.sum(),(~g.passed).sum()))
print(pd.DataFrame(o,columns="det H FA med rel pass fail AUC nP nF".split()).round(2).to_string())
g=d[(d.detector=="first study")&(d.H==14)]; print(g.turbine.str[0].value_counts().to_dict(), d.groupby("turbine")[["signals","days","share"]].first().describe().loc[["min","max"]])
r=pd.read_csv("runs/ready/ready.csv"); print("READY",r.shape,r.recording.nunique(),r.turbine.nunique())
for (k,D),g in r.groupby(["detector","days"]): print(k,D,round(100*g.ok[g.ready].mean(),1),round(100*g.ok[~g.ready].mean(),1),round(A(~g.ok,g.replay),2))
a=pd.read_csv("runs/wind3/testA.csv"); b=pd.read_csv("runs/wind2/testA.csv"); print("wind2==wind3 A",a.equals(b),"B",pd.read_csv("runs/wind3/testB.csv").equals(pd.read_csv("runs/wind2/testB.csv")))
t=a.groupby(["model","means","hours","farm","turbine"])[["false_alarm","ok"]].mean().reset_index()
print((100*t.groupby(["model","means","hours"])[["false_alarm","ok"]].mean()).unstack().round(1).to_string())
q=a.groupby(["model","means","hours","turbine","recording"])[["false_alarm","ok"]].mean().groupby(["model","means","hours"]).mean(); print("by recording FA24",(100*q).unstack().round(1).iloc[:3].to_string())
x=t[(t.means=="new")&(t.hours==336)].groupby(["model","farm"]).false_alarm.mean().unstack()*100; print(x.round(1))
y=pd.read_csv("runs/wind3/testB.csv"); z=y.groupby(["model","policy","turbine"])[["false_alarm","ok"]].mean().groupby(["model","policy"]).mean()*100; print(z.round(1))
for f in("wind2","wind3"):
    e=pd.read_csv(f"runs/{f}/events.csv"); print(f,(100*e.groupby(["model","label","policy"]).found.mean()).unstack(1).round(1), e.groupby(["model","policy","label"]).size().unstack().iloc[0].to_dict())
    if "peak" in e: print({p:round(A(g.label=="anomaly",g.peak),2) for p,g in e.groupby(["model","policy"])})
