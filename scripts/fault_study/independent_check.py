"""Second computation of the main result, written separately: shares no code with analyze_fragility.py."""
import json,copy
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
EX=["limp_middle_finger","jammed_middle_finger","wrong_wrist_sensor","slippery","weak_elbow"]
raw={}
S=json.loads((Path(__file__).resolve().parents[2]/"results/robustness/scores/study.json").read_text())["scores"]
for n,c,d in ((n,c,d) for n in S for c,d in S[n].items()):
    assert len(d["episodes"])==50
    assert [e["seed"] for e in d["episodes"]]==list(range(320000,320050))
    raw[n,c]=np.array([e["outcome"]=="success" for e in d["episodes"]],float)
def table(raw):
    T=defaultdict(dict)
    for n in {k[0] for k in raw}:
        _,_,task,g,b=n.split("_"); T[g][int(b[1:])]={"task":task,**{c:raw[n,c].mean()*100 for (m,c) in raw if m==n}}
    return T
def main(T,faults=EX,show=""):
    S={g:np.array([np.mean([T[g][b][c] for c in faults]) for b in range(1,21)]) for g in T}
    out=[]
    for a,b in (("chaos","warned"),("chaos","normal"),("warned","normal")):
        d=S[a]-S[b]; bits=((np.arange(2**20)[:,None]>>np.arange(20))&1)*2-1
        null=np.abs(bits@d)/20; p=(null>=abs(d.mean())-1e-9).mean()
        out.append((a+"-"+b,d.mean(),p,int((d>0).sum()),int((d<0).sum())))
    ps=sorted(range(3),key=lambda i:out[i][2]); h={};m=0
    for r,i in enumerate(ps): m=max(m,min(1,(3-r)*out[i][2])); h[i]=m
    print(show,{g:round(v.mean(),2) for g,v in S.items()})
    for i,o in enumerate(out): print("   %-14s %+6.2f  exact p %.4f  Holm %.4f  blocks better/worse %d/%d"%(o[0],o[1],o[2],h[i],o[3],o[4]))
T=table(raw); main(T,show="PLANNED (3 timeouts = failures)")
r2=copy.deepcopy(raw)
for s in (0,9,18): r2["frag_sonnet_stack_chaos_b14","jammed_middle_finger"][s]=1
main(table(r2),show="IF ALL 3 RETRIES SUCCEED")
main(T,[c for c in EX if c!="weak_elbow"],"WITHOUT soft elbow")
main(T,[c for c in EX if c!="limp_middle_finger"],"WITHOUT limp middle finger")
for t in ("sort","stack"):
    print(t,{g:round(np.mean([np.mean([v[c] for c in EX]) for v in T[g].values() if v["task"]==t]),1) for g in T}, "elbow",{g:round(np.mean([v["weak_elbow"] for v in T[g].values() if v["task"]==t]),1) for g in T}, "healthy",{g:round(np.mean([v["nominal"] for v in T[g].values() if v["task"]==t]),1) for g in T})
print("soft elbow per program:")
for g in T: print("  ",g,sorted(int(v["weak_elbow"]) for v in T[g].values()))
print("soft elbow episodes, how they end:")
for g in T:
    C=Counter(); L=[];cl=[]
    for n in sorted(S):
        for e in S[n]["weak_elbow"]["episodes"] if n.split("_")[3]==g else []:
            C[e["outcome"]]+=1
            if e["outcome"]!="success": L.append(e["first_lift_s"] is None); cl.append(e["closest_m"])
    print("  ",g,dict(C),"failed and never lifted %.0f%%"%(100*np.mean(L)),"closest gripper-cube distance in failures, median %.3f m"%np.median(cl))
