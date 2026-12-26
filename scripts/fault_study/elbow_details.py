"""Separate computation for the elbow reading rule and the three extra faults. Blocks are drawn again inside each task."""
import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2]/"results/robustness/scores"; S=json.loads((D/"study.json").read_text())["scores"]; E=json.loads((D/"elbow.json").read_text())["scores"]
F=["limp_middle_finger","jammed_middle_finger","wrong_wrist_sensor","slippery","weak_elbow"]; X=["jammed_index_finger","locked_wrist_roll","locked_wrist_pitch"]
def v(f,g):
    out=[]
    for b in range(1,21):
        n=f"frag_sonnet_{'sort' if b%2 else 'stack'}_{g}_b{b:02d}"; r={**S[n],**E[n]}; out.append(np.mean([100*r[c]["per_layout"].count("1")/50 for c in ([f] if isinstance(f,str) else f)]))
    return np.array(out)
rng=np.random.default_rng(1); odd,even=np.arange(0,20,2),np.arange(1,20,2)
draws=np.concatenate([rng.choice(odd,(20000,10)),rng.choice(even,(20000,10))],axis=1)
def ci(d): return "%+.1f [%+.1f, %+.1f]"%(d.mean(),*np.percentile(d[draws].mean(1),[2.5,97.5]))
G=("normal","warned","chaos")
for f in ("weak_elbow","unsupported_elbow",*X):
    m={g:v(f,g) for g in G}
    print(f"{f:22s}"," ".join(f"{g} {m[g].mean():5.1f} (sort {m[g][odd].mean():5.1f}, stack {m[g][even].mean():5.1f})" for g in G)); print("     w-n",ci(m["warned"]-m["normal"])," c-n",ci(m["chaos"]-m["normal"])," c-w",ci(m["chaos"]-m["warned"]))
print("change of the warned-normal gap, unsupported minus soft:",ci((v("unsupported_elbow","warned")-v("unsupported_elbow","normal"))-(v("weak_elbow","warned")-v("weak_elbow","normal"))))
U=F[:4]+["unsupported_elbow"]
for lab,fs in (("five faults, planned",F),("five faults, unsupported elbow",U),("three extra faults",X),("four faults without an elbow",F[:4])):
    m={g:v(fs,g) for g in G}; print(f"{lab:32s}",{g:round(float(m[g].mean()),1) for g in G},"w-n",ci(m["warned"]-m["normal"]),"c-n",ci(m["chaos"]-m["normal"]),"c-w",ci(m["chaos"]-m["warned"]))
same=[np.mean([a==b for a,b in zip(S[n]["weak_elbow"]["per_layout"],E[n]["unsupported_elbow"]["per_layout"])]) for n in S]; print("same result on the same layout in both elbow versions: %.0f%%"%(100*np.mean(same)))
