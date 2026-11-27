import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":8,"legend.fontsize":6.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"pdf.fonttype":42,"font.family":"serif"})

# Tables 4 and 5 of the Phase 3 report: mean, SD over 3 training seeds (RF: SD over 10 episode seeds)
T4 = {
 "Proposed (DS-CNN+SupCon+ProtoNet)": ([.652,.762,.816],[.005,.007,.003]),
 "DS-CNN+CE+ProtoNet":                ([.682,.786,.830],[.005,.004,.002]),
 "DS-CNN+CE+Linear probe":            ([.680,.802,.844],[.002,.004,.002]),
 "Std. CNN+CE+ProtoNet":              ([.692,.791,.832],[.005,.002,.002]),
 "DS-CNN+SupCon+Linear probe":        ([.652,.781,.832],[.007,.005,.003]),
 "Random Forest (flow stats)":        ([.290,.459,.548],[.024,.028,.039]),
}
T5 = {
 "Proposed (DS-CNN+SupCon+ProtoNet)": ([.320,.457,.493],[.002,.004,.006]),
 "DS-CNN+CE+ProtoNet":                ([.329,.480,.519],[.005,.006,.008]),
 "DS-CNN+CE+Linear probe":            ([.328,.499,.555],[.005,.004,.003]),
 "Std. CNN+CE+ProtoNet":              ([.341,.491,.531],[.007,.005,.004]),
 "DS-CNN+SupCon+Linear probe":        ([.313,.461,.516],[.003,.006,.007]),
 "Random Forest (flow stats)":        ([.116,.239,.306],[.010,.010,.008]),
}
mk=["o","s","^","D","v","x"]
fig,axs=plt.subplots(1,2,figsize=(7.16,3.1))
for ax,T,t in zip(axs,(T4,T5),("5-way","31-way")):
    for (n,(m,s)),k in zip(T.items(),mk):
        ax.errorbar([1,5,10],m,yerr=s,marker=k,ms=4,capsize=2,lw=1.1,label=n)
    ax.set_xticks([1,5,10]); ax.set_xlabel("Support flows per class ($k$)"); ax.set_ylabel("Macro F1"); ax.set_title(t+", week-later queries"); ax.grid(alpha=.3)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=7)
plt.tight_layout(rect=(0,0.14,1,1)); plt.savefig("figs/fig1_f1_vs_shots.pdf"); plt.close()

# Table 7 (training seed 0)
T7 = {"Proposed":([.646,.786,.832],[.657,.770,.819]),
      "DS-CNN+CE+LP":([.682,.810,.856],[.677,.797,.842]),
      "Std. CNN+CE+ProtoNet":([.692,.814,.851],[.698,.793,.832])}
fig,ax=plt.subplots(figsize=(3.4,2.5))
for (n,(a,b)),c in zip(T7.items(),("C0","C2","C3")):
    ax.plot([1,5,10],a,"-o",ms=3.5,color=c,label=n+", same week")
    ax.plot([1,5,10],b,"--s",ms=3.5,color=c,label=n+", next week")
ax.set_xticks([1,5,10]); ax.set_xlabel("Support flows per class ($k$)"); ax.set_ylabel("Macro F1 (5-way)"); ax.grid(alpha=.3)
ax.legend(fontsize=5.5,loc="lower right"); plt.tight_layout(); plt.savefig("figs/fig2_time_shift.pdf"); plt.close()

# Fig 3: params vs F1 (5-way, 5-shot, seed 0). Parameter counts: Table 8; 2-channel stems = 66,240-96
pts=[("Proposed",66240,.770,(4,-9)),("DS+CE+Proto",66240,.782,(4,-3)),("DS+CE+LP",66240,.797,(4,2)),
     ("No flow stats",62144,.772,(-4,5)),("No direction",66144,.749,(4,-3)),("No timing",66144,.735,(4,-3)),("No size",66144,.717,(4,-3)),
     ("Std. CNN+CE+Proto",118592,.793,(-62,5)),("Std. conv+SupCon",118592,.776,(-60,-9))]
fig,ax=plt.subplots(figsize=(3.4,2.5))
for n,p,f,o in pts:
    ax.scatter(p/1e3,f,s=14,color="C1" if p>100000 else "C0",zorder=3)
    ax.annotate(n,(p/1e3,f),xytext=o,textcoords="offset points",fontsize=5.8)
ax.set_xlabel("Encoder parameters (thousands)"); ax.set_ylabel("Macro F1 (5-way, 5-shot)"); ax.set_xlim(55,135); ax.set_ylim(.71,.81); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/fig3_params_vs_f1.pdf"); plt.close()

# Fig 4: ablations (Table 9, 5-way 5-shot, training seed 0)
ab=[("Full model",.770),("No contrastive (CE)",.782),("No prototypes (LP)",.784),("Std. conv. instead of DS",.776),
    ("No timing",.735),("No direction",.749),("No packet size",.717),("No flow statistics",.772)]
fig,ax=plt.subplots(figsize=(3.4,2.5))
cols=["C0"]+["C7"]*3+["C3"]*3+["C7"]
ax.barh(range(len(ab)),[v for _,v in ab],color=cols)
ax.axvline(.770,color="k",lw=.8,ls="--")
for i,(n,v) in enumerate(ab): ax.text(v+.001,i,f"{v:.3f}",va="center",fontsize=6.5)
ax.set_yticks(range(len(ab))); ax.set_yticklabels([n for n,_ in ab],fontsize=6.8); ax.invert_yaxis()
ax.set_xlim(.70,.81); ax.set_xlabel("Macro F1 (5-way, 5-shot)")
plt.tight_layout(); plt.savefig("figs/fig4_ablations.pdf"); plt.close()

# Welch tests from reported mean/SD, n=3 training seeds
def welch(m1,s1,m2,s2,n=3):
    v1,v2=s1**2/n,s2**2/n; se=np.sqrt(v1+v2); d=m2-m1
    df=(v1+v2)**2/(v1**2/(n-1)+v2**2/(n-1)); tc=stats.t.ppf(.975,df)
    t=d/se; p=2*stats.t.sf(abs(t),df); return d,d-tc*se,d+tc*se,p
for name in ("DS-CNN+CE+ProtoNet","DS-CNN+CE+Linear probe","Std. CNN+CE+ProtoNet"):
    for lab,T in (("5way",T4),("31way",T5)):
        for i,k in enumerate((1,5,10)):
            m1,s1=T["Proposed (DS-CNN+SupCon+ProtoNet)"][0][i],T["Proposed (DS-CNN+SupCon+ProtoNet)"][1][i]
            m2,s2=T[name][0][i],T[name][1][i]
            d,lo,hi,p=welch(m1,s1,m2,s2)
            print(f"{name:25s} {lab:5s} k={k:2d} diff(other-prop)={d:+.3f} CI[{lo:+.3f},{hi:+.3f}] p={p:.3f}")
# 95% CI half-width multiplier for mean over 3 seeds
print("t(.975,2)/sqrt3 =",stats.t.ppf(.975,2)/np.sqrt(3))
