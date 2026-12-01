"""Readable rendering of the separate illustrative tree; trains on saved training rows only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'data/digits.csv'); ids=json.loads((R/'data/splits.json').read_text())['classification']['train']
X=d.drop(columns='target').values; y=d.target.values
m=DecisionTreeClassifier(max_depth=3,min_samples_leaf=8,random_state=463).fit(X[ids],y[ids]); t=m.tree_
positions={}; next_leaf=[0]
def assign(n,depth):
    if t.children_left[n]<0:
        x=next_leaf[0]; next_leaf[0]+=1
    else:
        x=(assign(t.children_left[n],depth+1)+assign(t.children_right[n],depth+1))/2
    positions[n]=(x,3-depth); return x
assign(0,0)
fig,ax=plt.subplots(figsize=(12,5)); colors=plt.cm.Pastel1(np.linspace(0,1,10))
for n,(x,h) in positions.items():
    pred=int(np.argmax(t.value[n][0])); f=t.feature[n]
    label=(f'pixel ({f//8},{f%8}) <= {t.threshold[n]:.1f}\n' if f>=0 else '')+f'n={t.n_node_samples[n]}\npredict {pred}'
    ax.text(x,h,label,ha='center',va='center',fontsize=13,bbox=dict(boxstyle='round,pad=.35',fc=colors[pred],ec='#566473',lw=.8))
    if f>=0:
        for child,edge in [(t.children_left[n],'yes'),(t.children_right[n],'no')]:
            cx,ch=positions[child]; ax.plot([x,cx],[h-.25,ch+.25],color='#7c8993',lw=1,zorder=-1)
            ax.text((x+cx)/2,(h+ch)/2,edge,fontsize=10,ha='center',bbox=dict(fc='white',ec='none',pad=.4))
ax.set_xlim(-.7,next_leaf[0]-.3); ax.set_ylim(-.55,3.55); ax.axis('off'); fig.tight_layout()
fig.savefig(R/'results/figures/small_tree.png',dpi=180,bbox_inches='tight'); plt.close(fig)
print('Rendered 15-node illustrative tree with readable rules and sample counts.')
