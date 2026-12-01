"""Plot saved Q2 validation confusion matrices without fitting or selecting models."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(2,2,figsize=(10,8.5),dpi=180)
for ax,name in zip(axes.ravel(),['Dummy','Logistic','NaiveBayes','KNN']):
    cm=pd.read_csv(ROOT/'results/tables'/f'validation_confusion_{name}.csv').iloc[:,1:].to_numpy()
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=40)
    for i in range(10):
        for j in range(10):
            if cm[i,j]:ax.text(j,i,str(int(cm[i,j])),ha='center',va='center',fontsize=9,color='white' if cm[i,j]>=20 else '#222222')
    ax.set(title=name,xlabel='Predicted digit',ylabel='Actual digit',xticks=np.arange(10),yticks=np.arange(10))
    ax.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(ROOT/'results/figures/validation_confusions_Q2.png',bbox_inches='tight');plt.close(fig)
