from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parents[1]
f=pd.read_csv(p/'results_reconciled/partition_table_reconciled.csv')
fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
colors=['#4579ab','#d87245','#398561']
models=['Ridge','MLP','GCN','GINE','TransformerConv','Loading linear']
for ax,(exp,split,title) in zip(axs,[('SE_100','Test','Full training pool'),('OOD','High-loading','High loading excluded from training')]):
 d=f[(f.Experiment==exp)&(f.Split==split)].set_index('Model').loc[models]
 for i,(s,col) in enumerate(zip(['42','7','2026'],colors)):
  ax.scatter(np.arange(len(models))+(i-1)*.19,d[s],label='Partition '+s,color=col,s=38,zorder=3,marker=['o','s','^'][i])
 ax.set(yscale='log',xticks=np.arange(len(models)),xticklabels=['Ridge','MLP','GCN','GINE','Trans.','Load lin.'],title=title)
 ax.tick_params(axis='x',labelrotation=30);ax.grid(axis='y',alpha=.23);ax.spines[['right','top']].set_visible(False)
axs[0].set_ylabel('Standardized test MSE');axs[0].legend(loc='lower right',frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(p/'figures/partition_sensitivity.pdf',bbox_inches='tight')
