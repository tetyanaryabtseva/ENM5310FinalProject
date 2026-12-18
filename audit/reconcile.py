"""Read saved predictions and CSVs, verify split/stat consistency, join missing supplementary comparisons, and refit only deterministic ridge on CPU.
Usage: python reconcile.py --main <revised_09d67ccb> --supp <supplementary archive revised_09d67ccb> --data <ieee39 raw> --output <folder>
No neural training or alteration of archived notebooks/outputs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
import mat73
p=argparse.ArgumentParser()
for k in ['main','supp','data','output']: p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args(); M,S,D,O=a.main,a.supp,a.data,a.output
O.mkdir(parents=True,exist_ok=True)
for f in ['splits.npz']+['stats_'+c+'.npz' for c in ['SE_05','SE_25','SE_100','OOD']]:
 with np.load(M/f) as x,np.load(S/f) as y:
  assert set(x.files)==set(y.files)
  for k in x.files: np.testing.assert_array_equal(x[k],y[k],err_msg=f'{f}:{k}')
print('Main and supplementary split indices and stats are identical.',flush=True)
X=np.stack(mat73.loadmat(str(D/'X.mat'))['Xpf']).astype('float64')
Y=np.stack(mat73.loadmat(str(D/'Y_polar.mat'))['Y_polarpf']).astype('float64')
ei=loadmat(D/'edge_index.mat')['edge_index'].astype(int).T-1
ea=loadmat(D/'edge_attr.mat')['edge_attr'].astype(float)
bus=X[0,:,3].astype(int); pq,pv,sl=bus==1,bus==2,bus==3
mask=np.column_stack([sl,~pq,pq,~sl]); tc=np.where(mask)[1]
assert np.all(Y[:,~mask]==0)
Ybus=np.zeros((39,39),complex); Ybus[ei[0],ei[1]]=ea[:,0]+1j*ea[:,1]
loading=np.maximum(-X[:,:,0],0)[:,pq].sum(1)
z=np.load(M/'splits.npz'); test=z['TEST_IDX']
scale={'SE':np.load(M/'stats_SE_05.npz')['y_scale'][tc],'OOD':np.load(M/'stats_OOD.npz')['y_scale'][tc]}
models=['Ridge','MLP','GCN','GINE','TransformerConv']
rows=[]
for case,split,idx in [('SE_100','Test',test),('OOD','Ordinary',z['TEST_ORD_IDX']),('OOD','High-loading',z['TEST_HIGH_IDX'])]:
  for model in ['Published labels']+models:
    if model=='Published labels': preds=[Y[idx][:,mask]]
    elif model=='Ridge': paths=[M/'predictions'/f'baseline__{case}__Ridge__{split}.npz']
    else: paths=sorted((M/'predictions').glob(f'main__{case}__{model}__L4__seed*__{split}.npz'))
    if model!='Published labels':
      assert len(paths)==(1 if model=='Ridge' else 3), (case,split,model,paths)
      preds=[]
      for f in paths:
       with np.load(f) as v: np.testing.assert_array_equal(v['indices'],idx); preds.append(v['pred'])
    gaps=[]
    for pred in preds:
      full=np.zeros((len(idx),39,4));full[:,mask]=pred
      v=X[idx,:,2].copy();v[:,pq]=full[:,pq,2]
      ang=np.zeros((len(idx),39));ang[:,~sl]=full[:,~sl,3];v=v*np.exp(1j*np.deg2rad(ang))
      s=100*v*np.conj(v@Ybus.T)
      gq=s.imag-X[idx,:,1]-full[:,:,1];gp=s.real-X[idx,:,0]-full[:,:,0]
      gaps.append([abs(gq[:,pv]).mean(),abs(gq[:,sl]).mean(),abs(gp[:,sl]).mean()])
    rows.append([case,split,model,len(preds),*np.mean(gaps,axis=0)])
pd.DataFrame(rows,columns=['Case','Split','Model','Seeds','PV Qg gap (MVAr)','Slack Qg gap (MVAr)','Slack Pg gap (MW)']).to_csv(O/'generator_gaps_reconciled.csv',index=False)
print('Generator gap recomputed for all 18 model/split combinations.',flush=True)
main=pd.read_csv((M/'results' if (M/'results').exists() else M)/'all_results_revised.csv')
sr=S/'supplementary/results' if (S/'supplementary/results').exists() else S
f=pd.read_csv(sr/'F_partition_results.csv')
m=main[(main.Case.isin(['SE_100','OOD']))&((main.Seed==42)|(main.Group=='baseline'))&main.Model.isin(f.Model.unique())].copy()
m['Split seed']=42;m['Experiment']=m.Case
f=pd.concat([m,f],ignore_index=True)
f.pivot_table(index=['Experiment','Split','Model'],columns='Split seed',values='Standardized_MSE').to_csv(O/'partition_table_reconciled.csv')
# Merge all executed depth/width fits, not just those the supplementary snapshot could see.
depth=[]
for df in [main]+[pd.read_csv(q) for q in sorted((S/'runs').glob('depthseeds*metrics.csv'))+sorted((S/'runs').glob('wide*metrics.csv'))]:
 for _,r in df.iterrows():
  if r['Case'] not in ['SE_100','OOD']:continue
  if r.Model.startswith('GINE') and r.Group in ['main','depth','depthseeds','wide']:
   depth.append(dict(Case=r.Case,Split=r.Split,Seed=int(r.Seed),Layers=int(r.Layers),Width=int(r.get('Hidden',64) if pd.notna(r.get('Hidden',64)) else 64),Parameters=int(r.Parameters),MSE=r.Standardized_MSE))
dep=pd.DataFrame(depth).drop_duplicates(['Case','Split','Seed','Layers','Width'])
dep.to_csv(O/'depth_width_per_seed.csv',index=False)
dep.groupby(['Case','Split','Layers','Width','Parameters']).MSE.agg(['count','mean','std']).to_csv(O/'depth_width_reconciled.csv')
lr=pd.read_csv(sr/'C1_lr_1e-2.csv')
for i,r in lr.iterrows():
 mm=main[(main.Case==r.Case)&(main.Split==r.Split)&(main.Model==r.Model)&(main.Seed==42)&(main.Group=='main')]
 if len(mm): lr.loc[i,'lr 3e-3 (main, seed 42)']=mm.Standardized_MSE.iloc[0]
lr['Ratio']=lr['lr 1e-2 (seed 42)']/lr['lr 3e-3 (main, seed 42)'];lr.to_csv(O/'lr_sensitivity_reconciled.csv',index=False)
# Investigate stability of ridge across partitions using the same notebook equations.
def partition(seed):
 b=np.arange(len(X))//672;u=np.unique(b);sh=np.random.default_rng(seed).permutation(u)
 part=np.full(len(X),-1);nt,nv=int(.7*len(u)),int(.15*len(u))
 for k,bs in enumerate([sh[:nt],sh[nt:nt+nv],sh[nt+nv:]]):part[np.isin(b,bs)]=k
 ok=np.ones(len(X),bool)
 for q in np.where(part[1:]!=part[:-1])[0]+1:ok[max(0,q-48):min(len(X),q+48)]=False
 return tuple(np.where((part==k)&ok)[0] for k in range(3))
def stats(tr):
 x=X[tr,:,:3];gm=x.mean((0,1));gs=x.std((0,1));gm[2]=x[:,~pq,2].mean();gs[2]=x[:,~pq,2].std();gs=np.where(gs<1e-12,1,gs)
 bm=x.mean(0);bs=np.maximum(x.std(0),.001*gs[None,:]); yy=Y[tr];yc=np.where(mask,yy.mean(0),0);ys=np.array([yy[:,mask[:,k],k].std() for k in range(4)]);ys=np.where(ys<1e-12,1,ys)
 return gm,gs,bm,bs,yc,ys
def features(ids,s):
 gm,gs,bm,bs,_,_=s;x=X[ids,:,:3];g=(x-gm)/gs;d=(x-bm)/bs;g[:,pq,2]=0;d[:,pq,2]=0
 return np.concatenate([g,d,np.broadcast_to(np.eye(3)[bus-1],(len(ids),39,3))],axis=-1).reshape(len(ids),-1)
def ridge(tr,va,te):
 s=stats(tr);*_,yc,ys=s;xx,xv,xt=[features(i,s) for i in [tr,va,te]]
 yt,yv=[((Y[i]-yc)/ys)[:,mask] for i in [tr,va]]
 xm,ym=xx.mean(0),yt.mean(0);u,sv,vt=np.linalg.svd(xx-xm,full_matrices=False);keep=sv>1e-10*sv[0];u,sv,vt=u[:,keep],sv[keep],vt[keep];uty=u.T@(yt-ym)
 W=lambda alpha: vt.T@((sv/(sv*sv+alpha))[:,None]*uty)
 best=min(range(-12,2),key=lambda k:np.mean(((xv-xm)@W(10.**k)+ym-yv)**2))
 pred=((xt-xm)@W(10.**best)+ym)*ys[tc]+yc[mask]
 return ((pred-Y[te][:,mask])/scale['SE'])**2,best
out=[]
for seed in [42,7,2026]:
 tr,va,te=partition(seed)
 if seed==42:
  np.testing.assert_array_equal(tr,z['TRAIN_IDX']);np.testing.assert_array_equal(te,test)
  with np.load(M/'predictions/baseline__SE_100__Ridge__Test.npz') as pr:
   err=((pr['pred']-Y[te][:,mask])/scale['SE'])**2;best=-12
 else:err,best=ridge(tr,va,te)
 err=err.mean(1);above=loading[te]>loading[tr].max()
 rec=dict(seed=seed,train=len(tr),validation=len(va),test=len(te),threshold=np.quantile(loading[tr],.8),train_max=loading[tr].max(),test_max=loading[te].max(),above_train_max=int(above.sum()),ridge_mse=err.mean(),median_scenario_mse=np.median(err),p95_scenario_mse=np.quantile(err,.95),error_share_above_max=err[above].sum()/err.sum(),mse_within_train_max=err[~above].mean(),log10_alpha=best)
 out.append(rec);print(rec,flush=True)
pd.DataFrame(out).to_csv(O/'ridge_partition_audit.csv',index=False)
print('Done.',flush=True)
