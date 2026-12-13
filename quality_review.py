import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,joblib,json
from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold,KFold,cross_val_score
from sklearn.base import clone
from sklearn.metrics import silhouette_score,adjusted_rand_score
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('quality');out.mkdir(exist_ok=True)
X=pd.read_csv('phase2/X_train.csv',index_col=0); y=pd.read_csv('phase2/y_train.csv',index_col=0)
rows=[]; imp=[]
for phase,target,score,cv in [('phase3','risk','f1_macro',StratifiedKFold(5,shuffle=True,random_state=42)),('phase4','G3','neg_root_mean_squared_error',KFold(5,shuffle=True,random_state=42))]:
 for s in ['main','early']:
  p=joblib.load(f'{phase}/{s}_model.joblib'); a=X[list(p.feature_names_in_)] if hasattr(p,'feature_names_in_') else X.drop(columns=['G1','G2']) if s=='early' else X
  # fold-held-out importance, with existing selected hyperparameters; exploratory, not nested CV
  for fold,(tr,va) in enumerate(cv.split(a,y[target])):
   q=clone(p).fit(a.iloc[tr],y[target].iloc[tr]); r=permutation_importance(q,a.iloc[va],y[target].iloc[va],scoring=score,n_repeats=3,random_state=42,n_jobs=1)
   imp.extend(dict(phase=phase,scenario=s,fold=fold,feature=f,importance=v) for f,v in zip(a.columns,r.importances_mean))
  if s=='early':
   for name,drop in [('existing',[]),('no_absences',['absences']),('no_demographics',['sex','school','age','address','famsize','Pstatus'])]:
    # engineering may require absences, so omit that experiment if needed
    try:
     scores=cross_val_score(clone(p),a.drop(columns=drop),y[target],cv=cv,scoring=score,error_score='raise');rows.append(dict(phase=phase,variant=name,score=score,mean=scores.mean(),std=scores.std()))
    except Exception as e: rows.append(dict(phase=phase,variant=name,score=score,error=str(e)))
pd.DataFrame(rows).to_csv(out/'early_sensitivity.csv',index=False)
i=pd.DataFrame(imp);i.to_csv(out/'permutation_folds.csv',index=False); m=i.groupby(['phase','scenario','feature']).importance.agg(['mean','std']).reset_index();m.to_csv(out/'permutation_summary.csv',index=False)
for (p,s),v in m.groupby(['phase','scenario']):
 v=v.nlargest(10,'mean').sort_values('mean');fig,ax=plt.subplots(figsize=(8,5));ax.barh(v.feature,v['mean'],xerr=v['std']);ax.set_title(f'{p} {s}: held-out fold permutation importance');ax.set_xlabel('Score decrease (mean ± fold SD)');fig.tight_layout();fig.savefig(out/f'{p}_{s}_importance.png');plt.close(fig)
# mixed ordinal/numeric Gower-style distance, train only, equal weights
cols=['studytime','failures','absences','traveltime','famrel','freetime','goout','Dalc','Walc']; a=X[cols].astype(float).copy();a.absences=np.log1p(a.absences);a=(a-a.min())/(a.max()-a.min()).replace(0,1); D=pairwise_distances(a,metric='manhattan')/len(cols)
cr=[]
for k in range(2,11):
 for link in ['average','complete']:
  model=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage=link); l=model.fit_predict(D);cr.append(dict(method=link,k=k,silhouette=silhouette_score(D,l,metric='precomputed'),min_size=np.bincount(l).min()))
pd.DataFrame(cr).to_csv(out/'mixed_distance_experiments.csv',index=False)
print(pd.DataFrame(rows));print(pd.DataFrame(cr).sort_values('silhouette',ascending=False).head())
