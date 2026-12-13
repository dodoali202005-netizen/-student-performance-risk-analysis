from pathlib import Path
import sys, json, joblib, pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from Phase5_Member5.clustering_utils import predict_groups

def predict(records, scenario='main'):
 if scenario not in ('main','early'): raise ValueError('Unknown scenario')
 x=pd.DataFrame(records).copy(); schema=pd.read_csv(ROOT/'phase2/X_train.csv',index_col=0); cols=list(schema.columns)
 if scenario=='early': cols=[c for c in cols if c not in ('G1','G2')]
 missing=set(cols)-set(x.columns)
 if missing: raise ValueError('Missing inputs: '+', '.join(sorted(missing)))
 x=x[cols].copy()
 for c in cols:
  if pd.api.types.is_numeric_dtype(schema[c]):
   x[c]=pd.to_numeric(x[c],errors='raise'); lo,hi=(0,20) if c in ('G1','G2') else (0,np.inf) if c=='absences' else (schema[c].min(),schema[c].max())
   if not (np.isfinite(x[c]) & x[c].between(lo,hi) & (x[c]%1==0)).all(): raise ValueError('Invalid '+c)
  elif not x[c].isin(schema[c].unique()).all(): raise ValueError('Invalid '+c)
 clf=joblib.load(ROOT/f'phase3/{scenario}_model.joblib'); reg=joblib.load(ROOT/f'phase4/{scenario}_model.joblib'); cluster=joblib.load(ROOT/'Phase5_Member5/clustering_pipeline.joblib')
 return pd.DataFrame({'risk':clf.predict(x),'grade_estimate':np.clip(reg.predict(x),0,20),'cluster':predict_groups(x,cluster)},index=x.index)

if __name__=='__main__':
 x=pd.read_csv(ROOT/'phase2/X_test.csv',index_col=0); assignments=pd.read_csv(ROOT/'cluster_assignments.csv').set_index('row_id'); assert set(x.index)==set(assignments.query("split=='test'").index)
 for s in ['main','early']:
  q=predict(x,s); c=pd.read_csv(ROOT/f'phase3/{s}_predictions.csv',index_col=0); r=pd.read_csv(ROOT/f'phase4/{s}_predictions.csv',index_col=0)
  assert np.array_equal(q.risk,c.loc[q.index,'predicted']); assert np.allclose(q.grade_estimate,np.clip(r.loc[q.index,'predicted'],0,20)); assert np.array_equal(q.cluster,assignments.loc[q.index,'cluster']); q.to_csv(ROOT/f'integrated_{s}_predictions.csv',index_label='row_id'); print(s,len(q),'passed')
 try: predict(x.drop(columns='studytime')); raise AssertionError('Missing input accepted')
 except ValueError: pass
 try: predict(x.assign(studytime=99)); raise AssertionError('Invalid input accepted')
 except ValueError: pass
 print('Input validation passed')
