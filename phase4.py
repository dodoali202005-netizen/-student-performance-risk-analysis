from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from shared import preprocess
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def run():
 out=Path('phase4');out.mkdir(exist_ok=True)
 X=pd.read_csv('phase2/X_train.csv',index_col=0); T=pd.read_csv('phase2/X_test.csv',index_col=0)
 y=pd.read_csv('phase2/y_train.csv',index_col=0).G3; z=pd.read_csv('phase2/y_test.csv',index_col=0).G3
 assert X.index.equals(y.index) and T.index.equals(z.index)
 cv=KFold(5,shuffle=True,random_state=42); rows=[]; meta={}; audits=[]
 clusters=pd.read_csv('cluster_assignments.csv').set_index('row_id')
 for s in ['main','early']:
  a=X if s=='main' else X.drop(columns=['G1','G2']); b=T[a.columns]
  specs=[('Dummy',DummyRegressor(),{}),('Ridge',Ridge(),{'model__alpha':[1,10,100]}),('Random Forest',RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1),{'model__max_depth':[10,None],'model__max_features':[.3,1.]}),('Gradient Boosting',GradientBoostingRegressor(random_state=42),{'model__max_depth':[1,2],'model__n_estimators':[50,100]})]
  fits=[]
  for name,model,grid in specs:
   g=GridSearchCV(Pipeline([('prep',preprocess(s=='early')),('model',model)]),grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=2);g.fit(a,y);fits.append((name,g));rows.append({'scenario':s,'model':name,'cv_rmse':-g.best_score_,'params':str(g.best_params_)})
  name,g=max(fits,key=lambda v:v[1].best_score_); p=g.best_estimator_; pred=p.predict(b);joblib.dump(p,out/f'{s}_model.joblib');assert np.allclose(joblib.load(out/f'{s}_model.joblib').predict(b),pred)
  q=pd.DataFrame({'actual':z,'predicted':pred},index=b.index);q['residual']=q.actual-q.predicted;q.to_csv(out/f'{s}_predictions.csv',index_label='row_id')
  meta[s]={'model':name,'cv_rmse':-g.best_score_,'MAE':mean_absolute_error(z,pred),'RMSE':root_mean_squared_error(z,pred),'R2':r2_score(z,pred),'required_inputs':list(a.columns),'params':g.best_params_}
  for k,v in q.join(clusters[['cluster']]).groupby('cluster'):audits.append({'scenario':s,'cluster':k,'n':len(v),'MAE':mean_absolute_error(v.actual,v.predicted),'RMSE':root_mean_squared_error(v.actual,v.predicted)})
 pd.DataFrame(rows).to_csv(out/'cv_comparison.csv',index=False);pd.DataFrame(audits).to_csv(out/'cluster_audit.csv',index=False);(out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':run()
