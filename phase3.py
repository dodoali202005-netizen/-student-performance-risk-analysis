import pandas as pd, numpy as np, joblib, json
from pathlib import Path
from shared import preprocess
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectPercentile,f_classif
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score,recall_score,classification_report,ConfusionMatrixDisplay
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    out=Path('phase3');out.mkdir(exist_ok=True); X=pd.read_csv('phase2/X_train.csv',index_col=0); T=pd.read_csv('phase2/X_test.csv',index_col=0); y=pd.read_csv('phase2/y_train.csv',index_col=0).risk; z=pd.read_csv('phase2/y_test.csv',index_col=0).risk
    rows=[]; audit=[]; meta={}; cv=StratifiedKFold(5,shuffle=True,random_state=42)
    specs=[('Dummy',DummyClassifier(strategy='most_frequent'),{}),('Logistic',LogisticRegression(max_iter=3000),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),('Tree',DecisionTreeClassifier(random_state=42),{'model__max_depth':[3,6,None],'model__class_weight':[None,'balanced']}),('Forest',RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),{'model__max_depth':[6,None],'model__class_weight':[None,'balanced']}),('SVM',SVC(probability=True,random_state=42),{'model__C':[.5,2],'model__class_weight':[None,'balanced']}),('Boosting',GradientBoostingClassifier(random_state=42),{'model__max_depth':[1,2],'model__n_estimators':[50,100]})]
    for early in [False,True]:
        s='early' if early else 'main'; a=X.drop(columns=['G1','G2']) if early else X;b=T[a.columns]; fits=[]
        for name,model,grid in specs:
            p=Pipeline([('prep',preprocess(early)),('select','passthrough'),('model',model)]); grid=dict(grid)
            if name!='Dummy':grid['select']=['passthrough',SelectPercentile(f_classif,percentile=50)]
            g=GridSearchCV(p,grid,cv=cv,scoring='f1_macro',n_jobs=2);g.fit(a,y);fits.append((name,g));rows.append(dict(scenario=s,model=name,cv_macro_f1=g.best_score_,params=str(g.best_params_)))
        name,g=max(fits[1:],key=lambda q:q[1].best_score_);p=g.best_estimator_; pred=p.predict(b);joblib.dump(p,out/f'{s}_model.joblib');assert np.array_equal(joblib.load(out/f'{s}_model.joblib').predict(b),pred)
        report=classification_report(z,pred,output_dict=True,zero_division=0);meta[s]={'model':name,'cv_macro_f1':g.best_score_,'test_accuracy':accuracy_score(z,pred),'test_macro_f1':f1_score(z,pred,average='macro'),'high_recall':report['High']['recall'],'required_inputs':list(a.columns),'report':report};pd.DataFrame({'actual':z,'predicted':pred},index=b.index).to_csv(out/f'{s}_predictions.csv',index_label='row_id');ConfusionMatrixDisplay.from_predictions(z,pred,labels=['High','Medium','Low']);plt.title(s);plt.tight_layout();plt.savefig(out/f'{s}_confusion.png');plt.close()
        c=pd.read_csv('cluster_assignments.csv').set_index('row_id'); assert set(c[c.split=='test'].index)==set(b.index)
        q=pd.DataFrame({'actual':z,'predicted':pred}).join(c[['cluster']]);
        for k,v in q.groupby('cluster'):
            h=v.actual=='High';audit.append(dict(scenario=s,cluster=k,n=len(v),macro_f1=f1_score(v.actual,v.predicted,labels=['High','Medium','Low'],average='macro',zero_division=0),high_support=int(h.sum()),high_recall=float((v.loc[h,'predicted']=='High').mean()) if h.any() else None))
    pd.DataFrame(rows).to_csv(out/'cv_comparison.csv',index=False);pd.DataFrame(audit).to_csv(out/'cluster_audit.csv',index=False);(out/'metadata.json').write_text(json.dumps(meta,indent=2));print({k:{i:v[i] for i in ['model','cv_macro_f1','test_accuracy','test_macro_f1','high_recall']} for k,v in meta.items()})
if __name__=='__main__':run()
