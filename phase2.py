from pathlib import Path
import pandas as pd, json, joblib, sklearn
from shared import risk, preprocess
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectPercentile, f_classif

def run():
    d=pd.read_csv('student-por.csv',sep=';'); ref=pd.read_csv('regression_reference.csv',index_col=0)
    assert d.shape==(649,33) and not d.duplicated().any() and not d.isna().any().any()
    for c in ['G1','G2','G3','absences','failures','studytime']: assert (d.loc[ref.index,c].values==ref[c].values).all(),c
    test=ref.index; train=d.index.difference(test); assert len(train)==519 and len(test)==130 and test.is_unique
    out=Path('phase2');out.mkdir(exist_ok=True)
    y=risk(d.G3); X=d.drop(columns='G3'); rows=[]
    for name,idx in [('train',train),('test',test)]:
        X.loc[idx].to_csv(out/f'X_{name}.csv',index_label='row_id');pd.DataFrame({'G3':d.G3,'risk':y}).loc[idx].to_csv(out/f'y_{name}.csv',index_label='row_id')
    for early in [False,True]:
        x=X.drop(columns=['G1','G2']) if early else X; scenario='early' if early else 'main'
        for eng in [False,True]:
            for pct in [50,100]:
                p=Pipeline([('prep',preprocess(early,eng)),('select',SelectPercentile(f_classif,percentile=pct) if pct<100 else 'passthrough'),('model',LogisticRegression(max_iter=3000))]); scores=cross_val_score(p,x.loc[train],y.loc[train],cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1_macro');rows.append(dict(scenario=scenario,engineered=eng,percentile=pct,cv_macro_f1=scores.mean()))
        joblib.dump(preprocess(early).fit(x.loc[train]),out/f'{scenario}_preprocessor.joblib')
    pd.DataFrame(rows).to_csv(out/'feature_comparison.csv',index=False)
    (out/'metadata.json').write_text(json.dumps({'rows':len(d),'missing':int(d.isna().sum().sum()),'duplicates':int(d.duplicated().sum()),'train':len(train),'test':len(test),'risk_thresholds':{'High':[0,9],'Medium':[10,14],'Low':[15,20]},'sklearn':sklearn.__version__},indent=2));print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':run()
