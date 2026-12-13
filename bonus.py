from pathlib import Path
import json
import pandas as pd
from integration import predict
ROOT=Path(__file__).resolve().parent

def evidence():
 d=pd.read_csv(ROOT/'student-por.csv',sep=';'); g=pd.read_csv(ROOT/'Phase5_Member5/results/assignments.csv'); p=pd.read_csv(ROOT/'Phase5_Member5/results/profiles.csv'); c=json.loads((ROOT/'phase3/metadata.json').read_text()); r=json.loads((ROOT/'phase4/metadata.json').read_text()); risk=g.groupby('cluster').risk.apply(lambda x:(x=='High Risk').mean());
 return [
 ('dataset students rows size records missing duplicates',f'The dataset contains {len(d)} students and {len(d.columns)} columns; {d.isna().sum().sum()} missing cells and {d.duplicated().sum()} duplicate rows.','student-por.csv'),
 ('cluster groups behavior risk high absence study', 'Observed high-risk shares: '+ '; '.join(f'cluster {k}: {v:.2%}' for k,v in risk.items())+'. These are descriptive groups, not individual judgments.','Phase5_Member5/results/assignments.csv'),
 ('cluster group grade average mean profile', '; '.join(f'Cluster {int(x.cluster)}: {int(x.size)} students, mean final grade {x.G3:.2f}, mean absences {x.absences:.2f}' for x in p.itertuples(index=False))+'.','Phase5_Member5/results/profiles.csv'),
 ('classification risk model accuracy recall f1 early main performance', '; '.join(f'{s}: {v["model"]}, accuracy {v["test_accuracy"]:.2%}, macro F1 {v["test_macro_f1"]:.2%}, high-risk recall {v["high_recall"]:.2%}' for s,v in c.items())+'.','phase3/metadata.json'),
 ('regression grade prediction rmse mae r2 model early main performance', '; '.join(f'{s}: {v["model"]}, RMSE {v["RMSE"]:.3f}, MAE {v["MAE"]:.3f}, R² {v["R2"]:.3f}' for s,v in r.items())+'.','phase4/metadata.json'),
 ('correlation factors associated grades study failures g1 g2', 'Pearson correlations with G3: '+', '.join(f'{k}: {v:.3f}' for k,v in d[['G1','G2','failures','studytime','G3']].corr().G3.drop('G3').items())+'. Association is not causation.','student-por.csv')]

def answer(question):
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.metrics.pairwise import cosine_similarity
 entries=evidence(); corpus=[x[0] for x in entries]; v=TfidfVectorizer(stop_words='english',ngram_range=(1,2)); matrix=v.fit_transform(corpus); scores=cosine_similarity(v.transform([question]),matrix)[0]; i=int(scores.argmax());
 if scores[i]<.15: return 'I cannot verify that question from the available project evidence. Ask about dataset size, clusters, model metrics or grade correlations.', ''
 return entries[i][1],entries[i][2]

def simulate(original, changes, scenario='early'):
 allowed={'studytime','absences','schoolsup','famsup','paid','activities'}
 if not set(changes)<=allowed: raise ValueError('Unsupported intervention feature')
 modified={**original,**changes}; result=predict([original,modified],scenario).reset_index(drop=True); result.index=['Original','Modified']; return result
