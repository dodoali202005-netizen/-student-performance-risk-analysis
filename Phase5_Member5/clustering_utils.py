import numpy as np
import pandas as pd
FEATURES=['studytime','failures','absences','traveltime','famrel','freetime','goout','Dalc','Walc']
BOUNDS=[(1,4),(0,3),(0, np.inf),(1,4),(1,5),(1,5),(1,5),(1,5),(1,5)]
def prepare(records):
    x=pd.DataFrame(records)[FEATURES].astype(float).copy()
    for col,(lo,hi) in zip(FEATURES,BOUNDS):
        if not (np.isfinite(x[col]) & x[col].between(lo,hi) & (x[col]%1==0)).all():
            raise ValueError(f'Invalid {col}')
    x['absences']=np.log1p(x['absences']); return x

def predict_groups(records,pipeline):
    return pipeline.predict(prepare(records))
