import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from feature_engineering import add_engineered_features, add_behavioral_features

def risk(g):
    return pd.cut(g, [-1,9,14,20], labels=['High','Medium','Low']).astype(str)

def preprocess(early=False, engineered=True):
    steps=[]
    if engineered: steps.append(('engineering',FunctionTransformer(add_behavioral_features if early else add_engineered_features,validate=False)))
    steps.append(('transform',ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),make_column_selector(dtype_include='number')),('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),make_column_selector(dtype_exclude='number'))])))
    return Pipeline(steps)
