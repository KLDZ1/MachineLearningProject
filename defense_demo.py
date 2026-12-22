"""Instructor-selected changes: validation only, never overwrite final model."""
import argparse
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from train import ROOT, pipeline, metrics, SEED, PRICE_CUTOFF
from features import engineer, FEATURES
p=argparse.ArgumentParser(); p.add_argument('--k',type=int,default=7); p.add_argument('--depth',type=int,default=5); 
p.add_argument('--threshold',type=float,default=.2); p.add_argument('--drop',choices=FEATURES); a=p.parse_args()
assert a.k>=1 and a.depth>=1 and 0<=a.threshold<=1
raw=pd.read_csv(ROOT/'data/diamonds.csv'); split=pd.read_csv(ROOT/'results/split_indices.csv'); 
tr=raw.loc[split.loc[split.split=='train','original_row']]; 
va=raw.loc[split.loc[split.split=='validation','original_row']]
x,y=engineer(tr),(tr.price>=PRICE_CUTOFF).astype(int); 
v,z=engineer(va),(va.price>=PRICE_CUTOFF).astype(int)
if a.drop: x=x.drop(columns=a.drop); 
v=v.drop(columns=a.drop)
for name,model in [('KNN',KNeighborsClassifier(a.k)),
('Tree',DecisionTreeClassifier(max_depth=a.depth,random_state=SEED)),
('Logistic Regression',LogisticRegression(C=10,max_iter=1500))]:est=pipeline(model).fit(x,y); 
print(name,'train',metrics(y,est.predict_proba(x)[:,1],a.threshold)); 
print(name,'validation',metrics(z,est.predict_proba(v)[:,1],a.threshold))
print('Educational uncalibrated scores; threshold experiment only. Frozen test and application unchanged.')
