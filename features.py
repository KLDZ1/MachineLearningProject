"""Deterministic, price-free feature engineering; no statistics are fitted here."""
import numpy as np
import pandas as pd
RAW = ['carat','cut','color','clarity','depth','table','x','y','z']
GRADES = {'cut':['Fair','Good','Very Good','Premium','Ideal'],
          'color':list('JIHGFED'),
          'clarity':['I1','SI2','SI1','VS2','VS1','VVS2','VVS1','IF']}
NUM = ['carat','depth','table','x','y','z']
FEATURES = RAW + ['volume_proxy','roundness']
def engineer(raw):
    x = raw[RAW].copy()
    for c in NUM:
        x[c] = pd.to_numeric(x[c], errors='coerce')
        x.loc[x[c]<=0,c] = np.nan
    for c, levels in GRADES.items():
        x[c] = x[c].map({v:i for i,v in enumerate(levels)}).astype(float)
    x['volume_proxy'] = x.x*x.y*x.z
    x['roundness'] = np.minimum(x.x,x.y)/np.maximum(x.x,x.y)
    return x[FEATURES]
