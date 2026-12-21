"""Educational binary, uniform-weight Euclidean KNN. NumPy only."""
import numpy as np
class ScratchKNN:
    def __init__(self,k=5): self.k=k
    def fit(self,X,y):
        self.X=np.asarray(X,dtype=float); self.y=np.asarray(y,dtype=int)
        if not 1<=self.k<=len(self.X): raise ValueError('Invalid k')
        return self
    def predict_proba(self,X):
        scores=[]
        for row in np.asarray(X,dtype=float):
            dist=np.sum((self.X-row)**2,axis=1)
            idx=np.argsort(dist,kind='stable')[:self.k]
            scores.append(self.y[idx].mean())
        p=np.asarray(scores); return np.column_stack([1-p,p])
    def predict(self,X): return (self.predict_proba(X)[:,1]>.5).astype(int)
