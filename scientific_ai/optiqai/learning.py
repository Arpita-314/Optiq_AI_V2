"""Seeded supervised inverse surrogate with independent test data.
Synthetic demonstration only. Uses ridge regression on normalized spectra.
"""
import numpy as np
from .models import reflectance
from .core import fit,Measurement

def benchmark(seed=42,train_count=256,test_count=32):
    if not 16<=train_count<=4096 or not 1<=test_count<=256: raise ValueError("Invalid sample count")
    rng=np.random.default_rng(seed)
    w=np.linspace(450,850,80)
    def sample(n):
        d=rng.uniform(80,160,n)
        x=np.stack([reflectance(w,t) for t in d])+rng.normal(0,.002,(n,len(w)))
        return x,d
    x,y=sample(train_count); test,target=sample(test_count)
    mean=x.mean(axis=0); scale=x.std(axis=0).clip(1e-8)
    def features(z):
        a=(z-mean)/scale
        return np.column_stack([np.ones(len(a)),a,a*a])
    design=features(x); penalty=np.eye(design.shape[1])*.1;penalty[0,0]=0
    weights=np.linalg.solve(design.T@design+penalty,design.T@y)
    predicted=features(test)@weights
    baseline=np.array([fit(lambda t:reflectance(w,t[0]),Measurement(s,.002),[120],([80],[160]))["theta"][0] for s in test])
    return {"synthetic":True,"seed":seed,"train_count":train_count,"test_count":test_count,
            "surrogate_mae_nm":float(np.mean(abs(predicted-target))),
            "classical_mae_nm":float(np.mean(abs(baseline-target))),
            "constant_mae_nm":float(np.mean(abs(y.mean()-target)))}
