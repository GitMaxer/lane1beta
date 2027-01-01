"""Source-disjoint physically calibrated charts; detached forensic evaluation."""
import numpy as np

def chart(train,test):
    a=np.asarray(train,dtype=float);b=np.asarray(test,dtype=float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite FIT and held geometry')
    mean=a.mean(0);x=a-mean;g=x@x.T;e=float(np.linalg.eigvalsh(g)[-1])
    if e<=1e-30:return np.zeros((len(b),len(a))),0.
    reg=.01*e;return np.linalg.solve(g+np.eye(len(a))*reg,x@(b-mean).T).T,reg

def predict(coeff,field):
    y=np.asarray(field,dtype=float);c=np.asarray(coeff,dtype=float)
    if c.ndim!=2 or y.ndim!=2 or c.shape[1]!=len(y):raise ValueError('FIT field alignment')
    return y.mean(0)+c@(y-y.mean(0))
