"""Factorized actual sensory context residual, prospective online route only."""
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import Gibbs,P,softmax,L2
class ContextGibbs:
    def __init__(self,w):self.base=Gibbs(.3,1.,w);self.context=np.zeros((4,64))
    @staticmethod
    def normalize(x):
        x=np.asarray(x,dtype=float).reshape(-1);assert x.shape==(64,) and np.isfinite(x).all();n=np.linalg.norm(x);return x/n if n>0 else x
    def predict(self,f,x):
        x=self.normalize(x);return softmax((f@self.base.w+P@self.context@x)/self.base.temp)
    def advance(self,f,x,p,y):
        x=self.normalize(x);self.base.advance(f,p,y);self.context=(1-.3*L2)*self.context+.3*np.outer(P[y]-p@P,x)
