"""Unknown-factor recurrent cleanup and exact Cartesian comparator."""
import itertools
import numpy as np

def bipolar(x):return np.where(x>=0,1,-1).astype(np.int16)
def product(books,indices):return np.prod(np.stack([b[i] for b,i in zip(books,indices)]),axis=0,dtype=np.int16)
class Exact:
    def __init__(self,books):
        self.books=books;self.left=tuple(itertools.product(*[range(len(b)) for b in books[:2]]));self.right=tuple(itertools.product(*[range(len(b)) for b in books[2:]]));self.A=np.stack([product(books[:2],x) for x in self.left]);self.B=np.stack([product(books[2:],x) for x in self.right])
    def solve(self,q):
        scores=((self.A*q)@self.B.T).reshape(-1);i=int(np.argmax(scores));top=int(scores[i]);second=int(np.partition(scores,-2)[-2]);return self.left[i//len(self.right)]+self.right[i%len(self.right)] if top>=.5*len(q) and top-second>=.15*len(q) else None,top,top-second

def resonate(q,books,seed):
    rng=np.random.default_rng(seed);solutions={};iterations=0;D=len(q)
    for k in range(8):
        x=[b.mean(0) if k==0 else b[int(rng.integers(len(b)))].astype(float) for b in books]
        x=[v/max(np.linalg.norm(v),1e-12)*np.sqrt(D) for v in x]
        prev=None;stable=0
        for i in range(40):
            iterations+=1;choice=[]
            for j,b in enumerate(books):
                signal=q.astype(float).copy()
                for n,v in enumerate(x):
                    if n!=j:signal*=v
                scores=b@signal;idx=int(np.argmax(scores));choice.append(idx)
                # Nonlinear pattern completion: weighted positive top two,
                # retain superposed candidate estimates early; hard clean-up late.
                if i<8 and len(b)>1:
                    top=np.argsort(scores)[-2:];s=scores[top];w=np.maximum(s,0.)
                    v=(w@b[top]) if w.sum()>0 else b[idx].astype(float);x[j]=v/max(np.linalg.norm(v),1e-12)*np.sqrt(D)
                else:x[j]=b[idx].astype(float)
            choice=tuple(choice);score=int(product(books,choice)@q);solutions[choice]=score
            stable=stable+1 if choice==prev else 0;prev=choice
            if stable>=2:break
    ranks=sorted(((s,k) for k,s in solutions.items()),reverse=True);top,idx=ranks[0];gap=top-ranks[1][0] if len(ranks)>1 else top
    return idx if top>=.5*D and gap>=.15*D else None,top,gap,iterations
