"""Small delayed recurrent reference, delivery-time weights.

Opt-in budgeted mode performs one post-neuron energy debit per actually
accepted weight update. The historical unbudgeted mode remains a control.
This is isolated ZANO physiology, not native Flat/Mesh integration.
"""
import math
from fractions import Fraction
from predictive_budget import reserve,allocate

class Mesh:
    def __init__(self,n,edges,lr=.01,*,budgeted=False,reserve_fraction=.5):
        if type(n) is not int or n<1 or not 0<=lr<=1 or type(budgeted) is not bool or not 0<=reserve_fraction<=1:
            raise ValueError("configuration")
        self.n=n; self.edges=tuple(tuple(e) for e in edges); self.lr=lr
        for p,q,d,w in self.edges:
            if not (type(p) is int and type(q) is int and 0<=p<n and 0<=q<n and type(d) is int and 1<=d<=32 and -1<=w<=1):
                raise ValueError("edge")
        self.w=[e[3] for e in self.edges]
        self.trace=[0.]*len(self.edges)
        self.x=[0.]*n; self.energy=[1.]*n
        self.history=[[0.]*n for _ in range(max((e[2] for e in self.edges),default=1))]
        self.budgeted=budgeted
        self.reserve_fraction=reserve_fraction
        self.forecast=[0.]*n
        self.now=0
        self.last_receipt=None
        self._by_post=tuple(tuple(i for i,e in enumerate(self.edges) if e[1]==q) for q in range(n))

    def tick(self,drive,error=None,da=1.):
        if len(drive)!=self.n or any(not math.isfinite(v) for v in drive) or not math.isfinite(da) or not -1<=da<=1:
            raise ValueError("input")
        if error is not None and (len(error)!=self.n or any(not math.isfinite(v) or abs(v)>1 for v in error)):
            raise ValueError("error")
        if any(not math.isfinite(v) or not 0<=v<=1 for v in [*self.x,*self.energy,*self.trace,*self.forecast,*(v for row in self.history for v in row)]) or any(not math.isfinite(v) or abs(v)>1 for v in self.w):
            raise ValueError("invalid owned state")
        incoming=list(drive)
        a=-math.expm1(-1/20)
        traces=list(self.trace); proposals=[0.]*len(self.w); utility=[0.]*len(self.w)
        for i,(p,q,d,_) in enumerate(self.edges):
            pre=self.history[d-1][p]
            incoming[q]+=self.w[i]*pre
            traces[i]+=a*(pre-traces[i])
            if error is not None:
                signal=da*traces[i]*error[q]
                w=max(-1.,min(1.,self.w[i]+self.lr*da*self.energy[q]*traces[i]*error[q]))
                proposals[i]=w-self.w[i]
                utility[i]=abs(signal)
        if not all(map(math.isfinite,incoming)):
            raise ValueError("delivery overflow")
        old=self.x
        x=[v+a*(e*max(0.,math.tanh(u))-v) for v,e,u in zip(old,self.energy,incoming)]
        base=[max(0.,min(1.,e+.01*(1-e)-.02*v*e)) for e,v in zip(self.energy,old)]
        forecast=[reserve(f,v) for f,v in zip(self.forecast,old)]
        w=list(self.w); charges=[0.]*self.n
        budgets=[max(0.,e-self.reserve_fraction*f) for e,f in zip(base,forecast)]
        if self.budgeted:
            for q,ids in enumerate(self._by_post):
                plan,_=allocate([proposals[i] for i in ids],[utility[i] for i in ids],
                                base[q],forecast[q],reserve_fraction=self.reserve_fraction)
                charge=Fraction(0)
                for i,delta in zip(ids,plan):
                    before=float(self.w[i])
                    after=max(-1.,min(1.,before+delta))
                    # Rounding a final weight must not create an unaffordable
                    # change relative to the exact binary64 allocation.
                    bound=Fraction(abs(delta))
                    if abs(Fraction(after)-Fraction(before))>bound:
                        after=math.nextafter(after,before)
                    actual=abs(Fraction(after)-Fraction(before))
                    if actual>bound:
                        raise ValueError("unrepresentable weight proposal")
                    w[i]=after
                    charge+=Fraction(.1)*actual
                budget=max(Fraction(0),Fraction(base[q])-Fraction(self.reserve_fraction)*Fraction(forecast[q]))
                if charge>budget:
                    raise ValueError("plasticity overspend")
                charges[q]=float(charge)
            energy=[max(0.,e-c) for e,c in zip(base,charges)]
        else:
            for i,(_,q,_,_) in enumerate(self.edges):
                w[i]=max(-1.,min(1.,self.w[i]+proposals[i]))
                charges[q]+=.1*abs(w[i]-self.w[i])
            energy=[max(0.,e-c) for e,c in zip(base,charges)]
        receipt=dict(tick=self.now+1,budgeted=self.budgeted,budget=tuple(budgets),
                     before_debit=tuple(base),charge=tuple(charges),
                     after_debit=tuple(energy),accepted=tuple(wi-oi for wi,oi in zip(w,self.w)))
        # Commit only after proposals, debit, and bounds have been established.
        self.x,self.energy,self.w,self.trace,self.forecast=x,energy,w,traces,forecast
        self.history=[x[:]]+self.history[:-1]
        self.now+=1
        self.last_receipt=receipt
        return tuple(self.x)
