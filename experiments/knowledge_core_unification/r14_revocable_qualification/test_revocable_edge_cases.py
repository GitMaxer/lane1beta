"""Narrow fixed edge cases for current revocable R14 wrapper.
Synthetic invalid grants deliberately exercise numeric guard, not real qualification."""
import numpy as np,hashlib
import conditional_transition_authority as R
from revocable_qualification import *
m=R.Model("learned",123,[]);r=R.generate(6599,"context")[0];raw=r["first"];x,f=R.source_view(raw);gate=dict(factor="context",polarity=1,qualified=True)
l=hashlib.sha256(b"synthetic-authority-negative-only").hexdigest();src=("a"*64,"b"*64);eps=.001;prior=(.5,.5)
def granted():
    v=SourceVersion(l,0,src,qualification_pin(l,0,src,model_pin(m),"context",1,eps,prior,(True,True)))
    return v,bind(m,v,gate,eps,prior,(True,True))
def q(v,b):
    return query(m,b,v,QueryWitness(l,0,raw_pin(raw)),raw)
m.v.fill(1e-10);v,b=granted();assert q(v,b)["status"]=="weak_selected_margin"
m.v[:]=1e308*np.sign(x[m.support]);v,b=granted()
with np.errstate(over="ignore",invalid="ignore"):
    assert q(v,b)["status"]=="nonfinite_scores"
m.v.fill(1e-2);v,b=granted();assert q(v,b)["status"]in ("qualified","weak_selected_margin")
assert query(m,b,v,QueryWitness(l,0,raw_pin(raw)),raw+"\ud800")["status"]=="invalid_current_model_or_source"
print("PASS near-zero nonzero, finite-weight overflow, ordinary finite, invalid Unicode source")
