"""Run unchanged existing fixture assertions with an independent detached candidate.
No test source modification, no main write. Scope explicitly excludes scene-continuity
until its own partner/extra forward derivative is separately qualified.
"""
import sys,torch,pytest
from ziwago.cognition.language import scalable_events as se
from population_adjoint import adjusted_credit
old_encode=se.encode;old_credit=se.local_credit

def encode(loop,*args,**kwargs):
    if loop.architecture_id not in (loop.ARCHITECTURE,loop.ROLE_PRODUCT):
        raise ValueError('Detached candidate does not qualify unsupported representation')
    f,mask=old_encode(loop,*args,**kwargs);p=f[:,384:512];length=p.norm(dim=1,keepdim=True)
    f=f.clone();f[:,384:512]=torch.where(length>1e-6,p/length.clamp_min(1e-30),p)
    return f,mask

def credit(loop,frames,previous,onset,c):
    return old_credit(loop,frames,previous,onset,adjusted_credit(loop,onset,c))

try:
    se.encode=encode;se.local_credit=credit
    rc=pytest.main(['-q','tests/test_scalable_events.py','tests/test_scalable_credit.py','-k','not scene-continuity','--tb=line'])
finally:se.encode=old_encode;se.local_credit=old_credit
sys.exit(rc)
