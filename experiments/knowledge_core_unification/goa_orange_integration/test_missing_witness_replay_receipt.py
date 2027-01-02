import numpy as np
import pytest
from dataclasses import replace
from .contrastive_orientation import ContrastiveOrientation
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import triangular_envelope
from .candidate_set_calibration import RankedObservation,fit_candidate_set
from .missing_calibrated_witness import missing_set_witness
from .missing_witness_replay_receipt import assemble_missing_replay_receipt,verify_missing_replay_receipt,RECEIPT_BYTES

def setup():
    model=ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True)
    p=PreparedDirectedScore(model,[0.,0.],[0.,0.],[1.,1.]);names=('missing','known','other')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),names,(0.,1.,2.),'missing')for i in range(9)))
    values=np.array([[[np.nan]*3],[[.8,.1,.1]],[[.95,.025,.025]]])
    cells=tuple(triangular_envelope(z,np.array([0 if i==0 else 10]))for i,z in enumerate(values))
    kw=dict(candidates=names,cells=cells,known=((False,),(True,),(True,)))
    w=missing_set_witness(p,cal,**kw);assert w
    return p,cal,kw,w

def test_exact_replay_and_detached_receipt_compact():
    p,cal,kw,w=setup()
    r=assemble_missing_replay_receipt(w,p,cal,**kw)
    assert len(r)==RECEIPT_BYTES==37 and len(r)<w.witness_bytes
    v=verify_missing_replay_receipt(r,p,cal,**kw)
    assert v.witness==w and v.replayed and not v.execution_permitted and not v.factual_match_verified
    # Sender can assemble false claims, but cannot obtain verification.
    fake=replace(w,binding_sha='01'*32)
    with pytest.raises(ValueError):verify_missing_replay_receipt(assemble_missing_replay_receipt(fake,p,cal,**kw),p,cal,**kw)

def test_replay_rejects_inventory_calibration_scope_prefix_model_tamper():
    p,cal,kw,w=setup();r=assemble_missing_replay_receipt(w,p,cal,**kw)
    opts=[dict(kw,candidates=('missing','known','different')),dict(kw,candidates=('missing','other','known'),cells=(kw['cells'][0],kw['cells'][2],kw['cells'][1])),
          dict(kw,cells=(kw['cells'][0],triangular_envelope(np.array([[.8,.1,.1]]),np.array([9])),kw['cells'][2])),
          dict(kw,known=((True,),(True,),(True,))),dict(kw,set_engine='correlated_fast')]
    for q in opts:
        with pytest.raises(ValueError):verify_missing_replay_receipt(r,p,cal,**q)
    c=fit_candidate_set(tuple(RankedObservation('new'+str(i),kw['candidates'],(0.,1.,2.),'missing')for i in range(9)))
    with pytest.raises(ValueError):verify_missing_replay_receipt(r,p,c,**kw)
    with pytest.raises(ValueError):verify_missing_replay_receipt(r,p,replace(cal,threshold=2.0),**kw)
    new=PreparedDirectedScore(ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True),[.01,0.],[0.,0.],[1.,1.])
    with pytest.raises(ValueError):verify_missing_replay_receipt(r,new,cal,**kw)
    for bad in (r[:-1],bytes([r[0]^1])+r[1:],r[:4]+b'\xff'+r[5:],r[:-1]+bytes([r[-1]^1])):
        with pytest.raises(ValueError):verify_missing_replay_receipt(bad,p,cal,**kw)
