import numpy as np
import pytest
from ziwago.memory.native_knowledge_core import ROLES
from ziwago.memory.native_knowledge_port import Lane
from ziwago.memory.native_role_resonance import PhaseGOA


def lanes():
    return tuple(Lane('source',r,0,np.eye(64,dtype=np.float32)[i],.5) for i,r in enumerate(ROLES))


def test_goa_phase_local_invariant_and_no_rewriting():
    group=lanes()
    fit=PhaseGOA.fit([(0,'object',.1,1.,1.),(0,'relation',.1,2.,1.),
                      (0,'context',.1,100.,0.),(1,'object',.1,4.,1.),
                      (1,'relation',.1,1.,1.)])
    assert fit.order(0,group)==(group[1],group[0],group[2])
    assert fit.order(1,group)==group
    assert fit.order(2,group)==group
    assert all(not l.values.flags.writeable for l in group)


def test_goa_no_evidence_no_adaptation_and_no_imputation():
    assert not PhaseGOA.fit([]).ranks
    assert not PhaseGOA.fit([(0,'object',.1,0.,1.),(0,'relation',.1,2.,1.)]).ranks
    assert not PhaseGOA.fit([(0,'object',.2,1.,1.),(0,'relation',0.,2.,1.)]).ranks
    with pytest.raises(ValueError):PhaseGOA.fit([(0,'object',.1,float('nan'),1.)])
    with pytest.raises(ValueError):PhaseGOA.fit([(0,'unknown',.1,2.,1.)])
    with pytest.raises(ValueError):PhaseGOA.fit([(0,'object',-.1,2.,1.)])


def test_goa_missing_role_slots_stay_fixed():
    group=lanes()
    fit=PhaseGOA.fit([(0,'object',.1,1.,1.),(0,'context',.1,4.,1.)])
    assert fit.order(0,group)==(group[2],group[1],group[0])
    assert fit.order(0,group[:2])==group[:2]


def test_scope_restores_native_constructor_and_refuses_ambiguous_source():
    from types import SimpleNamespace
    from ziwago.memory import native_knowledge_port as port
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode
    from ziwago.memory.native_role_resonance import role_session, RoleWindow
    b=NativeKnowledgeCore(1)
    h=HarmonicCode.from_fields(b.layout,[np.ones(n) for n in b.layout.roles])
    owner=SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=1,columns=[]))
    orig=port.Window;before=b.fingerprint()
    with role_session(owner,b,source=h,record_dendrites=False,budget=1) as receipt:
        assert receipt==[] and port.Window is not orig
        assert port._SESSION.get().owner is owner
    assert receipt==[] and port.Window is orig and port._SESSION.get() is None
    with pytest.raises(RuntimeError,match='synthetic exception'):
        with role_session(owner,b,source=h,record_dendrites=False,budget=1):
            raise RuntimeError('synthetic exception')
    assert port.Window is orig and port._SESSION.get() is None
    assert b.fingerprint()==before
    with pytest.raises(ValueError):
        with role_session(owner,b):pass
