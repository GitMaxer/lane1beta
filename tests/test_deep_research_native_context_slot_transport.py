import numpy as np
import pytest
import torch
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,transport_residual,signature

def decode(t):
    return ' '+str(t) if 100<=t<=999 else ' word'


def model():
    return fit_context_slot([[(1,2,x,3) for x in (100,101,102)],[(5,2,x,4) for x in (100,101,102)],[(7,8,9,x,3) for x in (100,101,102)],[(6,8,9,x,4) for x in (100,101,102)]],decode,2)


def test_learned_context_generalizes_to_new_fillers_and_wording():
    m=model();assert m.reference_slot==2 and m.patterns==(((2,),(3,4)),((8,9),(3,4)))
    assert locate([6,7,8,9,199,3],m,decode)==(4,'unique',1)
    assert locate([6,2,188,4],m,decode)==(2,'unique',1)
    assert locate([7,9,199,3],m,decode)==(None,'missing',0)


def test_decline_multiple_wrong_type_and_moved_training_column():
    m=model();assert locate([2,199,4,8,9,198,3],m,decode)==(None,'ambiguous',2)
    assert locate([6,2,17,4],m,decode)==(None,'wrong_type',1)
    with pytest.raises(ValueError):fit_context_slot([[(1,2,x,3) for x in (100,101,102)],[(5,2,x,4) for x in (102,101,100)]],decode,2)


def test_only_active_residual_changes_and_stock_parity_when_already_aligned():
    m=model();phase={'center':torch.zeros(4,64,dtype=torch.float64),'rms':torch.tensor([0.,0.,1.,0.],dtype=torch.float64)}
    v=np.eye(64)[:5];stock=np.zeros((4,64));stock[2]=v[2]
    r,changed=transport_residual(v,phase,m,4,stock,0)
    assert changed and np.array_equal(r[2],v[4]) and np.array_equal(r[:2],stock[:2]) and np.array_equal(r[3],stock[3])
    r,changed=transport_residual(v,phase,m,2,stock,0);assert not changed and r is stock
    assert signature(' 53')==signature(' 9') and signature(' blue')!=signature(' 53')


def test_shadow_veto_never_promotes_and_has_word_boundaries():
    from tools.probes.deep_research.native_context_slot_transport import ContextSlotMap,shadow_context_veto
    m=ContextSlotMap(0,(((1,),(3,)),((2,4),(3,))),(('Zs','Nd'),))
    labels={1:' element',2:' atomic',4:' number'};dec=labels.__getitem__
    assert shadow_context_veto('Element 42? atomic number 17?',m,dec,4)['veto']
    assert not shadow_context_veto('elementary request, atomic number 17?',m,dec,4)['veto']
    assert not shadow_context_veto('Element 42?',m,dec,None)['accepted']


def test_shadow_bpe_veto_uses_complete_context_not_bare_word():
    from tools.probes.deep_research.native_context_slot_transport import ContextSlotMap,shadow_bpe_context_veto
    m=ContextSlotMap(0,(((1,),(3,)),((2,4),(3,))),(('Zs','Nd'),))
    labels={1:' element',2:' atomic',4:' number',3:'?',9:' 53',8:' with'};dec=labels.__getitem__
    assert shadow_bpe_context_veto('Element 53? Atomic number 53?',m,lambda _: [1,9,3,2,4,9,3],dec,5)['veto']
    assert not shadow_bpe_context_veto('element with atomic number 53?',m,lambda _: [1,8,2,4,9,3],dec,4)['veto']
    assert not shadow_bpe_context_veto('Atomic number 53?',m,lambda _: [2,4,9,3],dec,None)['accepted']
