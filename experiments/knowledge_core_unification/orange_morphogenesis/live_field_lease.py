"""M89 current source field lease, transactional physical withdrawal.
Preserve causally accumulated basal dynamics when the source becomes stale.
No rewind, clearing spikes, hidden output or direct Mesh access. Disposable
diagnostic wrapper, not production activation.
"""
from copy import deepcopy
from dataclasses import dataclass
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .goal_field_receipt import resolve
from .receipt_native_handoff import install

DYNAMIC_FIELDS=('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred','_last_somatic_target','_ca_fraction_last','theta_ca','theta_ca_base','last_somatic_fep_error','last_somatic_fep_error_available','last_apical_fep_error','last_apical_fep_error_available')
FIXED_FIELDS=('alpha','w_branch_cascade','w_apical_gate')

def physical_image(tree):
    return {k:deepcopy(getattr(tree,k)) for k in DYNAMIC_FIELDS}

def equal_image(a,b):
    if set(a)!=set(b):return False
    return all(torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) and torch.is_tensor(b[k]) else a[k]==b[k] for k in a)

def withdraw(columns,original,active):
    """Stage all basal state continuations; reject partial/foreign owners.
    Stock identity retained. Current dynamic state not reset to old snapshot.
    """
    if not (len(columns)==len(original)==len(active)):raise ValueError('lease cardinality')
    staged=[]
    for c,d,w in zip(columns,original,active):
        if c.dendrite is not w or type(d)is not DendriticTree or type(w)is not WidenedDendrite or w.native_d!=d.d or w.n!=d.n or w.k!=d.k:raise ValueError('foreign lease owner')
        if not torch.equal(w.w_syn[:,:d.d],d.w_syn) or not torch.equal(w.mask[:d.d],d.mask) or any(not torch.equal(getattr(w,k),getattr(d,k)) for k in FIXED_FIELDS):raise ValueError('stock afferents changed')
        image=physical_image(w)
        if image['branch_v'].shape[1:]!=(d.n,d.k) or image['plateau'].shape!=image['branch_v'].shape or image['bap_time'].shape!=image['branch_v'].shape[:2]:raise ValueError('physical shape')
        staged.append(image)
    for c,d,img in zip(columns,original,staged):
        for k,v in img.items():setattr(d,k,v)
        d._branch_mask_cache=None;d._branch_mask_key=None;c.dendrite=d
    assert all(equal_image(physical_image(d),img) for d,img in zip(original,staged))
    return True

@dataclass
class LiveLease:
    columns:tuple
    original:tuple
    active_owners:tuple
    receipt:object
    active:bool=True
    def close(self):
        if self.active:
            withdraw(self.columns,self.original,self.active_owners);self.active=False
        return not self.active
    def enforce(self,owner,registry,raw,cue,*,expected_owner,expected_registry,expected_receipt):
        if not self.active:return False
        f=resolve(owner,registry,self.receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=expected_receipt)
        if f is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(self.columns,self.active_owners)):raise ValueError('owner changed during lease')
        return True
def begin(columns,owner,registry,receipt,raw,cue,*,expected_owner,expected_registry,expected_receipt,seed,gain,pretrained=None):
    columns=tuple(columns);ok,original=install(columns,owner,registry,receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=expected_receipt,seed=seed,gain=gain,pretrained=pretrained)
    return LiveLease(columns,original,tuple(c.dendrite for c in columns),receipt) if ok else None
