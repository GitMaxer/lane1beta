"""Detached exact frozen synthetic VOI suggestion. No HKB/current authority."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json,math
POLICY_SHA='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
KEYS=frozenset(('role','reach','completion','cheapest','pair','guard','guaranteed','terminal','guard_paths','guard_total','upper'))
@dataclass(frozen=True)
class ShadowSuggestion:
    status:str
    baseline_index:int|None
    suggested_index:int|None
    switched:bool
    inference_work:int
    reason:str
    authoritative_current_view:bool=False
    hkb_write_permitted:bool=False
    execution_permitted:bool=False
    production_admitted:bool=False

def _validate(f):
    if type(f) is not dict or set(f)!=KEYS:raise ValueError('exact bounded aggregate feature schema only')
    if type(f['role']) is not str or f['role'] not in ('a','b','mode'):raise ValueError('unsupported explicit role class')
    ints=KEYS-{'role','completion'}
    if any(type(f[k]) is not int or f[k]<0 for k in ints):raise ValueError('exact nonnegative integers required')
    if type(f['completion']) is not float or not math.isfinite(f['completion']) or not 0<=f['completion']<=1:raise ValueError('bounded completion proxy')
    if not 0<=f['terminal']<=f['guaranteed']<=f['upper']<=f['reach']<=3:raise ValueError('inconsistent conditional reach')
    if f['guard']!=int(f['role']=='mode') or f['pair'] not in (0,1) or not 0<=f['guard_paths']<=f['guard_total']<=2*f['reach'] or f['cheapest']>2048:raise ValueError('inconsistent bounded aggregate feature')
    if f['guard'] and f['upper']!=min(f['reach'],f['guard_paths']):raise ValueError('guard reach upper mismatch')
    if not f['guard'] and (f['upper']!=f['reach'] or f['guard_paths'] or f['guard_total']):raise ValueError('body reach upper mismatch')

def load_frozen(path):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=POLICY_SHA:raise ValueError('exact frozen policy source required')
    p=json.loads(raw)
    if p['champion']!='guarantee':raise ValueError('unexpected baseline')
    return raw

def _bucket(f):
    return (f['guard'],f['reach'],f['guaranteed'],f['terminal'],f['guard_paths'],f['guard_total'],f['pair'],round(f['completion'],3),f['upper'])

def suggest(features,policy_bytes):
    """Advisory only, inputs NOT authenticated as actual current proof.
    
    No access to Map, provider, labels, source IDs, external action or memory.
    Meter is prior fixed inference quote; callers separately charge feature
    acquisition and actual action. Exact immutable policy table recognized
    only via load_frozen in this detached benchmark, no runtime admission.
    """
    if type(policy_bytes) is not bytes or sha256(policy_bytes).hexdigest()!=POLICY_SHA:raise ValueError('exact frozen policy bytes required')
    p=json.loads(policy_bytes)
    table={tuple(k):(v['lower'],v['upper']) for k,v in p['learned_table']}
    if type(features) is not tuple or len(features)>3:raise ValueError('bounded explicit three-request aggregate menu')
    for f in features:_validate(f)
    fee=6+3*len(features)
    if not features:return ShadowSuggestion('shadow_abstain',None,None,False,fee,'empty_advisory_menu')
    a=features;base=min(range(len(a)),key=lambda i:(-a[i]['guaranteed'],-a[i]['reach'],-a[i]['completion'],i))
    bb=table.get(_bucket(a[base]))
    if bb is None:return ShadowSuggestion('shadow_abstain',base,base,False,fee,'unsupported_baseline_bucket')
    opt=[]
    for i,f in enumerate(a):
        t=table.get(_bucket(f))
        if t is not None and t[0]>bb[1]:opt.append((-(t[0]-bb[1]),i))
    if not opt:return ShadowSuggestion('shadow_abstain',base,base,False,fee,'no_strict_supported_advantage')
    return ShadowSuggestion('shadow_suggestion',base,min(opt)[1],True,fee,'strict_frozen_owner_bound_advantage')
