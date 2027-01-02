"""New one-action hard-zero advisory filter, no edit of frozen historical policy."""
import json
from hashlib import sha256
try:
    from .frozen_voi_shadow import POLICY_SHA,_validate,_bucket,ShadowSuggestion
except ImportError:
    from frozen_voi_shadow import POLICY_SHA,_validate,_bucket,ShadowSuggestion
def suggest_filtered(features,policy_bytes,*,learn=False):
    """Advisory only, requires external exact current bound proof.
    Raw features alone do not authenticate current scope, provider or gain.
    All original visible aggregates remain unchanged; no table refit.
    """
    if type(policy_bytes) is not bytes or sha256(policy_bytes).hexdigest()!=POLICY_SHA:raise ValueError('exact frozen policy bytes required')
    if type(learn) is not bool:raise ValueError('explicit static/learned mode')
    if type(features) is not tuple or len(features)>3:raise ValueError('bounded aggregate menu')
    for f in features:_validate(f)
    # Exact structural precondition is not inferred/authenticated here.
    eligible=[i for i,f in enumerate(features) if f['upper']>0]
    fee=(6+4*len(features)) if learn else 1+len(features)
    if not eligible:return ShadowSuggestion('shadow_abstain',None,None,False,fee,'all_proven_zero_upper_or_empty_under_caller_contract')
    base=min(eligible,key=lambda i:(-features[i]['guaranteed'],-features[i]['reach'],-features[i]['completion'],i))
    if not learn:return ShadowSuggestion('shadow_suggestion',base,base,False,fee,'hard_zero_filtered_static')
    t={tuple(k):(v['lower'],v['upper']) for k,v in json.loads(policy_bytes)['learned_table']}
    bb=t.get(_bucket(features[base]))
    if bb is None:return ShadowSuggestion('shadow_abstain',base,base,False,fee,'unsupported_filtered_baseline_bucket')
    opt=[]
    for i in eligible:
        a=t.get(_bucket(features[i]))
        if a is not None and a[0]>bb[1]:opt.append((-(a[0]-bb[1]),i))
    if not opt:return ShadowSuggestion('shadow_abstain',base,base,False,fee,'no_strict_supported_advantage')
    return ShadowSuggestion('shadow_suggestion',base,min(opt)[1],True,fee,'strict_frozen_owner_bound_advantage_after_filter')
