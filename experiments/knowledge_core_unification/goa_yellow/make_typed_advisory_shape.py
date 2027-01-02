"""Generate exact versioned shape adviser from pinned budgeted source."""
from pathlib import Path
from hashlib import sha256
import sys
src=Path(sys.argv[1]).read_bytes()
assert sha256(src).hexdigest()=='0cd34d1ad8f513ef9c63a4d71edf1af6a4bcebc0c321d32668b3eb602a83cc6a'
body='def advise_shape_fixture_voi('+src.decode().split('def _advise(',1)[1]
body=body.replace('policy_bytes,budget,mode,post_grant,shared):','policy_bytes,budget,mode):',1)
body=body.replace("    if type(post_grant) is not int or not 1<=post_grant<=MAX_ADVISORY_WORK or type(shared) is not bool:raise ValueError('explicit bounded post grant and adapter')\n    requested=mode;used=None;gate=None;m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)","    post_grant=FIXED_ACTION_RESERVE;frozen_post_grant=FIXED_ACTION_RESERVE;static_post_grant=FIXED_ACTION_RESERVE;plan=None;shared=True\n    requested=mode;used=None;gate=None;m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)")
body=body.replace("return RoutedTypedVOI(original,requested,used,post_grant,qualified and suggested is not None and m.left>=post_grant,shared,gate if qualified else None,shared)","return ShapeRoutedVOI(original,requested,used,post_grant,qualified and suggested is not None and m.left>=post_grant,plan if qualified else None,static_post_grant,frozen_post_grant,gate if qualified else None)")
body=body.replace("mode not in ('filtered_static','filtered_frozen','budget_admissible')","mode not in ('filtered_static','budget_admissible')")
body=body.replace("menus=[];values=[];costs=[];sigs=[]","menus=[];values=[];costs=[];sigs=[];views=[]")
body=body.replace("costs.append(cost+fee);menus.append(qm);values.append(tuple(v for v,_ in r.values));sigs.append(sig)","costs.append(cost+fee);menus.append(qm);values.append(tuple(v for v,_ in r.values));sigs.append(sig);views.append(r.primary.extraction.view)")
old="""        positive_action=any(f.upper>0 for f in out)
        sf=positive_action and feature_work+static_fee<=FEATURE_GRANT and m.left>=static_fee+common_output+post_grant
        ff=positive_action and feature_work+frozen_fee<=FEATURE_GRANT and m.left>=frozen_fee+common_output+post_grant"""
new="""        eligible=tuple(i for i,f in enumerate(out) if f.upper>0);positive_action=bool(eligible)
        if eligible and feature_work+planning_fee(len(eligible))+static_fee<=FEATURE_GRANT and m.left>=planning_fee(len(eligible))+static_fee+common_output:
            plan=plan_current_shape_upper(views,sigs,candidates,eligible,m)
            feature_work+=plan.planning_work
            expected_base=min(eligible,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i))
            static_post_grant=next(a.action_grant for a in plan.actions if a.candidate_index==expected_base)
            frozen_post_grant=plan.max_action_grant
        # If planner cannot fit common feature/output budget, exact fixed
        # reserve fallback without paying its fee. No hidden outcome required.
        sf=positive_action and feature_work+static_fee<=FEATURE_GRANT and m.left>=static_fee+common_output+static_post_grant
        ff=positive_action and feature_work+frozen_fee<=FEATURE_GRANT and m.left>=frozen_fee+common_output+frozen_post_grant"""
assert old in body;body=body.replace(old,new,1)
body=body.replace("        if advice.suggested_index is not None:\n            i=advice.suggested_index","        if advice.suggested_index is not None:\n            i=advice.suggested_index\n            if plan is not None:post_grant=next(a.action_grant for a in plan.actions if a.candidate_index==i)")
# avoid StopIteration on tampered index: original range/upper checks before choice
body=body.replace("            if plan is not None:post_grant=next(a.action_grant for a in plan.actions if a.candidate_index==i)\n            if type(i)","            if type(i)")
body=body.replace("raise _Refuse('advisory_not_current_positive_upper_candidate')\n        status=","raise _Refuse('advisory_not_current_positive_upper_candidate')\n            if plan is not None:post_grant=next(a.action_grant for a in plan.actions if a.candidate_index==i)\n        status=")
# Original expected-baseline validation is retained exactly once, moved before
# mode selection so candidate reserve ranking reuses that paid check.
body=body.replace("        if eligible and feature_work", "        expected_base=min(eligible,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i)) if eligible else None\n        if eligible and feature_work",1)
body=body.replace("            expected_base=min(eligible,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i))\n","")
body=body.replace("        positive=tuple(i for i,f in enumerate(out) if f.upper>0)\n        expected_base=min(positive,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i)) if positive else None", "        positive=eligible")
header=Path(__file__).with_name('typed_advisory_shape_header.txt').read_text()
Path(sys.argv[2]).write_text(header+'\n'+body)
