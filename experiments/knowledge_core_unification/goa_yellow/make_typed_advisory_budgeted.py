"""Reproduce versioned source from pinned exact typed adviser."""
from pathlib import Path
from hashlib import sha256
import sys
src=Path(sys.argv[1]).read_bytes()
assert sha256(src).hexdigest()=='d0cc7600cc740428882eca9304ad9ec62a7288a60332c83a4a11a1bfb9867596'
body='def _advise('+src.decode().split('def advise_current_fixture_voi(',1)[1]
body=body.replace('policy_bytes,budget,mode):','policy_bytes,budget,mode,post_grant,shared):',1)
body=body.replace("    m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)","    if type(post_grant) is not int or not 1<=post_grant<=MAX_ADVISORY_WORK or type(shared) is not bool:raise ValueError('explicit bounded post grant and adapter')\n    requested=mode;used=None;gate=None;m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)")
body=body.replace("        return TypedVOIAdvisory(","        original=TypedVOIAdvisory(",1)
body=body.replace("m.freeze(),budget,provider_work,qualified,qualified)\n    try:","m.freeze(),budget,provider_work,qualified,qualified)\n        return RoutedTypedVOI(original,requested,used,post_grant,qualified and suggested is not None and m.left>=post_grant,shared,gate if qualified else None,shared)\n    try:",1)
body=body.replace("mode not in ('filtered_static','filtered_frozen')","mode not in ('filtered_static','filtered_frozen','budget_admissible')",1)
body=body.replace("        for q in queries:\n            r,cost=_read_current(binding,world,pin,laws,q,m)","        prepared=_prepare_shared(binding,world,pin,laws,queries,m) if shared else None\n        for q in queries:\n            r,cost=_read_shared(binding,world,pin,laws,q,m,prepared) if shared else _read_current(binding,world,pin,laws,q,m)")
needle="        if cheap_fee+bound_fee+(m.c['rich_features']-rich_start)+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')\n        m.pay('selection',selection_fee)"
repl="""        feature_work=cheap_fee+bound_fee+(m.c['rich_features']-rich_start)
        static_fee=1+n;frozen_fee=6+4*n
        common_output=8+n+6+MAX_OFFERS*4+2*POLICY_HASH_WORK
        positive_action=any(f.upper>0 for f in out)
        sf=positive_action and feature_work+static_fee<=FEATURE_GRANT and m.left>=static_fee+common_output+post_grant
        ff=positive_action and feature_work+frozen_fee<=FEATURE_GRANT and m.left>=frozen_fee+common_output+post_grant
        if mode=='budget_admissible':
            # Reuse the already charged base1 policy dispatch in both original
            # fee schedules for this constant affordability gate. No added
            # inference fee or new work on the static fallback boundary.
            mode='filtered_frozen' if ff else 'filtered_static'
            selection_fee=frozen_fee if ff else static_fee
        used=mode
        gate=AdvisoryGrantDecision(m.left,common_output,feature_work,static_fee,frozen_fee,sf,ff,positive_action)
        if feature_work+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')
        m.pay('selection',selection_fee)"""
assert needle in body;body=body.replace(needle,repl,1)
header=Path(__file__).with_name('typed_advisory_budgeted_header.txt').read_text()
Path(sys.argv[2]).write_text(header+'\n'+body)
