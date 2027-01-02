"""Reproduce detached source derivation from pinned original, no runtime exec."""
import hashlib,sys
from pathlib import Path
src=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(src).hexdigest()=='8461247e20fbcef22d73ce70a81213608a9f6a646487532792fbbac5449db8ac'
body=src.decode().split('def read_cutset_count(',1)[1]
body='def read_projected_count('+body
body=body.replace("if type(intent)is not CutsetIntent or type(limits)is not CutsetBudget or method not in ('condition_bucket','condition_stream','direct_stream','condition_grouped') or method=='direct_stream' and intent.include_conditions or type(budget)is not int or not 0<=budget<=MAX_WORK:", "if type(intent)is not CutsetIntent or type(limits)is not CutsetBudget or type(method)is not str or method not in FIXED+ADAPTIVE or intent.include_conditions or intent.selected_assignments or intent.expand_all or type(budget)is not int or not 0<=budget<=MAX_WORK:")
body=body.replace("group_count=reused=residual_computations=conceptual_cells=0\n    def finish", "group_count=reused=residual_computations=conceptual_cells=0\n    requested=method;selection_work=0;decision=None;prep=None;preparation_work=0;front_work=0\n    def finish")
body=body.replace("return CutsetResult(i.owner", "result=CutsetResult(i.owner")
body=body.replace("conceptual_message_cells=conceptual_cells if count_ok else 0)\n    try:", "conceptual_message_cells=conceptual_cells if count_ok else 0)\n        return ProjectedCountResult(requested,method,decision if current else None,selection_work,preparation_work,front_work,result)\n    try:")
body=body.replace("        cached=None\n        if method=='direct_stream':", """        front_work=m.work\n        if requested in ADAPTIVE:
            mark=m.work
            try:
                decision,prep,preparation_work=_decide(requested,i,cutset,order,bags,domains,relations,other,universe,m)
                method=decision.method
            finally:selection_work=m.work-mark-preparation_work
        cached=None
        if method=='direct_stream':""")
body=body.replace("            producer=_prepare(i,cutset,order,relations,m);verifier=_prepare_independent(i,cutset,order,other,m)\n            crossing,constant,factor_count=_verify_prepared_once(producer,verifier,m)", """            if prep is None:
                producer=_prepare(i,cutset,order,relations,m);verifier=_prepare_independent(i,cutset,order,other,m)
                crossing,constant,factor_count=_verify_prepared_once(producer,verifier,m)
            else:producer,verifier,crossing,constant,factor_count=prep""")
# Exact producer stream specialization uses internally produced semijoin
# state, no external input or independent-verifier reuse.
f=Path(sys.argv[3]).read_bytes()
assert hashlib.sha256(f).hexdigest()=='c3678656d71dd99ede77dcc4cdbf804cbabf0bc1d398b262cdc2271d04432472'
stream='def _stream_prepared('+f.decode().split('def _enumerate_stream(',1)[1].split('def _independent_stream_count(',1)[0].replace('collect_assignments=False):','collect_assignments=False,*,_internal_semijoin):').replace('domains,possible=_semijoin(i,rels,m)','domains,possible=_internal_semijoin')
body=body.replace('count,_,_,cached=_enumerate_stream(i,(),(),relations,limits,m,False,intent.expand_all)', 'count,_,_,cached=_stream_prepared(i,(),(),relations,limits,m,False,intent.expand_all,_internal_semijoin=prep[1]) if prep is not None and prep[0]==\"semijoin\" else _enumerate_stream(i,(),(),relations,limits,m,False,intent.expand_all)')
body=body.replace('if prep is None:', 'if prep is None or prep[0]==\"semijoin\":')
p=Path(sys.argv[2]);header=Path(__file__).with_name('projected_count_router_header.txt').read_text()
p.write_text(header+'\n'+stream+'\n'+body)
