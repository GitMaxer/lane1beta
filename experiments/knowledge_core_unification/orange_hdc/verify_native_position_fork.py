"""Independent native position fork evaluation and ancestry integrity."""
import json,sys,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from verify_native_source_dht_fork import run as base

def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);baseline=base(path,assets,True,'cue_token_strict'in x['arms'],'cue_token_predecision'in x['arms']);require(x['position_shadow_exact'],'exact native bound passive observer witness')
    a=x['arms']['cue_token_bound'];o=x['arms']['cue_token_position_shadow'];p=x['arms']['cue_token_position']
    require(all(a[k]==o[k]for k in ('evaluations','actual_retrieval','actual_vote_trace','actual_mesh_recall_trace','preconditions')),'full native shadow parity')
    require(x['negative']==x['negative_position'] and all(z['status']!='qualified_position_return'for z in x['negative_position_trace']),'negative free behavior parity and no projection')
    panel={q.source_id:q for q in rp.source_panel()};ids={};tokens={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];eid=w['episode_id'];q=panel[l['sid']];ids[eid]=q.key+(q.context.literal,q.operation)
        cr=l['native_status']['token_credit_receipts'];require([r['target_position']for r in cr]==list(range(len(cr))) and all(r['prefix_ids']==[z['target_token_id']for z in cr[:i]]for i,r in enumerate(cr)),'actual ordered native teacher token history')
        tokens[eid]=tuple(r['target_token_id']for r in cr)
    reports={}
    for name,y in [('shadow',o),('position',p)]:
        rows=[]
        for t in y['position_trace']:
            if t['status'] not in ('qualified_shadow','qualified_position_return'):continue
            q=panel[t['source']];k=q.key+(q.context.literal,q.operation);pos=len(t['prefix']);native=t['native_votes'];projected=t['projected_votes'];anc=t['projected_ancestry']
            require(bool(projected) and set(anc)==set(projected)and all(v<=native[tok]for tok,v in projected.items()),'actual native vote subset')
            for tok,eids in anc.items():
                require(eids and set(eids)<=set(t['native_ancestry'][tok]) and all(ids[e]==k and pos<len(tokens[e])and str(tokens[e][pos])==tok for e in eids),'independent stored native positional ancestry')
            rows.append(dict(source=t['source'],position=pos,raw_count=len(native),position_count=len(projected),raw_eos='50256'in native,position_eos='50256'in projected))
        reports[name]=dict(correct=y['correct'],admitted=len(rows),rows=rows,status_counts={s:sum(t['status']==s for t in y['position_trace'])for s in sorted({t['status']for t in y['position_trace']})})
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),base=baseline,position=reports,exact_shadow=True,negative_exact=True,no_output_substitution=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))
