"""Descriptive causal contrasts on exact native factorial receipt cells."""
import json,sys
from pathlib import Path
NAMES=('C0W0','C0W1','C1W0','C1W1')
def audit(x):
    r=x['arms']['phase_balanced']['B_fork'];a=r['B_arms']['causal_factorial'];out={}
    panels={k:a['cells'][k]['rows']for k in NAMES};panels['zero']=a['zero']['gate']['rows']
    for sid in r['A']:
        rows={}
        for name,p in panels.items():
            v=p[sid];m=v['mesh'][0];q=v['rows'][0]
            rows[name]=dict(correct=v['correct'],output=v['output'],finish=v['finish'],feature_sha=q['feature_sha'],input_sha=m['input_sha'],scores_sha=q['scores_sha'],target_margin=q.get('target_margin'),target_minus_eos=q.get('target_minus_eos'),eventful=m['eventful'],trace_status=m['trace_status'])
        vals=[rows[n]['target_margin']for n in NAMES]
        contrasts=None
        if all(v is not None for v in vals):
            m00,m01,m10,m11=vals
            contrasts=dict(W_effect_at_C0=m01-m00,W_effect_at_C1=m11-m10,remaining_state_effect_at_W0=m10-m00,remaining_state_effect_at_W1=m11-m01,interaction=m11-m10-m01+m00)
        comparisons={}
        for p,q in (('C0W0','C0W1'),('C1W0','C1W1'),('C0W0','C1W0'),('C0W1','C1W1'),('C0W0','zero'),('C1W0','zero')):
            comparisons[p+'__'+q]={k:rows[p][k]==rows[q][k]for k in ('feature_sha','input_sha','scores_sha')}
        out[sid]=dict(receipts=rows,margin_contrasts=contrasts,hash_parity=comparisons)
    return dict(seed=x['seed'],outcome=a['outcome'],remaining_state='all native runtime except one speech projector tensor plus coherent source sidecar; not isolated chemistry',sources=out,limitations='Target margin is against the current strongest vocabulary competitor; interaction is descriptive, not an additive decomposition of individual synapses. Byte-identical feature hash is link evidence, not continuous feature distance. Zero trial other-state may differ from full trial.')
if __name__=='__main__':print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_text())),indent=2))
