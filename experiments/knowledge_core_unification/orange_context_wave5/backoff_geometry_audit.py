"""Diagnose physical hash changes across actual same-owner dose attempts."""
import json,sys
from pathlib import Path
from itertools import combinations

def audit(x):
    a=x['arms']['phase_balanced'];r=a['B_fork'];out=[]
    for slot in range(len(r['B'])*r['B_waves']):
        ls=[l for l in r['B_arms']['backoff_waterfill']['lessons']if l['schedule_slot']==slot]
        if len(ls)<2:continue
        first=ls[0];prior={w['source']:w for w in first['captured_old_witnesses']if w['position']==0}
        sources={}
        for s in r['A']:
            observations=[]
            for l in ls:
                v=l['transaction']['gate'][s];row=v['rows'][0];m=v['mesh'][0]
                observations.append(dict(dose=l['dose'],accepted=l['transaction']['accepted'],answer=v['output'],correct=v['correct'],finish=v['finish'],feature_sha=row['feature_sha'],input_sha=m['input_sha'],scores_sha=row['scores_sha'],target_margin=row.get('target_margin'),eventful=m['eventful'],trace_status=m['trace_status']))
            w=prior.get(s)
            sources[s]=dict(pre_feature_sha=w['feature_sha']if w else None,pre_margin=w['target_margin']if w else None,
                            changed_from_pre=[z['feature_sha']!=w['feature_sha']for z in observations]if w else None,
                            all_feature_identical=len({z['feature_sha']for z in observations})==1,
                            all_input_identical=len({z['input_sha']for z in observations})==1,
                            pairwise_feature_equal=[dict(doses=[u['dose'],v['dose']],equal=u['feature_sha']==v['feature_sha'])for u,v in combinations(observations,2)],
                            observations=observations)
        out.append(dict(slot=slot,source=first['sid'],same_exact_before=all(l['transaction']['before']==first['transaction']['before']for l in ls),retry_first_teacher_onset_exact=all(all(l['mesh'][0][k]==first['mesh'][0][k]for k in ('feature_sha','scores_sha','input_sha','frame_ticks','eventful','position'))for l in ls),sources=sources))
    return dict(status='receipt_hash_diagnostic_only',seed=x['seed'],slots=out,limitation='Hash equality certifies byte-identical archived feature receipts, not an independent reconstruction of full W or physiology; no numerical feature distance or zero-dose counterfactual inferred.')
if __name__=='__main__':print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_text())),indent=2))
