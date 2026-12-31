"""Pure receipt recount; no physical simulation or logits reconstruction."""
import json
from pathlib import Path

def summarize(rows,mode):
    pairs=[(a,b) for r in rows if r['group']=='affected' for a,b in zip(r['rows']['before'][mode],r['rows']['revision'][mode])]
    strict=0
    for a,b in pairs:
        m=sum(x['tick']==y['tick'] and x['active_route']==y['active_route'] and x['zones']==y['zones'] and bool(x['zones']) for x,y in zip(a['frames'],b['frames']));union=sum(bool(x['zones'] or y['zones']) for x,y in zip(a['frames'],b['frames']));strict+=bool(m>=2 and union>0 and m/union>=.5)
    onset=[(x,y) for x,y in pairs if x['onset']]
    return dict(pairs=len(pairs),strict=strict,onset=len(onset),onset_both_eos=sum(x['top']==y['top']==50256 for x,y in onset),teacher_rank_improved=sum(y['target_rank']<x['target_rank'] for x,y in onset),continuation_top_changed=sum(x['top']!=y['top'] for x,y in pairs if not x['onset']))
if __name__=='__main__':
    p=Path(__file__).parent
    for seed in (11789,11801):
        rows=[json.loads((p/f'p246-{seed}-row{i:02}.json').read_text()) for i in range(8)]
        for mode in ('bound','sham'):print(seed,mode,summarize(rows,mode))
