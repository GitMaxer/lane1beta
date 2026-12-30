"""Detached actual source evidence states are not calibrated correctness."""
import json,sys,hashlib,collections
from pathlib import Path
import panel as rp
from native_flat_scope import require
def classify(qualified,joined,positive,slot,mesh):
    if not qualified:return 'NO_CURRENT_QUALIFIED_SOURCE'
    if not positive:return 'QUALIFIED_NO_POSITIVE_MEMORY'
    if not joined:return 'QUALIFIED_UNJOINED_NATIVE_EVIDENCE'
    if positive-slot:return 'QUALIFIED_MIXED_OR_OUTSIDE_MEMORY'
    if not mesh:return 'QUALIFIED_POSITIVE_NO_MESH'
    return 'QUALIFIED_PURE_POSITIVE_MESH'
def run(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal original actual source-rank owner')
    p={q.source_id:q for q in rp.source_panel()};ids={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];q=p[l['sid']];ids[w['episode_id']]=q.key+(q.context.literal,q.operation)
    rows=[]
    for arm,a in x['arms'].items():
        prep={r['source']:r['qualified']for r in a['preconditions']}
        for sid in x['panel']:
            q=p[sid];slot={i for i,k in ids.items()if k==q.key+(q.context.literal,q.operation)}
            v=[z for z in a['actual_vote_trace']if z['source']==sid and not z['prefix']]
            require(len(v)==1,'unique observed native first position')
            v=v[0];positive={r['dht_episode_id']for r in v['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])if r['status']=='positive'and r['strength']>0}
            ret=v['retained_observed'];joined=ret is not None and ret['source']==sid and any(r['source']==sid and r['hippo_tick']==v['retained_tick']and r['returned']==ret['returned']for r in a['actual_retrieval'])
            mesh=any(r['source']==sid and r['physical_tick']==v['physical_tick']and r['cue_norm']>0 and bool(set(r['provenance'].get('mesh_source_episode_ids',()))&positive)for r in a['actual_mesh_recall_trace'])
            val=a['evaluations'][sid];first=val['rows'][0]
            rows.append(dict(arm=arm,source=sid,cohort='train'if sid in x['train']else 'held',evidence_state=classify(prep[sid],joined,positive,slot,mesh),positive_inside=len(positive&slot),positive_outside=len(positive-slot),first_target_margin=first.get('target_margin'),first_target_won=first.get('target')==first['winner'],full_correct=val['correct']))
    neg=x['negative']
    for z in x['negative_preconditions']:
        sid=z['source'];require(not z['qualified'],'actual unqualified negative source')
        rows.append(dict(arm='negative_bound',source=sid,cohort='negative',evidence_state='NO_CURRENT_QUALIFIED_SOURCE',full_correct=neg[sid]['correct']))
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),rows=rows,no_probability_or_native_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
