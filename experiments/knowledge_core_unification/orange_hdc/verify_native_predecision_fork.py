"""Detached audit of actual optional native predecision preparation experiment."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from verify_native_source_dht_fork import run as base
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);base_result=base(path,assets,'cue_token_position'in x['arms'],'cue_token_strict'in x['arms'],True);arm=x['arms']['cue_token_predecision'];old=x['arms']['cue_token_bound']
    require(x['negative_predecision']==x['negative']and all(z['dose']==0 and not z['qualified']for z in x['negative_predecision_preconditions']),'exact negative original prep')
    a={r['source']:r for r in arm['preconditions']};b={r['source']:r for r in old['preconditions']};require(set(a)==set(b)==set(x['panel']),'matched actual known prep panel')
    rows=[]
    def first_mesh(z,sid):
        ticks={v['physical_tick']for v in z['actual_vote_trace']if v['source']==sid and not v['prefix']}
        return any(v['source']==sid and v['physical_tick']in ticks and v['cue_norm']>0 for v in z['actual_mesh_recall_trace'])
    for sid in x['panel']:
        u=a[sid];v=b[sid];require(u['qualified']==v['qualified']and u['dose']<=v['dose'],'bounded no-increase source prep')
        f=u['predecision_forecast']
        if f is not None:require(f['warmup_events']==u['dose'] and f['first_prep_event'] in (0,1),'recorded existing prep schedule')
        elif u['qualified']:require(u['predecision_fallback']and u['dose']==v['dose'],'unqualified schedule preserves original budget')
        r=old['evaluations'][sid];s=arm['evaluations'][sid]
        rows.append(dict(source=sid,old_dose=v['dose'],new_dose=u['dose'],forecast=f,old_ticks=r['ticks'],new_ticks=s['ticks'],old_correct=r['correct'],new_correct=s['correct'],old_first_event=r['rows'][0]['eventful'],new_first_event=s['rows'][0]['eventful'],same_first_score=r['rows'][0]['scores_sha']==s['rows'][0]['scores_sha'],old_recall=len([z for z in old['actual_retrieval']if z['source']==sid]),new_recall=len([z for z in arm['actual_retrieval']if z['source']==sid]),old_first_mesh=first_mesh(old,sid),new_first_mesh=first_mesh(arm,sid)))
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),base=base_result,rows=rows,negative_exact=True,no_parity_assumption=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))
