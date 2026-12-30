"""Cross-arm aggregation only once eight independently audited owners complete."""
import argparse,json
from pathlib import Path
MODES=('stable','leaf_only','leaf_geometry','leaf_swap');SEEDS=(3203,3217)
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(paths):
    rows=[json.loads(p.read_text())for p in paths]
    req(len(rows)==8 and all(r['status']=='INDEPENDENT_Y21_EVENT_AUDIT_PASS'for r in rows),'eight qualified owners required')
    idx={(r['seed'],r['regime']):r for r in rows};req(set(idx)=={(s,m)for s in SEEDS for m in MODES},'exact paired experiment inventory')
    for s in SEEDS:req(len({idx[s,m]['initial_anchor']for m in MODES})==1,'pristine matched owner anchors')
    arms={}
    for m in MODES:
        rr=[idx[s,m]for s in SEEDS];st=[r['stats']for r in rr];sr=[r['event_geometry']['stats']for r in rr]
        arms[m]=dict(held={k:{f:sum(r['panels'][k][f]for r in rr)for f in rr[0]['panels'][k]} for k in ('context','fact')},per_seed={str(r['seed']):r['panels']for r in rr},scored=sum(v['ONSET']+v['STOP']for v in st),fact_onset=sum(v.get('fact_authorized_onset',0)for v in st),fact_continuation=sum(v.get('fact_authorized_continuation',0)for v in st),stop_positive=sum(v.get('positive',0)for v in st),stop_actual_floor_loss=sum(v.get('actual_floor_loss',0)for v in st),stable_identity_anchors=[r['event_geometry']['stable_identity_anchors']for r in rr],physical_rows=[r['event_geometry']['physical_row_count']for r in rr],train_rotated=sum(v.get('train_rotated',0)for v in sr),eval_rotated=sum(v.get('eval_rotated',0)for v in sr),global_final_unique=sum(v['global_final_unique']for v in sr),global_final_ambiguous=sum(v['global_final_ambiguous']for v in sr),actual_global_trace_ambiguous=sum(v.get('actual_global_trace_ambiguous',0)for v in sr),normal_fact_onset=sum(v.get('normal_fact_onset',0)for v in sr),normal_fact_continuation=sum(v.get('normal_fact_continuation',0)for v in sr),normal_fact_selected=sum(v.get('normal_fact_selected',0)for v in sr),geometry_write_joins=sum(v['writer_geometry_join']for v in sr),revoked_denials=sum(v['revoked_denials']for v in sr),sibling_exact_parity=sum(v['sibling_exact_parity']for v in sr),shared_row_collateral_denial=sum(v.get('shared_row_collateral_denial',0)for v in sr))
    return dict(seed_count=2,matched_owner_count=8,train_ticks=sum(r['train_ticks']for r in rows),eval_ticks=sum(r['eval_ticks']for r in rows),captured_events=sum(r['captured_events']for r in rows),score_vectors=sum(r['score_vectors']for r in rows),typed_arrays=sum(r['typed_arrays']for r in rows),raw_bytes=sum(r['raw_bytes']for r in rows),arms=arms,raw_inventory=[dict(seed=r['seed'],regime=r['regime'],raw_sha256=r['raw_sha256'])for r in rows],release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('audit_dir',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    o=summarize(sorted(a.audit_dir.glob('*.audit.json')))
    with a.out.open('x')as f:json.dump(o,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in o.items()if k!='raw_inventory'},indent=2))
if __name__=='__main__':main()
