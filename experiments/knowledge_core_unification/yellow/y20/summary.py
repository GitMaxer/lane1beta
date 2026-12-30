"""Cross-arm aggregation only after all eight independent native audits pass."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
MODES=('stock_direction','contrast','sham','same_context')
SEEDS=(3163,3167)
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(paths):
    rows=[json.loads(p.read_text())for p in paths]
    req(len(rows)==8 and all(r['status']=='INDEPENDENT_Y20_HISTORY_AUDIT_PASS'for r in rows),'eight qualified owners required')
    idx={(r['seed'],r['regime']):r for r in rows}
    req(set(idx)=={(s,m)for s in SEEDS for m in MODES},'exact paired experiment inventory')
    panels={}
    for s in SEEDS:
        req(len({idx[s,m]['initial_anchor']for m in MODES})==1,'pristine matched owner anchors')
    for m in MODES:
        rr=[idx[s,m]for s in SEEDS];st=[r['stats']for r in rr]
        common=sum(v.get('history_common',0)for v in st);req(common>0,'actual common support')
        panels[m]=dict(held={k:{f:sum(r['panels'][k][f]for r in rr)for f in rr[0]['panels'][k]} for k in ('context','fact')},per_seed={str(r['seed']):r['panels']for r in rr},scored=sum(v['ONSET']+v['STOP']for v in st),common=common,changed=sum(v.get('history_changed',0)for v in st),opposite_before=sum(v['common_opposite_cos_sum']for v in st)/common,opposite_after=sum(v['common_opposite_coupling_sum']for v in st)/common,same_before=sum(v['common_same_context_cos_sum']for v in st)/common,same_after=sum(v['common_same_context_coupling_sum']for v in st)/common,current_after=sum(v['common_current_coupling_sum']for v in st)/common,opposite_reduced=sum(v.get('common_opposite_coupling_reduced',0)for v in st),max_rounded_norm_relative_error=max(v['max_same_state_rounded_relative_error']for v in st),stop_positive=sum(v.get('positive',0)for v in st),stop_actual_floor_loss=sum(v.get('actual_floor_loss',0)for v in st))
    req(panels['stock_direction']['changed']==0,'stock unchanged')
    return dict(seed_count=2,matched_owner_count=8,train_ticks=sum(r['train_ticks']for r in rows),eval_ticks=sum(r['eval_ticks']for r in rows),captured_events=sum(r['captured_events']for r in rows),score_vectors=sum(r['score_vectors']for r in rows),typed_arrays=sum(r['typed_arrays']for r in rows),raw_bytes=sum(r['raw_bytes']for r in rows),arms=panels,raw_inventory=[dict(seed=r['seed'],regime=r['regime'],raw_sha256=r['raw_sha256'])for r in rows],release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('audit_dir',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    o=summarize(sorted(a.audit_dir.glob('*.audit.json')))
    with a.out.open('x')as f:json.dump(o,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in o.items()if k!='raw_inventory'},indent=2))
if __name__=='__main__':main()
