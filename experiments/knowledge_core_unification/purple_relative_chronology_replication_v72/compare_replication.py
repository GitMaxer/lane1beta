"""Cross-owner reproducibility of paired *within-owner* P61/P72 contrasts.

No comparison of absolute arbitrary vocabulary winners across fresh owners.
Same source groups and arm syntax; counts are not independent replications of content.
"""
import argparse,collections,gzip,json
from pathlib import Path
import numpy as np
EXPECTED=('repeat_same_multiset','order_swap_fixed_zero_slot','zero_slot_same_event_order','same_gap_shift_relative_to_motor','changed_intersource_gap','genuine_repetition_vs_zero_same_slot','baseline_repeat')
def require(x,m):
    if not x:raise RuntimeError(m)
def load(p):
    b=p.read_bytes()
    if p.suffix=='.gz':b=gzip.decompress(b)
    return json.loads(b)['native']
def key(r):return r['group'],r['left'],r['right'],r['split']
def event_map(rows):return {key(r):r for r in rows}
def compare(a,b):
    require(a['seed']==3669 and b['seed']==6101 and all(x['actual_panels']==84 and x['baseline_exact']==6 and x['language_training_ticks']==0 and x['release']is False for x in (a,b)),'complete independent qualified physical diagnostic, no language training')
    require(a['observed_owner']!=b['observed_owner'],'new independent initialized observed owner')
    require({(p['key'],p['group'],p['arm'],p['split'])for p in a['native_panels']}=={(p['key'],p['group'],p['arm'],p['split'])for p in b['native_panels']},'exact same source groups and frozen arms')
    aa={(p['key'],p['arm']):p for p in a['native_panels']};bb={(p['key'],p['arm']):p for p in b['native_panels']}
    conditioning=dict(actual_matched_source_arm_pairs=len(aa),same_raw_source=sum(aa[k]['path']['source_sha']==bb[k]['path']['source_sha']for k in aa),same_actual_source_rows=sum(aa[k]['proof']['source_rows']==bb[k]['proof']['source_rows']for k in aa),same_decoder_q_bytes=sum(aa[k]['proof']['decoder']==bb[k]['proof']['decoder']for k in aa),same_motor_bytes=sum(aa[k]['proof']['motor']==bb[k]['proof']['motor']for k in aa),same_exact_relative_path=sum(aa[k]['path']['relative_clock_sha']==bb[k]['path']['relative_clock_sha']for k in aa))
    out={}
    for name in EXPECTED:
        x=event_map(a['pairs'][name]);y=event_map(b['pairs'][name]);require(len(x)==len(a['pairs'][name])and x.keys()==y.keys(),'same structural comparison keys')
        sameevent=[k for k in x if x[k]['both_first_eventful']and y[k]['both_first_eventful']]
        xa={k for k in sameevent if x[k]['first_winner_equal']is False};yb={k for k in sameevent if y[k]['first_winner_equal']is False}
        def groups(s):return sorted({k[0]for k in s})
        xa_groups=set(groups(xa));yb_groups=set(groups(yb))
        out[name]=dict(n=len(x),groups=len({k[0]for k in x}),both_eventful_both_owners=len(sameevent),read_distinct_both_owners=sum(x[k]['first_read_equal']is False and y[k]['first_read_equal']is False for k in sameevent),score_distinct_both_owners=sum(x[k]['full_score_equal']is False and y[k]['full_score_equal']is False for k in sameevent),winner_distinct_seed3669=len(xa),winner_distinct_seed6101=len(yb),winner_distinct_same_pair_both=len(xa&yb),winner_group_seed3669=groups(xa),winner_group_seed6101=groups(yb),winner_group_intersection=sorted(xa_groups&yb_groups),free_sequence_distinct_both_owners=sum(not x[k]['free_decisions_equal']and not y[k]['free_decisions_equal']for k in sameevent),median_read_L2_seed3669=float(np.median([x[k]['read_distance']for k in sameevent]))if sameevent else None,median_read_L2_seed6101=float(np.median([y[k]['read_distance']for k in sameevent]))if sameevent else None,availability_diff_seed3669=sum(x[k]['eventful'][0]!=x[k]['eventful'][1]for k in x),availability_diff_seed6101=sum(y[k]['eventful'][0]!=y[k]['eventful'][1]for k in y))
    return dict(raw_sha_seed3669=a['raw_sha'],raw_sha_seed6101=b['raw_sha'],owners=[a['observed_owner'],b['observed_owner']],same_content_groups=6,independent_initializations=2,conditioning=conditioning,comparisons=out,release=False,scope='same source families, independent initialization; paired physical effects only; arbitrary vocabulary winners are not correctness or semantic knowledge')
def main():
 p=argparse.ArgumentParser();p.add_argument('p61',type=Path);p.add_argument('p72',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(compare(load(a.p61),load(a.p72)),sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
