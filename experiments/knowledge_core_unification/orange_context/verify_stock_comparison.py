#!/usr/bin/env python3
"""Matched root comparison: unmodified stock seam vs opt-in cue retention."""
import json,sys
from pathlib import Path
from verify_stock_clause import check,need,same

def compare(a,b):
    s=check(a);c=check(b)
    need(a['seed']==b['seed'] and a['root_sha']==b['root_sha']and a['source_pins']==b['source_pins'],'not exact matched owner root')
    need(a['train']==b['train']and a['held']==b['held']and a['negative']==b['negative']and s['route']=='stock_clause'and c['route']=='source_fallback','unmatched fixed inventory')
    need(all(same(x,y)for x,y in zip(a['cold_stock_repeats'],b['cold_stock_repeats'])),'pristine stock repeat across runs changed')
    cold={}
    for sid in a['train']:
        x,y=a['cold'][sid],b['cold'][sid];need(x['owner_sha']==y['owner_sha'],'not exact cold read-only owner')
        px,py=x['preparation'][0],y['preparation'][0];need(px['actual_source_ids']==py['actual_source_ids'],'input changed at source')
        need(len(px['cleanup'])==len(py['cleanup'])and px['selected_objects']==py['selected_objects'],'stock fallback chronology changed')
        r=py['retention'];need(len(r)==1 and r[0]['native_filtered']==px['cleanup'][-1]['ids']and r[0]['effective']==py['cleanup'][-1]['ids'],'actual fallback retention not matched to stock filter')
        cold[sid]=dict(stock_bound=px['bound'],candidate_bound=py['bound'],retained_positions=r[0]['added_positions'],cold_stock_cue=x['mesh'][0]['cue_available'],cold_candidate_cue=y['mesh'][0]['cue_available'],actual_input_distinct=x['mesh'][0]['input_sha']!=y['mesh'][0]['input_sha'],winner_distinct=x['token']!=y['token'])
    return dict(seed=a['seed'],exact_initial_owner=a['root_sha'],same_pristine_stock=True,same_cold_read_owner=True,cold=cold,stock_cold_bound=sum(z['stock_bound']for z in cold.values()),candidate_cold_bound=sum(z['candidate_bound']for z in cold.values()),stock_acquisition=s['acquisition_route'],candidate_acquisition=c['acquisition_route'],stock_known_unique=s['known_unique'],candidate_known_unique=c['known_unique'],stock_false_negative_cues=s['negative_cues'],candidate_false_negative_cues=c['negative_cues'],candidate_independent_revocations=c['revocations'],candidate_revision=c['revision'],candidate_post_register_fault=c['fault'],actual_train_ticks=[s['actual_fixture_train_ticks'],c['actual_fixture_train_ticks']],actual_read_ticks=[s['read_ticks'],c['read_ticks']])
if __name__=='__main__':print(json.dumps(compare(*(json.loads(Path(p).read_text())for p in sys.argv[1:])),indent=2))
