"""Summarize measured HKB-to-native source-cue rows, not projected efficacy."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

def identity(r):return (r['phase'],r['group'],r['source'])
def trajectory(r):return (r['actual'],r['eos'],r['finish'],r['physical_ticks'],r['score_trace'],r['window_trace'])
def outcome(r):return r['actual'],r['eos'],r['finish']
def valid(r):return r['target'] is not None

def summarize(data):
    groups=defaultdict(list);by=defaultdict(dict)
    for r in data['results']:
        groups[(r['phase'],r['group'],r['arm'])].append(r); assert r['arm'] not in by[identity(r)];by[identity(r)][r['arm']]=r
    counts=[]
    for (phase,group,arm),rs in sorted(groups.items()):
        counts.append(dict(phase=phase,group=group,arm=arm,n=len(rs),valid_targets=sum(valid(r)for r in rs),authorized=sum(r['source_receipt'] is not None and r['source_receipt']['value'] is not None for r in rs),cue_applied=sum(r['cue_applied']for r in rs),content_exact=sum(r['content_exact']for r in rs),correct_natural_eos=sum(r['correct']for r in rs),eventful_rows=sum(any(x['event']for x in r['score_trace'])for r in rs),ticks=sum(r['physical_ticks']for r in rs)))
    paired=dict(hd256_hd512_flat=0,exact_hd_flat_trajectory=0,exact_hd_flat_outputs=0,stock_frozen_rows=0,stock_frozen_exact=0,sham_geometry_matches=0,sham_matched_base=0,sham_equal_response_ticks=0,sham_rows=0,hd_over_sham_equal_ticks=0,sham_over_hd_equal_ticks=0,no_authority_pairs=0,no_authority_exact_stock=0)
    for key,rs in by.items():
        if set(('hd256','hd512','flat'))<=rs.keys():
            paired['hd256_hd512_flat']+=1;x,y,z=(rs[k] for k in ('hd256','hd512','flat'))
            if trajectory(x)==trajectory(y)==trajectory(z):paired['exact_hd_flat_trajectory']+=1
            if outcome(x)==outcome(y)==outcome(z):paired['exact_hd_flat_outputs']+=1
        if set(('stock','frozen'))<=rs.keys():
            paired['stock_frozen_rows']+=1;paired['stock_frozen_exact']+=trajectory(rs['stock'])==trajectory(rs['frozen'])
        if set(('hd256','sham'))<=rs.keys():
            x,y=rs['hd256'],rs['sham'];ap=[a['native_input'] for a in x['applications'] if a['status']=='applied'];bp=[a['native_input'] for a in y['applications'] if a['status']=='applied']
            if ap or bp:
                paired['sham_rows']+=1
                if len(ap)==len(bp) and len(ap)>0:
                    paired['sham_matched_base']+=all(a['base_sha']==b['base_sha']for a,b in zip(ap,bp));paired['sham_geometry_matches']+=all(max(abs(a['input_norm']-b['input_norm']),abs(a['output_norm']-b['output_norm']),abs(a['angle_cos']-b['angle_cos']),abs(a['chord']-b['chord']))<=1e-5 for a,b in zip(ap,bp))
                if x['physical_ticks']==y['physical_ticks']:
                    paired['sham_equal_response_ticks']+=1;paired['hd_over_sham_equal_ticks']+=x['correct'] and not y['correct'];paired['sham_over_hd_equal_ticks']+=y['correct'] and not x['correct']
        if 'stock' in rs:
            for k in ('hd256','hd512','flat','sham'):
                if k in rs and rs[k]['source_receipt']['value'] is None:
                    paired['no_authority_pairs']+=1;paired['no_authority_exact_stock']+=trajectory(rs['stock'])==trajectory(rs[k]);assert not rs[k]['cue_applied']
    old={}
    for r in data['results']:
        if r['group'] in ('old','A','B') and r['arm']=='stock':old.setdefault(r['phase'],{})[(r['group'],r['source'])]=r
    retention={phase:dict(n=len(rows),correct=sum(r['correct']for r in rows.values()),original_correct=sum(r['correct']for r in old['initial'].values()),retained=sum(old['initial'][k]['correct'] and r['correct']for k,r in rows.items()),exact_stock_trace=sum(trajectory(old['initial'][k])==trajectory(r)for k,r in rows.items()))for phase,rows in old.items()}
    revision={}
    for arm in ('stock','hd256','hd512','flat','frozen','sham'):
        p={r['source']:r for r in groups[('acquire','new',arm)] if r['subject']=='amber' and r['context']=='visible'};q={r['source']:r for r in groups[('revise','new',arm)] if r['subject']=='amber' and r['context']=='visible'}
        revision[arm]=[dict(source=k,original_correct=p[k]['correct'],revised_correct=q[k]['correct'],output_changed=p[k]['actual']!=q[k]['actual'],native_score_changed=p[k]['score_trace']!=q[k]['score_trace'])for k in sorted(p)]
    states=defaultdict(list)
    for m in data['memory_states']:states[m['width']].append(m)
    memory=[]
    for width,ms in states.items():
        memory.append(dict(width=width,phase=[x['phase'] for x in ms],distinct_generations=len({x['generation']for x in ms}),distinct_signal_layouts=len({tuple(p['signal_sha']for p in x['pages'])for x in ms}),signal_bytes=[x['signal_bytes']for x in ms],page_counts=[len(x['pages'])for x in ms]))
    return dict(scope='exposed HKB-native actual frozen source-affordance evidence; no independent qualification claim',physical_ticks=data['physical_ticks'],global_matrix_exact=data['global_matrix_exact'],counts=counts,paired=paired,old_retention=retention,revision=revision,memory=memory)

def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(summarize(json.loads(a.input.read_text())),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
