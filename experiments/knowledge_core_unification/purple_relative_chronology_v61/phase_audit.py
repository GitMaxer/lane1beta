"""Posthoc numeric relative-clock geometry on independently qualified actual panels."""
import argparse,dataclasses,itertools,json,collections
from pathlib import Path
import numpy as np,torch
from audit import read_rows,prep_frames,axis_frame,typed,don,require,ARCHIVE_SHA
from phase_code import bundle,distance,phase_key
from relative_path import FAMILIES,ARMS,arm_plan
KEYS=('bag','event_rank','source_relative_clock','prep_relative_clock')
def run(path,qualified_path):
    digest,rows=read_rows(path);z=json.loads(qualified_path.read_text())
    require(z.get('native',{}).get('raw_sha')==digest and z['native']['actual_panels']==84,'exact independent qualified P61 trace artifact')
    ct=next(x for x in rows if x['stage']=='common_observed_owner')
    seen={};gauge_errors=[];relative_gauge_errors=[]
    for p in rows:
        if p['stage']!='panel' or p['phase']!='extension':continue
        f,_=axis_frame(p,ct);x=[typed(q['input'])for q in prep_frames(p)]
        orig=bundle(f,x,ct['tick']);shift=257;sf=tuple(dataclasses.replace(a,tick=a.tick+shift)for a in f)
        shifted=bundle(sf,x,ct['tick']+shift)
        gauge_errors.append(float(np.max(np.abs(shifted['prep_absolute_clock']-orig['prep_absolute_clock']*np.exp(1j*shift*phase_key(64))))))
        relative_gauge_errors.append(max(float(np.max(np.abs(orig[k]-shifted[k])))for k in KEYS));require(relative_gauge_errors[-1]==0,'relative integer positions exact under detached translation')
        ft=don.feature_panel(p)
        seen[p['key'],p['arm']]=(p,orig,ft)
    require(len(seen)==72,'frozen actual extension inventory')
    pairs=collections.defaultdict(list)
    def contrast(name,x,y):
        a,b,ft=x;c,d,gt=y
        require(a['group']==c['group']and a['key']==c['key'],'matched same raw native source')
        both=ft['event']and gt['event']
        pairs[name].append(dict(group=a['group'],left=a['arm'],right=c['arm'],split=a['split'],code_distances={k:distance(b[k],d[k])for k in KEYS},motor_lag=[b['motor_lag_from_first_source'],d['motor_lag_from_first_source']],both_first_eventful=both,first_read_distinct=ft['read_sha']!=gt['read_sha']if both else None,full_score_distinct=ft['score_sha']!=gt['score_sha']if both else None,first_winner_distinct=a['receipts'][0]['argmax']!=c['receipts'][0]['argmax']if both else None))
    for k in sorted({k for k,a in seen}):
        for fam in FAMILIES:
            for a,b in itertools.combinations(fam,2):
                contrast('repeat_same_multiset'if '0'not in a else'zero_slot_same_event_order',seen[k,a],seen[k,b])
        for a,b in [('0AB','AB0'),('0BA','BA0')]:contrast('same_gap_shift_relative_to_motor',seen[k,a],seen[k,b])
        for a,b in [('0AB','A0B'),('A0B','AB0'),('0BA','B0A'),('B0A','BA0')]:contrast('changed_intersource_gap',seen[k,a],seen[k,b])
        for a,b in [('0AB','0BA'),('A0B','B0A'),('AB0','BA0')]:contrast('order_swap_fixed_zero_slot',seen[k,a],seen[k,b])
        for arm in ARMS:
            o,i,e=arm_plan(arm)
            if e!='0':contrast('genuine_repetition_vs_zero_same_slot',seen[k,arm],seen[k,o[:i]+'0'+o[i:]])
    summary={}
    for name,p in pairs.items():
        summary[name]=dict(n=len(p),median_code_relative_L2={k:float(np.median([r['code_distances'][k]for r in p if r['code_distances'][k]is not None]))for k in KEYS},code_alias={k:sum(r['code_distances'][k] is not None and r['code_distances'][k]<1e-12 for r in p)for k in KEYS},alias_but_actual_read_distinct={k:sum(r['code_distances'][k] is not None and r['code_distances'][k]<1e-12 and r['first_read_distinct']is True for r in p)for k in KEYS},motor_lag_different=sum(r['motor_lag'][0]!=r['motor_lag'][1]for r in p))
    return dict(raw_sha=digest,panels=72,complex_coordinates=64,real_cells=128,storage_bytes_per_complex128_code=1024,abs_equivariance_max_error=max(gauge_errors),relative_origin_max_error=max(relative_gauge_errors),summary=summary,pairs=pairs,scope='posthoc detached on actual input vectors; deterministic phase frequencies and explicit boundaries; no learned geometry, native write or readout')
def main():
 p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('--qualified',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.native,a.qualified),sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
