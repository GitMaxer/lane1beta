"""Independent diagnostic replay/MESH and CPU arithmetic benchmark summary."""
import argparse,json,lzma
from pathlib import Path

def load(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def aggregate(paths):
 r={k:[] for k in ('replay','mesh','bench')}
 for p in paths:r[p.name.split('_')[0]].append(load(p))
 out={};total=0
 for k in ('replay','mesh'):
    x=r[k];rows=[dict(seed=d['seed'],**z) for d in x for z in d['rows']];positive=[z for z in rows if (z.get('original_role_distance',z.get('actual_role',{}).get('spike_hamming',0)))>0];eq=[z for z in positive if z['counts'][0]==z['counts'][1]];full=[z for z in eq if z['full_equal_count_swap']];ticks=sum(d['actual_ticks'] for d in x);total+=ticks
    if any(d['actual_ticks']!=d['history_ticks']+(4 if k=='replay' else 8)*len(d['rows']) for d in x):raise ValueError('diagnostic ticks')
    z=dict(actual_ticks=ticks,pairs=len(rows),positive=len(positive),equal_count_positive=len(eq),full_direction_swap=sum(bool(v['full_direction_swap']) for v in rows),full_equal_count_swap=len(full),full_equal_count_seeds=len({v['seed'] for v in full}),matched_equal_count_max_errors=[max(v[s]['max_errors'][i] for v in full for s in ('same_source_A','same_source_B')) for i in range(3)] if full else [],max_errors=[max(v[s]['max_errors'][i] for v in rows for s in ('same_source_A','same_source_B')) for i in range(3)] if rows else [])
    if k=='mesh':
        z.update(mesh_changed=sum(not v['actual_role']['mesh_exact'] for v in full),mesh_both_exact_swap=sum(v['replay_A_to_B']['mesh_exact'] and v['replay_B_to_A']['mesh_exact'] for v in full),mesh_support_changed=sum(v['actual_role']['support_changed']>0 for v in full),mesh_final_source_changed=sum(v['actual_role']['final_source_changed']>0 for v in full),min_norm_distance=min((v['actual_role']['normalized_l2'] for v in full),default=None),max_norm_distance=max((v['actual_role']['normalized_l2'] for v in full),default=None),typed_mesh_changed_on_full_count_pairs=sum(not v['typed']['mesh_exact'] for v in full),sham_mesh_changed_on_full_count_pairs=sum(not v['sham']['mesh_exact'] for v in full))
    out[k]=z
 x=r['bench'];ticks=sum(d['actual_ticks'] for d in x);total+=ticks
 out['bench']=dict(actual_ticks=ticks,exact_proposals=sum(v['exact_proposals'] for d in x for v in d['results']),exact_cells=sum(v['exact_cells'] for d in x for v in d['results']),shapes=x)
 return dict(actual_ticks=total,**out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),indent=2,allow_nan=False))
