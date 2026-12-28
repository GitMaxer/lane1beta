"""Recompute the address, cue, and returned-frame effects from actual raw receipts."""
import gzip,json
from pathlib import Path
import math
directory=Path(__file__).parent
rows={}
for p in sorted(directory.glob('seed*.jsonl.gz')):
    data=[json.loads(line) for line in gzip.open(p,'rt')]
    assert data[-1]['stage']=='summary' and data[-1]['status']=='completed'
    result={'config':data[0],'address':{},'native_preparation':{}}
    for r in data[1:-1]:
        if r['stage']=='bipolar_address':
            d=r['distance']
            assert len(r['ids_a'])==len(r['ids_b'])==d+1
            assert sorted(r['ids_a'])==sorted(r['ids_b'])
            assert r['ids_a'][0]!=r['ids_a'][-1]
            assert r['ids_b']==[r['ids_a'][-1],*r['ids_a'][1:-1],r['ids_a'][0]]
            assert r['code_equal']==(r['code_sha_a']==r['code_sha_b'])
            result['address'][str(d)]={k:r[k] for k in ('code_equal','cosine','shape')}
        elif r['stage']=='native_prep':
            a,b=r['rows']
            va,vb=a['selected'],b['selected']
            cos=sum(x*y for x,y in zip(va,vb))/math.sqrt(sum(x*x for x in va)*sum(y*y for y in vb))
            assert abs(cos-r['selected_cosine'])<1e-6
            assert (va==vb)==r['selected_equal']==(a['selected_sha']==b['selected_sha'])
            assert (a['first_out_frames']==b['first_out_frames'])==r['first_frames_equal']
            assert r['exact_full_rollback']
            result['native_preparation'].setdefault(str(r['distance']),{})[r['mode']]={
                'selected_equal':va==vb,'selected_cosine':cos,
                'returned_frames_equal':a['first_out_frames']==b['first_out_frames'],
                'same_raster_frames':sum(x['raster_sha']==y['raster_sha'] for x,y in zip(a['first_out_frames'],b['first_out_frames'])),
                'same_mesh_frames':sum(x['mesh_sha']==y['mesh_sha'] for x,y in zip(a['first_out_frames'],b['first_out_frames'])),
                'returned_frames':[len(x['first_out_frames']) for x in (a,b)],
                'concepts_equal':a['concepts']==b['concepts'],
                'physical_ticks':[x['physical_ticks'] for x in (a,b)],
                'exact_restore':r['exact_full_rollback']}
    rows[p.name.removesuffix('.jsonl.gz')]=result
print(json.dumps(rows,indent=2))
