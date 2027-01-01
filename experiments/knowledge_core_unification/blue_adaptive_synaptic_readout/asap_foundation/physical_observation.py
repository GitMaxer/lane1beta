"""Read-only predecode diagnostic envelope from actual Blue PrefixReceipt.

No decoder projection, token rank, target, inferred semantic authority,
or action is produced. These fields are NOT interchangeable with the
synthetic model's margins. Native utility fitting requires real paired
owner-qualified content outcomes with one eventual decode.
"""
from pathlib import Path
from hashlib import sha256
import argparse,base64,json,lzma,math
import numpy as np

def array(b):
    if b is None:return None
    d=base64.b64decode(b['b64'],validate=True);s=tuple(b['shape']);t=b['dtype']
    if len(d)!=b['bytes'] or sha256(repr((t,s)).encode()+d).hexdigest()!=b['sha']:
        raise ValueError('raw tensor identity mismatch')
    m={'torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8','torch.int32':'<i4','torch.bool':'?','torch.uint8':'u1'}
    a=np.frombuffer(d,dtype=np.dtype(m.get(t,t))).reshape(s)
    if not np.isfinite(a).all():raise ValueError('nonfinite actual tensor')
    return a

def diagnostics(p):
    fs=p['frames'];ids=[f['tick'] for f in fs]
    if ids!=list(range(p['start']+1,p['boundary']+1)) or not fs:raise ValueError('noncontinuous prefix')
    slots=set();direct=fallback=zero=0
    page_labels={(r['record'],r['zone']) for r in p['resonances']}
    actual_energy=[];measured_norms=[]
    by={f['tick']:f for f in fs}
    for d in p['deliveries']:
        key=(d['tick'],d['zone'])
        if (key in slots or d['tick'] not in by or d['zone'] not in by[d['tick']]['active']
                or d['source']!=p['source']):raise ValueError('mixed delivery authority')
        slots.add(key)
        g=array(d['geometry']);x=array(d['base']).astype(float);y=array(d['afferent']).astype(float)
        delta=array(d['actual_delta']).astype(float)
        if not np.array_equal(y-x,delta):raise ValueError('delta mismatch')
        if not math.isclose(np.linalg.norm(delta),d['measured_delta_norm'],abs_tol=1e-8):raise ValueError('norm mismatch')
        if not math.isfinite(d['requested_dose']) or d['requested_dose']<0 or not math.isfinite(d['current_energy']) or not 0<=d['current_energy']<=1:
            raise ValueError('invalid physical resource measurement')
        if d['requested_dose']>0:
            if d['record']=='source':fallback+=1
            else:
                if (d['record'],d['zone']) not in page_labels:raise ValueError('unregistered page label')
                direct+=1
        else:zero+=1
        actual_energy.append(float(d['current_energy']));measured_norms.append(float(d['measured_delta_norm']))
    supports=sorted((float(x['score'])*float(x['weight']) for x in p['resonances']),reverse=True)
    ambiguity=[max(r['fields'])-min(r['fields']) for r in p['resonances']]
    if any(not math.isfinite(x) for x in supports+ambiguity):raise ValueError('invalid resonance')
    zonal=missing=recurrence=0;mesh=[];traces=[]
    for f in fs:
        a=array(f['mesh']);tag=array(f['final_source'])
        ff=array(f['actual_afferents'])
        array(f['spikes']);array(f['zone_weights'])
        if tag is None:missing+=1
        elif np.any(tag>=0):zonal+=1
        elif np.any(tag==-2):recurrence+=1
        if a is not None:mesh.append(a.astype(float))
        if a is not None and tag is not None and ff is not None:
            # Native grounded trace uses true final source mass x corresponding
            # local afferent, preserving separate ticks and zones.
            mass=np.array([float(a[tag==z].sum()) for z in range(ff.shape[0])])
            traces.append(mass[:,None]*ff[:,0,:])
    # Never substitute zero for absent evidence; temporal metrics are only
    # computed when every physically completed frame provides the channel.
    mesh_change=float(np.mean([np.linalg.norm(b-a) for a,b in zip(mesh,mesh[1:])])) if len(mesh)==len(fs) and len(mesh)>1 else None
    trace_change=float(np.mean([np.linalg.norm(b-a) for a,b in zip(traces,traces[1:])])) if len(traces)==len(fs) and len(traces)>1 else None
    return dict(schema='blue.predecode.physical.v1',source=p['source'],bank=p['bank'],revision=p['revision'],
      ca3=p['ca3'],position=p['position'],start=p['start'],boundary=p['boundary'],
      quality_observations=dict(resonance_count=len(supports),
        best_pair_gap=supports[0]-supports[1] if len(supports)>1 else None,
        max_role_spread=max(ambiguity) if ambiguity else None,zonal_frames=zonal,recurrence_only_frames=recurrence,
        missing_final_tag_frames=missing,mesh_temporal_l2=mesh_change,grounded_temporal_l2=trace_change),
      physical_provenance=dict(positive_direct_page_deliveries=direct,positive_source_fallback_deliveries=fallback,
         zero_dose_deliveries=zero,actual_delta_l2_sum=sum(measured_norms)),
      resource_observation=dict(min_observed_local_energy=min(actual_energy) if actual_energy else None),
      inference_admitted=False,reason='physical schema has no qualified native utility-model fit')

def audit(folder):
    result=[]
    for path in sorted(folder.glob('*_raw.json.xz')):
        raw=json.loads(lzma.decompress(path.read_bytes()))
        rows=[diagnostics(c['arms']['observe']['captures'][0]['first']) for c in raw]
        q=[r['quality_observations'] for r in rows]
        result.append(dict(receipt=path.name,zip_sha256=sha256(path.read_bytes()).hexdigest(),prefixes=len(rows),
            direct=sum(x['physical_provenance']['positive_direct_page_deliveries'] for x in rows),
            fallback=sum(x['physical_provenance']['positive_source_fallback_deliveries'] for x in rows),
            physical_utility_model_qualified=0,
            diagnostic_distinct=len({json.dumps(x,sort_keys=True) for x in q}),
            grounded_trace_available=sum(x['grounded_temporal_l2'] is not None for x in q),
            missing_final_tag_frames=sum(x['missing_final_tag_frames'] for x in q),
            observed_ranges={k:[min(v),max(v)] if (v:=[x[k] for x in q if x[k] is not None]) else None for k in q[0]}))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.folder),indent=2,allow_nan=False))
