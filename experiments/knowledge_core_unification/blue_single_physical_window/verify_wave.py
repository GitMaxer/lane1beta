"""Recompute physical receipt integrity and all-assigned vs matched subpanel."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import argparse,base64,json,lzma,math
import numpy as np

def load(p):
    data=p.read_bytes()
    if p.suffix=='.xz':data=lzma.decompress(data)
    return json.loads(data)

def array(b):
    if b is None:return None
    data=base64.b64decode(b['b64'],validate=True)
    shape=tuple(b['shape']);dtype=b['dtype']
    if (len(data)!=b['bytes'] or sha256(repr((dtype,shape)).encode()+data).hexdigest()!=b['sha']):
        raise ValueError('raw bytes hash mismatch')
    mapping={'torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8','torch.int32':'<i4',
             'torch.int16':'<i2','torch.uint8':'u1','torch.int8':'i1','torch.bool':'?','torch.float16':'<f2'}
    a=np.frombuffer(data,dtype=np.dtype(mapping.get(dtype,dtype))).reshape(shape)
    if not np.isfinite(a).all():raise ValueError('nonfinite raw row')
    return a

def strip(x):
    if isinstance(x,dict):return {k:strip(v) for k,v in x.items() if k!='b64'}
    if isinstance(x,list):return [strip(v) for v in x]
    return x

def lane(d):return d['zone'],d['record'],d['kind'],d['tile'],d['geometry']['sha']
def positive(ds):return [d for d in ds if d['requested_dose']>0]

def check_prefix(first,final):
    if first['frames']!=final['frames'][:len(first['frames'])] or first['deliveries']!=final['deliveries'][:len(first['deliveries'])]:
        raise ValueError('prefix overwritten')
    if list(range(final['start']+1,final['boundary']+1))!=[f['tick'] for f in final['frames']]:
        raise ValueError('clock')
    for k in ('position','start','source','bank','revision','ca3','resonances'):
        if first[k]!=final[k]:raise ValueError('identity drift')
    slots=set();maxerr=maxdirection=0.;basal=absent=0
    by_tick={f['tick']:f for f in final['frames']}
    for f in final['frames']:
        for k in ('spikes','mesh','final_source','proposals','zone_weights','actual_afferents','chemistry'):
            array(f[k])
    for d in final['deliveries']:
        slot=(d['tick'],d['zone'])
        if slot in slots or d['source']!=final['source'] or d['zone'] not in by_tick[d['tick']]['active']:raise ValueError('physical provenance')
        slots.add(slot)
        x,y,v,delta=(array(d[k]).astype(np.float64) for k in ('base','afferent','geometry','actual_delta'))
        if not np.array_equal(y-x,delta):raise ValueError('physical delta differs')
        n=float(np.linalg.norm(v));dn=float(np.linalg.norm(delta));an=float(np.linalg.norm(x));dose=d['requested_dose']
        if not (abs(n-d['raw_norm'])<1e-10 and abs(dn-d['measured_delta_norm'])<1e-9 and abs(an-d['base_norm'])<1e-5):
            raise ValueError('norm mismatch')
        if not 0<=dose<=.101*d['base_norm']+1e-8:raise ValueError('dose cap')
        maxerr=max(maxerr,abs(dn-dose))
        if n>0:
            maxdirection=max(maxdirection,float(np.linalg.norm(delta.reshape(-1)-(dose/n)*v.reshape(-1))))
        a=by_tick[d['tick']]['actual_afferents']
        if a is None:absent+=1
        else:
            if array(a)[d['zone']].tobytes()!=array(d['afferent']).tobytes():raise ValueError('actual consumed basal afferent mismatch')
            basal+=1
    early=positive(first['deliveries']);late=positive(final['deliveries'][len(first['deliveries']):])
    reached={lane(d) for d in early};new={lane(d) for d in late}-reached
    return dict(deliveries=len(final['deliveries']),positive=len(positive(final['deliveries'])),matched_basal=basal,
        basal_unavailable=absent,missing_tags=sum(f['final_source'] is None for f in final['frames']),
        payload_delta_norm_max_abs_error=maxerr,direction_residual_max=maxdirection,
        second_new=len(new),first_unique=len(reached),second_unique=len({lane(d) for d in late}),
        second_dose=sum(d['requested_dose'] for d in final['deliveries'][len(first['deliveries']):]),
        second_slots=[(d['tick'],d['zone'],d['requested_dose']) for d in final['deliveries'][len(first['deliveries']):]],
        tick_count=len(final['frames']))

def matched(a,b,rtol=.05):
    if a['tick_count']!=b['tick_count'] or len(a['second_slots'])!=len(b['second_slots']):return False
    for (t,z,x),(u,w,y) in zip(a['second_slots'],b['second_slots'],strict=True):
        if (t,z)!=(u,w) or (x==0)!=(y==0) or abs(x-y)>rtol*max(x,y,1e-12):return False
    return True

def matched_total(a,b,rtol=.05):
    # Amplitude redistribution deliberately changes individual slots. This
    # separately tests total dose per physically observed zone, not identical
    # per-slot intervention. Do not equate aggregate-matched with slot-matched.
    if a['tick_count']!=b['tick_count'] or [(t,z) for t,z,_ in a['second_slots']]!=[(t,z) for t,z,_ in b['second_slots']]:return False
    x=defaultdict(float);y=defaultdict(float)
    for _,z,d in a['second_slots']:x[z]+=d
    for _,z,d in b['second_slots']:y[z]+=d
    return set(x)==set(y) and all(abs(x[z]-y[z])<=rtol*max(x[z],y[z],1e-12) for z in x)

def mesh_difference(x,y):
    # Physical arrays, not merely hash differences. Only compare actual
    # common clock; missing source tags remain explicit.
    fx=x['frames'][4:];fy=y['frames'][4:]
    if [f['tick'] for f in fx]!=[f['tick'] for f in fy]:return None
    d=0.;cells=0;tags=0
    for a,b in zip(fx,fy,strict=True):
        u,v=array(a['mesh']),array(b['mesh'])
        if u is not None and v is not None:
            e=u.astype(float)-v.astype(float);d+=float(np.linalg.norm(e));cells+=int(np.count_nonzero(e))
        u,v=array(a['final_source']),array(b['final_source'])
        if u is not None and v is not None:tags+=int(np.count_nonzero(u!=v))
    return dict(mesh_l2_sum=d,changed_mesh_cells=cells,changed_final_tags=tags)

def compare(r,raw):
    if len(r['cases'])!=len(raw):raise ValueError('case count')
    result=[];totals=defaultdict(lambda:dict(windows=0,frames=0,deliveries=0,positive=0,matched_basal=0,basal_unavailable=0,
        missing_tags=0,native_deliveries=0,native_positive=0,second_new=0,second_dose=0.,max_dose_error=0.,max_direction_residual=0.,ticks=0,score_changes_first=0))
    panels=defaultdict(lambda:dict(assigned=0,matched=0,total_dose_matched=0,score_different=0,score_different_matched=0,
                                  score_different_total_matched=0,mesh_different=0,mesh_different_matched=0,
                                  mesh_l2_sum=0.,changed_mesh_cells=0,changed_final_tags=0))
    physical=0
    for c,rc in zip(r['cases'],raw,strict=True):
        if c['key']!=rc['key'] or not c['exact_noop']:raise ValueError('case mismatch')
        a=c['arms'];p=a['stock'];q=a['observe']
        if p['predictions']!=q['predictions'] or p['windows']!=q['windows']:raise ValueError('no-op parity')
        case_metrics={}
        for arm,v in a.items():
            ticks=v.get('physical_ticks',v.get('ticks',0));physical+=ticks
            m=totals[arm];m['ticks']+=ticks;m['windows']+=len(v['windows'])
            m['frames']+=sum(len(p['frames']) for p in v['predictions'])
            m['native_deliveries']+=sum(len(w['deliveries']) for w in v['windows'])
            m['native_positive']+=sum(d['dose']>0 for w in v['windows'] for d in w['deliveries'])
            m['score_changes_first']+=v['predictions'][0]['score']!=q['predictions'][0]['score']
            if arm=='stock':continue
            captures=rc['arms'][arm]['captures']
            if len(captures)!=len(v['captures']) or len(captures)!=len(v['predictions']):raise ValueError('capture count')
            metrics=[]
            for i,(cap,meta,w,pred) in enumerate(zip(captures,v['captures'],v['windows'],v['predictions'],strict=True)):
                f,l=cap['first'],cap['final']
                if strip(f)!=meta['first'] or strip(l)!=meta['final'] or strip(l['frames'])!=pred['frames']:
                    raise ValueError('raw/summary/decoder mismatch')
                if meta['token_events']!=[True]+[False]*(len(l['frames'])-1) or meta['prior_windows']!=i or w['ticks']!=len(l['frames']):
                    raise ValueError('one onset or normal finish mismatch')
                o=check_prefix(f,l);metrics.append(o)
                for k in ('deliveries','positive','matched_basal','basal_unavailable','missing_tags','second_new','second_dose'):
                    m[k]+=o[k]
                m['max_dose_error']=max(m['max_dose_error'],o['payload_delta_norm_max_abs_error'])
                m['max_direction_residual']=max(m['max_direction_residual'],o['direction_residual_max'])
            case_metrics[arm]=metrics
        for x,y in [('relative','permuted_amplitude'),('balanced_relative','balanced_permuted'),('reverse_order','observe'),('unread_first','repeat_prefix'),('unread_first','observe')]:
            if x not in case_metrics or y not in case_metrics:continue
            # All prospectively assigned cases, first actual token only.
            # Later token costs still counted in total actual physical ticks.
            x0,y0=case_metrics[x][0],case_metrics[y][0]
            m=panels[x+' vs '+y];m['assigned']+=1
            same=matched(x0,y0);m['matched']+=same
            total_same=matched_total(x0,y0);m['total_dose_matched']+=total_same
            sp=a[x]['predictions'][0];sq=a[y]['predictions'][0]
            sd=sp['score']!=sq['score'];md=[f['mesh'] for f in sp['frames']]!=[f['mesh'] for f in sq['frames']]
            m['score_different']+=sd;m['mesh_different']+=md
            m['score_different_matched']+=bool(same and sd);m['mesh_different_matched']+=bool(same and md)
            m['score_different_total_matched']+=bool(total_same and sd)
            raw_x=rc['arms'][x]['captures'][0];raw_y=rc['arms'][y]['captures'][0]
            if raw_x['first']!=raw_y['first']:raise ValueError('first wave differs before action')
            df=mesh_difference(raw_x['final'],raw_y['final'])
            if df is not None:
                for key,value in df.items():m[key]+=value
        result.append(dict(key=c['key'],first_wave_metrics={k:v[0] for k,v in case_metrics.items()}))
    if physical+r['train_ticks']!=r['physical_ticks']:raise ValueError('physical tick reconciliation')
    return dict(seed=r['seed'],width=r['width'],registered_vocab=r['registered_vocab'],physical_ticks=r['physical_ticks'],
                train_ticks=r['train_ticks'],page_count=r['page_count'],parity_cases=len(result),arms=dict(totals),
                matched_panels=dict(panels),cases=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    reports=[]
    for raw in sorted(a.folder.glob('*_raw.json.xz')):
        stem=raw.name.split('_')[0];summary=a.folder/(stem+'.json')
        if not summary.exists():summary=a.folder/(stem+'.json.xz')
        reports.append(compare(load(summary),load(raw)))
    a.output.write_text(json.dumps(reports,indent=2,allow_nan=False))
