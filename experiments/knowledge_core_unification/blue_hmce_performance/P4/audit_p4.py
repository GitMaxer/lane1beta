#!/usr/bin/env python3
"""P4 read-only physical routing/dispersion metrics from completed receipts."""
import argparse,base64,collections,gzip,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
import source_panel as s

Z=4
def req(c,m):
    if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt')as f:
        for l in f:yield json.loads(l)
def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def arr(t):
    req(type(t)is dict,'raw tensor receipt required');b=base64.b64decode(t['b64'],validate=True)
    req(sha(b)==t['sha256'],'raw tensor SHA mismatch')
    x=np.frombuffer(b,dtype=np.dtype(t['dtype']));req(x.size==math.prod(t['shape'])and np.isfinite(x).all(),'raw tensor shape or finite')
    return x.reshape(t['shape']).astype(np.float64)
def vec(x):return [float(v)for v in x]
def cos(x,y):
    n=float(np.linalg.norm(x)*np.linalg.norm(y));return float(x@y/n)if n>1e-14 else None
def dispersion(x):
    x=x.reshape(-1);e=np.square(x);power=float(e.sum());p=e/power if power else e;hhi=float(p@p)
    return dict(norm2=power,l2=float(np.sqrt(power)),peak_share=float(p.max()),effective_coordinates=1/hhi if hhi else 0.,
                coordinate_entropy=float(-sum(float(y)*math.log(float(y))for y in p if y>0)),nonzero=int(np.count_nonzero(x)))
def tc(x):return [int(np.count_nonzero(x==z))for z in (-2,-1,0,1,2,3)]
def frame(f):
    keys=('input','router','weights','spikes','mesh','winner','final');a={k:arr(f[k])for k in keys}
    q,r,w,z,m,wi,fi=[a[k]for k in keys];req(q.shape==(64,)and r.shape==(1,64)and w.shape==(4,)and z.shape==(4,1,256),'actual topology')
    req(wi.shape==fi.shape==m.shape==(1,256),'mesh frame shape')
    active=np.array([i in f['active']for i in range(Z)],dtype=float)
    req(set(np.flatnonzero(w))==set(f['active'])and np.all(w>=0)and abs(w.sum()-1)<2e-6,'physical gate partition')
    req(np.all(z>=0)and np.all(z[active==0]==0),'inactive zone physical spikes')
    req(np.all(np.isin(wi,[-1,0,1,2,3]))and np.all(np.isin(fi,[-2,-1,0,1,2,3])),'Mesh categorical provenance')
    req(f['tick']==f['before']+1,'physical clock step')
    d=dispersion(q);dp=dispersion(r);norm2=d['norm2'];zn=z.sum(axis=(1,2))
    return dict(tick=int(f['tick']),before=int(f['before']),prep=bool(f['prep']),position=f['position'],active=f['active'],sha={k:f[k]['sha256']for k in keys},
                input=d,router=dp,input_router_cos=cos(q,r.reshape(-1)),gate=vec(w),gate_max=float(w.max()),gate_hhi=float(w@w),
                active_common_input_norm2=vec(active*norm2),participation_norm2_proxy=vec(w*norm2),spikes=vec(zn),
                winner_counts=tc(wi),final_counts=tc(fi),mesh_l1=float(abs(m).sum()),mesh_l2=float(np.linalg.norm(m)))
def average(x):return float(statistics.mean(x))if x else None
def agg(fs):
    req(bool(fs),'empty phase')
    n=len(fs);sumv=lambda k:vec(np.sum([x[k]for x in fs],axis=0));sp=sumv('spikes');gate=sumv('gate')
    return dict(ticks=n,start_tick=fs[0]['tick'],end_tick=fs[-1]['tick'],input_norm2_total=sum(x['input']['norm2']for x in fs),
                input_l2_mean=average([x['input']['l2']for x in fs]),input_peak_share_mean=average([x['input']['peak_share']for x in fs]),
                input_eff_coordinates_mean=average([x['input']['effective_coordinates']for x in fs]),input_entropy_mean=average([x['input']['coordinate_entropy']for x in fs]),
                router_eff_coordinates_mean=average([x['router']['effective_coordinates']for x in fs]),router_input_cos_mean=average([x['input_router_cos']for x in fs if x['input_router_cos']is not None]),
                gate_max_mean=average([x['gate_max']for x in fs]),gate_hhi_mean=average([x['gate_hhi']for x in fs]),
                gate_by_zone=gate,active_ticks_by_zone=vec(np.sum([[z in x['active']for z in range(Z)]for x in fs],axis=0)),
                common_input_exposure_by_zone=sumv('active_common_input_norm2'),participation_norm2_proxy_by_zone=sumv('participation_norm2_proxy'),
                spikes_by_zone=sp,total_spikes=sum(sp),firing_zone_count=sum(x>0 for x in sp),mesh_l1_mean=average([x['mesh_l1']for x in fs]),
                mesh_l2_mean=average([x['mesh_l2']for x in fs]),winner_counts=sumv('winner_counts'),final_counts=sumv('final_counts'))
def overlap(pre,dec):
    p=np.asarray(pre['spikes_by_zone']);g=np.asarray(dec['gate_by_zone']);active=np.asarray(dec['active_ticks_by_zone']);n=dec['ticks'];tot=float(p.sum())
    return dict(prep_spike_mass_routed_fraction=float(p@(active/n)/tot)if tot else None,
                prep_spiking_zones_routed_count=int(np.sum((p>0)&(active>0))),prep_spiking_zone_count=int(np.sum(p>0)),
                prep_spike_mass_gate_fraction=float(p@g/n/tot)if tot else None,gate_cosine=cos(np.asarray(pre['gate_by_zone']),g))
def first_panel(x):
    first=[r for r in x['receipts']if r['position']==0];req(len(first)==1,'first native receipt');first=first[0]
    fs=[frame(f)for f in x['events']if f['stage']=='physical'and (f['prep'] or f['position']==0)]
    pre=[f for f in fs if f['prep']];dec=[f for f in fs if not f['prep']]
    req([f['tick']for f in dec]==first['physical_frame_ticks'],'actual first decoder tick join')
    first_window=[f for f in dec if f['tick']in first['windows'][0]['frame_ticks']]
    req([f['tick']for f in first_window]==first['windows'][0]['frame_ticks'],'initial decoder window join')
    req(all(a['tick']<b['tick']for a,b in zip(fs,fs[1:])),'physical order')
    preagg=agg(pre);decagg=agg(dec);winagg=agg(first_window)
    raw=[f['vector']for f in x['events']if f['stage']=='raw_query'];sel=[f['q']for f in x['events']if f['stage']=='selected_query'];req(len(raw)==len(sel)==1,'raw/selected query join')
    # Geometry raw and actual cleanup q are directly observed, not inferred from source id.
    geom=[f for f in x['geometry']if f['stage']=='hmce_cleanup'];req(bool(geom),'actual geometry cleanup')
    native=[f for f in x['events']if f['stage']=='ca3_cleanup'];req(len(native)==len(geom),'geometry native cleanup join')
    req(all(a['source']==x['key']and a['raw']['sha256']==b['q']['sha256']and a['selected']['sha256']==b['pole']['sha256']for a,b in zip(geom,native)),'actual cleanup raw/selected receipt join')
    begin=[f for f in x['geometry']if f['stage']=='hmce_begin'];selected=[f for f in x['geometry']if f['stage']=='hmce_selected'];req(len(begin)==len(selected)==1 and begin[0]['source']==selected[0]['source']==x['key'] and sel[0]['sha256']==selected[0]['selected_query']['sha256'],'source and selected q receipt join')
    q0=arr(geom[0]['raw']);q1=arr(geom[0]['actual']);qs=arr(sel[0]);qr=arr(raw[0]);req(q0.shape==q1.shape==qs.shape==qr.shape==(64,),'64D boundary')
    return dict(key=x['key'],split=x['split'],eventful=bool(first['eventful']),status=first['status'],mode=x['mode'],tag=x['tag'],
                frames=fs,prep=preagg,first_prefill=pre[0],last_prefill=pre[-1],decoder_initial=winagg,decoder_all=decagg,first_decoder=dec[0],
                prep_to_decoder_initial=overlap(preagg,winagg),prep_to_decoder_all=overlap(preagg,decagg),
                source_raw_sha=begin[0]['raw_sha'],q_raw_sha=geom[0]['raw']['sha256'],q_presented_sha=geom[0]['actual']['sha256'],q_selected_sha=sel[0]['sha256'],
                q_raw=vec(q0),q_presented=vec(q1),q_selected=vec(qs),q_observed=vec(qr),q_raw_presented_cos=cos(q0,q1),q_raw_selected_cos=cos(q0,qs))
def inventory(start):
    out={}
    for r in start['sources']:
        raw=r['raw'].encode();req(sha(raw)==r['raw_sha'],'actual source raw digest');f=s.parse(raw)
        if f is None:continue
        key=r.get('source',r.get('source_id',r.get('key')));ids=tuple(p.identity.resolve(raw).decode()for p in f.participants)
        question=f.query_marker.resolve(raw).decode();ctx=f.situation.resolve(raw).decode()
        out[key]=dict(raw_sha=r['raw_sha'],ids=ids,query=question,context=ctx,phase=r['phase'],template=f.template,split=r['split'])
    return out

def load(paths,kind):
    # Exact complete/restore gate; A1 single terminal complete.
    d=collections.defaultdict(dict);complete=set();restored=set();inv={};terminal=None;counts=collections.Counter();dose={};owner0=None;W0=None;clocks={}
    for p in paths:
        for x in read(p):
            st=x['stage'];counts[st]+=1
            if st=='start':inv.update(inventory(x));owner0=x['owner'];W0=x['W']
            if st=='arm_start':req(x['owner']==owner0,'original owner arm start');clocks[x['mode']]=x['clock']
            if st=='arm_terminal'and x['status']=='COMPLETE':complete.add(x['mode'])
            if st=='arm_restored':
                req(x['owner']==owner0 and x['W']==W0 and x['clock']==clocks[x['mode']],'owner W clock exact arm restore');restored.add(x['mode'])
            if st=='terminal':terminal=x.get('status');req(x['owner']==owner0,'terminal exact restored owner')
            if st=='dose_summary':dose.setdefault(x['mode'],[]).append({k:x[k]for k in ('wave','physical_ticks','lessons','scored','W_applied','mesh_applied','mesh_encoder_applied','temporal_applied')})
            if st=='panel'and x['tag']in (('pre-first','post-first')if kind=='native'else ('angle-stock','angle-0.35-adaptive','angle-0.35-sham')):
                z=first_panel(x);req(x['key']in inv and inv[x['key']]['raw_sha']==z['source_raw_sha'],'source raw inventory to actual source receipt join');k=(x['tag'],x['mode']);req(x['key']not in d[k],'duplicate source row');d[k][x['key']]=z
    modes={'stock','adaptive','sham'}
    if kind=='native':req(modes<=complete&restored,'required completed/restored arms only')
    else:req(terminal=='COMPLETE','A1 full terminal')
    return d,inv,dose,dict(counts)

def metric(z):
    p=z['prep'];d=z['decoder_initial'];a=z['decoder_all'];f=z['first_prefill'];r=z['first_decoder'];l=z['last_prefill'];o=z['prep_to_decoder_initial']
    return dict(prefill_input_eff=f['input']['effective_coordinates'],last_prefill_input_eff=l['input']['effective_coordinates'],
                first_decoder_input_eff=r['input']['effective_coordinates'],last_prefill_peak=l['input']['peak_share'],first_decoder_peak=r['input']['peak_share'],
                prefill_common_norm2_total=p['input_norm2_total'],initial_decoder_common_norm2_total=d['input_norm2_total'],all_decoder_norm2_total=a['input_norm2_total'],
                prep_gate_hhi=p['gate_hhi_mean'],decoder_initial_gate_hhi=d['gate_hhi_mean'],prep_spikes=p['total_spikes'],last_prep_spikes=sum(l['spikes']),
                decoder_initial_spikes=d['total_spikes'],decoder_all_spikes=a['total_spikes'],prep_spike_mass_routed=o['prep_spike_mass_routed_fraction'],
                prep_spike_mass_gate=o['prep_spike_mass_gate_fraction'],prep_to_decoder_gate_cos=o['gate_cosine'],
                prep_mesh_l1=p['mesh_l1_mean'],decoder_initial_mesh_l1=d['mesh_l1_mean'],decoder_initial_zonal_winners=sum(d['winner_counts'][2:]),
                decoder_initial_final_recurrent=d['final_counts'][0],decoder_initial_final_zonal=sum(d['final_counts'][2:]),
                physical_ticks=p['ticks']+a['ticks'],first_decoder_ticks=a['ticks'],initial_decoder_ticks=d['ticks'],
                q_raw_selected_cos=z['q_raw_selected_cos'])
def medmap(xs):
    if not xs:return {}
    out={}
    for k in xs[0]:
        vals=[x[k]for x in xs if x[k] is not None];out[k]={'n':len(vals),'median':float(statistics.median(vals))if vals else None,'min':min(vals)if vals else None,'max':max(vals)if vals else None}
    return out
def by_zone(rs):
    out={}
    for phase in ('prep','decoder_initial','decoder_all'):
        z={}
        for k in ('ticks','gate_by_zone','active_ticks_by_zone','common_input_exposure_by_zone','participation_norm2_proxy_by_zone','spikes_by_zone','winner_counts','final_counts'):
            y=np.sum([r[phase][k]for r in rs],axis=0);z[k]=float(y)if y.ndim==0 else vec(y)
        out[phase]=z
    return out

def route_patterns(rs):
    counter=collections.Counter();spikes=collections.defaultdict(float)
    for r in rs:
        pre=[f for f in r['frames']if f['prep']];de=[f for f in r['frames']if not f['prep']];n=r['decoder_initial']['ticks']
        def path(fs):return tuple(tuple(sorted(f['active']))for f in fs)
        key=(path(pre),path(de[:n]),path(de[n:]))
        counter[key]+=1;spikes[key]+=sum(sum(f['spikes'])for f in de[n:])
    return [dict(pre=pre,initial=ini,recovery=rec,rows=counter[(pre,ini,rec)],recovery_spikes=spikes[(pre,ini,rec)])for pre,ini,rec in sorted(counter)]
def joined(d,kind):
    tags=['pre-first','post-first']if kind=='native'else ['angle']
    result={}
    for tag in tags:
        arms={m:d[(tag,m)]if kind=='native'else d[('angle-stock'if m=='stock'else 'angle-0.35-'+m,m)]for m in ('stock','adaptive','sham')}
        keys=sorted(set.intersection(*(set(x)for x in arms.values())));req(len(keys)==(24 if kind=='native'else 16),'matched complete source panel')
        groups={'all':keys,'adaptive_loss':[k for k in keys if arms['stock'][k]['eventful']and not arms['adaptive'][k]['eventful']],
                'stock_adaptive_both_eventful':[k for k in keys if arms['stock'][k]['eventful']and arms['adaptive'][k]['eventful']]}
        stats={};pairs={}
        for group,ks in groups.items():
            if not ks:continue
            stats[group]={m:dict(metrics=medmap([metric(arms[m][k])for k in ks]),zones=by_zone([arms[m][k]for k in ks]),route_patterns=route_patterns([arms[m][k]for k in ks]))for m in arms}
            # Native raw selected q changes after learning, always actual same-source matched differences, not causal.
            for m in ('adaptive','sham'):
                qmetrics=[];dm=[]
                for k in ks:
                    b,c=arms['stock'][k],arms[m][k];mb,mc=metric(b),metric(c)
                    qmetrics.append({q+'_cos':cos(np.asarray(b[q]),np.asarray(c[q]))for q in ('q_raw','q_presented','q_selected')})
                    dm.append({j:mc[j]-mb[j] if mc[j]is not None and mb[j]is not None else None for j in mb})
                pairs[group+'/'+m]=dict(n=len(ks),query_cos=medmap(qmetrics),candidate_minus_stock=medmap(dm))
        result[tag]=dict(keys=keys,groups=groups,stats=stats,paired=pairs)
    return result

def role_swap(d,inv,tag,kind):
    if kind=='native':arms={m:d[(tag,m)]for m in ('stock','adaptive','sham')}
    else:arms={m:d[('angle-stock'if m=='stock'else 'angle-0.35-'+m,m)]for m in ('stock','adaptive','sham')}
    keys=set.intersection(*(set(x)for x in arms.values()));groups=collections.defaultdict(list)
    for k in sorted(keys):
        z=inv[k];g=(tuple(sorted(z['ids'])),z['query'],z['context'],z['phase'],z['template'],z['split']);groups[g].append(k)
    pairs=[]
    for ks in groups.values():
        if len(ks)!=2:continue
        k,l=ks;req(tuple(reversed(inv[k]['ids']))==tuple(inv[l]['ids']),'true opposite participant orientations')
        r={'pair':ks}
        for m,a in arms.items():
            x,y=a[k],a[l];r[m]={q+'_cos':cos(np.asarray(x[q]),np.asarray(y[q]))for q in ('q_raw','q_presented','q_selected')}
            r[m]['both_eventful']=x['eventful']and y['eventful'];r[m]['either_eventful']=x['eventful']or y['eventful']
        pairs.append(r)
    out={}
    for m in arms:
        out[m]={k:dict(below_985=sum(r[m][k]<.985 for r in pairs),median=statistics.median(r[m][k]for r in pairs))for k in ('q_raw_cos','q_presented_cos','q_selected_cos')}
        out[m]['both_eventful']=sum(r[m]['both_eventful']for r in pairs)
    return dict(pairs=len(pairs),summary=out,rows=pairs)

def compact_rows(d,kind):
    # Keep reproducible per-source measurements and per-frame SHA+phase metrics; no copied tensor bytes or answers.
    return {'/'.join(k):list(v.values())for k,v in d.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--angle',nargs='+',type=Path,required=True);p.add_argument('--orientation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    native,ni,dose,nc=load([a.native],'native');angle,ai,_,ac=load(a.angle,'angle')
    o=json.loads(a.orientation.read_text());o_small={k:o[k]for k in ('selected','held','actual_fixed_parity')}
    out=dict(scope='descriptive actual native physical receipt audit; no physiological causality, no new physical ticks, no ATP energy or true per-zone feedforward current claim',
             source_pins={x.name:file_sha(x)for x in [a.native,*a.angle,a.orientation]},source_stage_counts={'native':nc,'A1':ac},
             inventory={'native':len(ni),'A1':len(ai)},training_dose=dose,native=joined(native,'native'),A1=joined(angle,'angle'),
             role_swap={'native_pre':role_swap(native,ni,'pre-first','native'),'native_post':role_swap(native,ni,'post-first','native'),'A1':role_swap(angle,ai,'angle','angle')},
             O1=o_small,rows={'native':compact_rows(native,'native'),'A1':compact_rows(angle,'angle')})
    raw=json.dumps(out,separators=(',',':'),allow_nan=False).encode();
    if a.out.suffix=='.gz':
        with open(a.out,'wb')as f:
            with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
    else:a.out.write_bytes(raw)
    summary={k:v for k,v in out.items()if k!='rows'};a.out.with_name('summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print('native groups',out['native']['post-first']['groups']);print('role pairs', {k:v['summary']for k,v in out['role_swap'].items()})
if __name__=='__main__':main()
