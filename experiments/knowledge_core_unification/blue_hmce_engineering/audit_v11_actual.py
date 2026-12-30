#!/usr/bin/env python3
"""Independent read-only V11 actual native receipt audit, prefix-safe.
Source protocol reused only for frozen inventory; no owner or native forward.
"""
from pathlib import Path
import argparse,base64,collections,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path[:0]=[str(BASE/'blue_hmce_performance/P11'),str(BASE/'next_native'),str(BASE/'blue_hmce_native'),str(BASE/'blue_hmce_typed_filter'),str(HERE)]
from audit_v14_stock import req,sha,canon,native_sha,tensor,ASCII_BPE,prefix_read,panel_check
from run_native_v11 import inventory,ARMS,SEED
from compact_v7 import DirectionV7
from crossed_v7 import parse
P11_SHA='3d2b97ddbe1759342955c4451115281dd03372257e379ae9e801f16e5565c2a9'

def raw_signature(r):return sha(json.dumps(dict(actual=r['actual'],ranks=r['ranks'],receipts=r['receipts'],events=r['events']),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def source_inventory(start,bpe):
    train,rows=inventory();req(start['train_source_receipts']==[dict(id=s.source_id,raw_sha=s.digest,split=s.split)for s in train]and len(train)==48,'exact fixed source enrollment')
    d=DirectionV7(enabled=True,seed=SEED);req(d.enroll(train)['qualified'],'exact detached source-only enrollment')
    cases={}
    for r,x in zip(start['cases'],rows):
        s=x['source'];ids=bpe.encode(s.raw);piece=[bpe.piece(i)for i in ids];occ=sha(canon(dict(source_id=s.source_id,revision=0,scheme='v7',raw_sha=s.digest,ids=ids,piece_shas=[sha(z)for z in piece])))
        req(r==dict(key=s.source_id,pair=x['pair'],category=x['category'],side=x['side'],known=x['known'],prompt=s.prompt,raw_sha=s.digest,prompt_ids=ids,source_bpe_sha=occ,changed_span=None if x.get('changed_span')is None else list(x['changed_span']),old=x.get('old'),replacement=x.get('replacement')),'actual independent source/BPE occurrence inventory')
        cases[r['key']]=dict(r,direction=d.direction(s.raw))
    req(len(cases)==10 and len(start['cases'])==10 and len({tuple(c['prompt_ids'])for c in cases.values()})==10,'ten independent full BPE sources')
    return cases

def physical(r,c,bpe,start):
    # P11 pure score/cap validation reused; V11 serialized owner/W only per panel,
    # tick restored asserted by frozen runner, arm terminal separately checked.
    req(r['owner_after']==start['owner']and r['W_after']==start['W'],'actual serialized exact owner/W restoration')
    req(r['parity_sha']==raw_signature(r),'actual unmodified raw panel SHA')
    p=dict(r,raw_sha=c['raw_sha']);owner=dict(owner=start['owner'],W=start['W'],tick=start['tick'],provider=start['provider_sha'])
    return panel_check(dict(key=r['key'],panel=p,owner_after=owner),c,bpe,owner)

def g8_expected(c,bpe,stock_ids,mode):
    """Independent exact literal ref/mass occurrence and nearest unused sham."""
    f=parse(c['prompt'].encode());req(f is not None,'actual source grammar for G8')
    spans=[(s.start,s.end)for p in f.participants for s in (p.identity,p.measurement)];ids=c['prompt_ids'];bounds=[];n=0
    for t in ids:
        piece=bpe.piece(t);bounds.append((n,n+len(piece)));n+=len(piece)
    protected=[i for i,(l,r)in enumerate(bounds)if any(l<b+1 and r>a+1 for a,b in spans)]
    stock=[i for i,t in enumerate(ids)if t in set(stock_ids)];req([ids[i]for i in stock]==stock_ids,'exact actual stock occurrence order')
    missing=[i for i in protected if i not in stock];cand=set(range(len(ids)))-set(stock)-set(protected);sham=[]
    for i in missing:
        if not cand:break
        j=min(cand,key=lambda j:(abs(j-i),j));sham.append(j);cand.remove(j)
    qualified=len(sham)==len(missing)and bool(missing);extra=[] if not qualified or mode=='stock'else missing if mode=='preserve'else sham;sites=sorted(set(stock)|set(extra));out=[ids[i]for i in sites]
    return dict(status='qualified'if qualified else'no_missing_or_matched_source_budget',mode=mode,source_sha=c['raw_sha'],stock_sites=stock,protected_sites=protected,missing=missing,matched_sham_sites=sham,added_sites=extra,actual_sites=sites,stock_ids=stock_ids,actual_ids=out,stock_count=len(stock),actual_count=len(sites))

def extract_filter(r,c,stats,start,bpe):
    logs=r['geometry'];arm=r['arm'];cap=r['events'];known=c['known'];ids=c['prompt_ids'];occ=c['source_bpe_sha']
    if arm=='stock_bare':req(not logs,'bare no adapter');return dict(scope='bare',qualified=False,plans={},refusals=[])
    if arm=='g8_direct_preserve':
        req(known,'direct G8 only known declared comparison');stim=[z for z in logs if z['stage']=='actual_native_stimulus'];sdr=[z for z in logs if z['stage']=='actual_native_sdr'];req(stim and sdr,'actual direct G8 delivery')
        fp=[z for z in logs if z['stage']=='typed_filter'];req(fp,'actual direct G8 filter proof')
        for z in fp:req({k:v for k,v in z.items()if k not in ('stage','point')}==g8_expected(c,bpe,z['stock_ids'],'preserve'),'independent direct G8 occurrence and matched-budget proof')
        cs=[z for z in cap if z['stage']=='stimulus_vector'and z['caller'][0]=='compute_clause_attractor_poles'];sh={z['sdr']['sha256']for z in cap if z['stage']=='ca3_cleanup'and z['sdr']is not None}
        req(len(cs)==len(stim)and all(a['ids']==v['input_ids']and a['vector']['sha256']==v['vector_sha']==sha(base64.b64decode(v['vector64_b64'],validate=True))for a,v in zip(cs,stim))and all(z['sdr_sha']in sh for z in sdr),'actual direct G8 cap stimulus/SDR join')
        return dict(scope='direct_G8',qualified=False,plans={},refusals=[],stimulus=[(z['input_ids'],z['delivered_ids'],z['vector_sha'])for z in stim],sdr=[(z['delivered_ids'],z['sdr_sha'])for z in sdr])
    begin=[z for z in logs if z['stage']=='v11_begin'];req(len(begin)==1 and begin[0]['source']==r['key']and begin[0]['source_sha']==c['raw_sha']and begin[0]['bpe_sha']==occ,'actual V11 source identity')
    plans={z['point']:z for z in logs if z['stage']=='v11_filter_plan'};req(len(plans)==sum(z['stage']=='v11_filter_plan'for z in logs),'unique source factor filter decisions')
    for z in plans.values():
        req(z['source_sha']==c['raw_sha'],'actual source plan identity')
        for k in ('stock','actual'):
            sites=z[k+'_sites'];v=z[k+'_ids'];req(sites==sorted(set(sites))and all(0<=i<len(ids)for i in sites)and [ids[i]for i in sites]==v,'exact ordered source occurrence/multiplicity')
        if arm in ('wrapped_default','sidecar_only')or not known:req(z['actual_ids']==z['stock_ids']and z['actual_sites']==z['stock_sites']and z['protected_sites']==[],'stock or unknown exact delivered occurrence')
        elif arm in ('v10_preserve','v10_sham'):
            expected=g8_expected(c,bpe,z['stock_ids'],'preserve'if arm=='v10_preserve'else'sham');req(all(z[k]==expected[k]for k in ('stock_sites','protected_sites','actual_sites','actual_ids')),'independent actual protected source and matched sham occurrence proof')
    side=[z for z in logs if z['stage']=='v11_sidecar'];cl=[z for z in logs if z['stage']=='v11_actual_clause_diagnostic'];sel=[z for z in logs if z['stage']=='v11_selected'];q=next(z['q']for z in cap if z['stage']=='selected_query');qh=q['sha256']
    req(len(sel)==1 and sel[0]['q_sha']==qh and sel[0]['transport']=='disabled_or_stock','actual selected source query unchanged by native transport')
    for z in side:
        payload=z['payload'];req(z['query_sha']==qh and z['digest']==sha(canon([occ,z['status'],qh,sha(canon(payload))])),'actual sidecar no q authority')
        if payload:
            d=c['direction'];enc=lambda x:None if x is None else base64.b64encode(x).decode();req(known and payload['scheme']=='v7'and payload['direction_sha']==d.digest and payload['raw_geometry_b64']==enc(d.raw_geometry_bytes)and payload['unit_direction_b64']==enc(d.direction_bytes)and payload['property_residual_b64']==enc(d.property_residual_bytes)and tuple(payload['anchor_sha'])==d.anchor_sha and payload['property_residual_auto_mixed']is False,'independent exact source-only sidecar direction')
    for z in cl:
        p=z['payload'];req(sha(canon(p))==z['digest']and p['source_sha']==c['raw_sha']and p['preserve_all']and not p['routing_authority'],'actual literal clause no routing authority')
    stim=[z for z in cap if z['stage']=='stimulus_vector'and z['caller'][0]=='compute_clause_attractor_poles'];clean=[z for z in cap if z['stage']=='ca3_cleanup'];sdr_hash={z['sdr']['sha256']for z in clean if z['sdr']is not None};native_stim=[z for z in logs if z['stage']=='v11_actual_stimulus'];native_sdr=[z for z in logs if z['stage']=='v11_actual_sdr']
    req(len(stim)==len(native_stim)and all(a['ids']==b['given_ids'] and a['vector']['sha256']==b['vector_sha']and a['tick']==b['tick']for a,b in zip(stim,native_stim)),'actual cap stimulus and adapter result join')
    fins=[z for z in logs if z['stage'] in ('v11_physical_receipt','v11_physical_receipt_refused')];req(len(fins)==1 and fins[0]['cap_verified'] is True,'actual complete or explicit refused delivery receipt');f=fins[0];ref=[z.get('reason')for z in logs if z['stage'] in ('v11_refusal','v11_physical_receipt_refused')]
    result=dict(scope=f['stage'],qualified=f['stage']=='v11_physical_receipt',plans=plans,refusals=ref,stimulus=[(z['given_ids'],z['delivered_ids'],z['vector_sha'])for z in native_stim],sdr=[(z['delivered_ids'],z['sdr_sha'])for z in native_sdr])
    if not result['qualified']:
        req(f['source_sha']==c['raw_sha']and f['physical_ticks']==stats['ticks']and f['eventful']==stats['first_eventful'],'actual cap-only refusal receipt');return result
    p=f['payload'];req(sha(canon(p))==f['physical_sha']and p['raw_sha']==c['raw_sha']and p['source_id']==r['key']and p['source_revision']==0 and p['bpe_receipt']==occ and p['evidence']=='native_adapter','actual complete source delivery digest')
    req(f['observation_result']=='observation_disabled'and not p['output_authority']and not p['training_authority']and p['actual_weights_b64'] is None and p['weight_sha']is None and p['pretemporal_analog_b64'] is None,'no unsupported actual weights/training/output authority')
    if not known:req(p['source_status']!='known_source','unknown cannot become source known')
    req(p['tick_before']==start['tick']and p['tick_after']==start['tick']+stats['ticks']and p['eventful']==stats['first_eventful']and p['sidecar_sha']==[z['digest']for z in side]and p['clause_diagnostics']==[z['digest']for z in cl],'actual live physical ticks and sidecar receipt join')
    req(qh==p['delivered_query_sha']==sha(base64.b64decode(p['delivered_query_b64'],validate=True)),'actual selected delivered 64D bytes')
    bq=tensor(q);norm=float(np.linalg.norm(np.frombuffer(bq,dtype='<f4').astype(float)));transport=dict(source_sha=c['raw_sha'],status='disabled_or_stock',base_sha=qh,angle=0.,norm=norm,changed=False,direction_sha=None,query=qh,matched_sham=qh);req(sha(canon(transport))==p['transport_sha'],'no hidden transport')
    ps=p['all_filter_plans'];ds=p['all_filter_deliveries'];req(set(ps)==set(ds)==set(plans)and ps,'complete actual filter plans/deliveries')
    for pt,x in ps.items():
        y=ds[pt];z=plans[pt];keys=('status','stock_ids','stock_sites','actual_ids','actual_sites','protected_sites');req(x['digest']==z['digest']and all(x[k]==z[k]for k in keys),'exact plan payload/log')
        if known and arm in ('v10_preserve','v10_sham'):req(x['g8_receipt']==g8_expected(c,bpe,x['stock_ids'],'preserve'if arm=='v10_preserve'else'sham'),'actual exact independent full G8 filter receipt')
        else:req(x['g8_receipt']=={},'stock/unknown no experimental G8 plan authority')
        body=dict(point=pt,source_sha=c['raw_sha'],receipt_sha=sha(canon(x['g8_receipt'])),**{k:x[k]for k in keys});req(sha(canon(body))==x['digest']and y['point']==pt and y['filter_sha']==x['digest']and y['actual_ids']==x['actual_ids']and y['actual_sites']==x['actual_sites']and sha(canon({k:v for k,v in y.items()if k!='digest'}))==y['digest'],'actual exact plan/delivery digest')
        sr=[u for u in native_stim if u['delivered_ids']==x['actual_ids']];sd=[u for u in native_sdr if u['delivered_ids']==x['actual_ids']and u['sdr_sha']in sdr_hash];req(bool(sr)if pt=='fallback_stimulus'else bool(sd)if pt=='fallback_sdr'else bool(sr and sd),'actual appropriate source stimulus/SDR join')
        if pt=='primary_clause':req(any(u['stage']=='primary_filter'and u['input']==ids and u['selected']==x['actual_ids']for u in cap),'actual primary filter occurrence join')
    cap_sha=sha(canon(dict(raw=[z for z in cap if z['stage']=='raw_query'],selected=[z for z in cap if z['stage']=='selected_query'],prep=[z for z in cap if z['stage']=='preparation'],physical=[z for z in cap if z['stage']=='physical'],stimulus=stim,cleanup=clean)));req(cap_sha==p['adapter_receipt_sha'],'actual independent cap source/prep/physical delivery hash')
    result.update(source_status=p['source_status'],physical_sha=f['physical_sha']);return result

def comparison(a,b):
    raw=raw_signature(a)==raw_signature(b);changes=[];same=all(a[k]==b[k]for k in ('actual','ranks','receipts'))and len(a['events'])==len(b['events'])
    if same and not raw:
        for i,(x,y)in enumerate(zip(a['events'],b['events'])):
            if x==y:continue
            if x['stage']==y['stage']=='stimulus_vector'and {k:v for k,v in x.items()if k!='caller'}=={k:v for k,v in y.items()if k!='caller'}:
                changes.append(dict(event=i,base=x['caller'],candidate=y['caller']))
            else:same=False;break
    return dict(raw_exact=raw,caller_only_exact=raw or same and bool(changes),caller_only_differences=changes,raw_a=raw_signature(a),raw_b=raw_signature(b),raw_strict_success=raw)

def pair_contrasts(panels,cases,audit):
    """No target metric: exact observed BPE-retention/q/read/score contrasts."""
    out=[]
    def selected(p):return next(z['q']for z in p['events']if z['stage']=='selected_query')
    def cleanup(p):return next(z for z in p['events']if z['stage']=='ca3_cleanup')
    def cos(a,b):
        x=np.frombuffer(tensor(a),dtype='<f4').astype(np.float64);y=np.frombuffer(tensor(b),dtype='<f4').astype(np.float64)
        return float(x@y/max(1e-12,float(np.linalg.norm(x)*np.linalg.norm(y))))if x.shape==y.shape else None
    for arm in ARMS:
        for pair in sorted({c['pair']for c in cases.values()if c['known']}):
            cs=[c for c in cases.values()if c['pair']==pair];keys=[c['key']for c in cs]
            if not all((arm,k)in panels for k in keys):continue
            a,b=(panels[arm,k]for k in keys);x,y=(audit[arm,k]for k in keys);qa,qb=selected(a),selected(b);ca,cb=cleanup(a),cleanup(b)
            ap=x['delivery']['plans'];bp=y['delivery']['plans'];points={pt:dict(actual_ids_exact=ap[pt]['actual_ids']==bp[pt]['actual_ids'],stock_ids_exact=ap[pt]['stock_ids']==bp[pt]['stock_ids'])for pt in set(ap)&set(bp)}
            fa=[z['selected']for z in a['events']if z['stage']=='primary_filter'];fb=[z['selected']for z in b['events']if z['stage']=='primary_filter']
            ua=next(z['vector']for z in a['events']if z['stage']=='raw_query');ub=next(z['vector']for z in b['events']if z['stage']=='raw_query')
            pa=[z for z in a['events']if z['stage']=='physical'];pb=[z for z in b['events']if z['stage']=='physical'];ordinals=[]
            for i,(l,r)in enumerate(zip(pa,pb)):
                ordinals.append(dict(ordinal=i,ticks=[l['tick'],r['tick']],positions=[l['position'],r['position']],prep=[l['prep'],r['prep']],**{k+'_exact':l[k]['sha256']==r[k]['sha256']for k in ('input','mesh','router','weights','spikes')},active_exact=l['active']==r['active']))
            out.append(dict(arm=arm,pair=pair,category=cs[0]['category'],sources=keys,raw_BPE_exact=cs[0]['prompt_ids']==cs[1]['prompt_ids'],raw_query_exact=ua['sha256']==ub['sha256'],raw_query_cos=cos(ua,ub),physical_frames=[len(pa),len(pb)],physical_ordinal=ordinals,actual_cap_primary_filter_exact=fa==fb,plan_points=points,
                first_cleanup_q_exact=ca['q']['sha256']==cb['q']['sha256'],first_cleanup_cos=cos(ca['q'],cb['q']),first_cleanup_sdr_exact=ca['sdr'] is not None and cb['sdr']is not None and ca['sdr']['sha256']==cb['sdr']['sha256'],
                selected_q_exact=qa['sha256']==qb['sha256'],selected_q_cos=cos(qa,qb),first_eventful=[x['physical']['first_eventful'],y['physical']['first_eventful']],first_read_exact=x['physical']['first_read_sha']is not None and x['physical']['first_read_sha']==y['physical']['first_read_sha'],
                first_score_exact=a['ranks'][0]['score_f32_sha256']==b['ranks'][0]['score_f32_sha256'],first_winners=[a['ranks'][0]['winner'],b['ranks'][0]['winner']],raw_teacher_targets=0))
    return out

def run(raw,vocab):
    rows,prefix=prefix_read(raw)
    if not rows:return dict(prefix=prefix,completed=False,audited_panels=0,terminal=None)
    start=rows[0];req(start['stage']=='start'and start['seed']==SEED and tuple(start['arms'])==ARMS and start['teacher_targets']==0 and start['tick']==0,'fixed V11 initial native read-only protocol')
    pins=json.loads((HERE/'V11_SOURCE_PINS.json').read_text());req(start['pins']==pins and all(sha((BASE/k).read_bytes())==v for k,v in pins.items())and sha((BASE/'blue_hmce_performance/P11/audit_v14_stock.py').read_bytes())==P11_SHA,'frozen actual V11 source and independent score helper pins')
    bpe=ASCII_BPE(vocab);cases=source_inventory(start,bpe);panels={};audit={};terminals=[];comparisons=[];counts=collections.Counter();scope=collections.Counter();card=[]
    for r in rows[1:]:
        if r['stage']=='panel':
            arm=r['arm'];c=cases[r['key']];req(arm==ARMS[len(terminals)] and (arm,r['key'])not in panels and all(r[k]==c[k]for k in ('key','pair','category','known','side')),'ordered actual panel arm/source inventory');prior=[k for a,k in panels if a==arm];expect=[k for k,v in cases.items()if arm!='g8_direct_preserve'or v['known']];req(r['key']==expect[len(prior)],'exact ordered panel inventory')
            s=physical(r,c,bpe,start);d=extract_filter(r,c,s,start,bpe);panels[arm,r['key']]=r;audit[arm,r['key']]=dict(physical=s,delivery=d);counts.update(dict(panels=1,ticks=s['ticks'],full_scores=s['full_scores'],eventful=s['eventful'],tensors=s['tensor_count']));scope[d['scope']]+=1
            base='stock_bare'if arm in ('wrapped_default','sidecar_only')or(not c['known']and arm in ('v10_preserve','v10_sham'))else'v10_preserve'if arm=='g8_direct_preserve'else None
            if base:
                q=comparison(panels[base,r['key']],r);q.update(base=base,arm=arm,key=r['key']);comparisons.append(q);req(q['raw_exact'],'original V11 strict raw parity')
                if arm=='g8_direct_preserve':v=audit[base,r['key']]['delivery'];req(d['stimulus']==v['stimulus']and d['sdr']==v['sdr'],'direct G8 vs V11 actual delivery exact')
            if arm=='v10_sham'and c['known']:
                prev=audit['v10_preserve',r['key']]['delivery']['plans'];now=d['plans'];req(set(prev)==set(now),'matched cardinality plan points')
                for pt in prev:
                    x,y=prev[pt],now[pt];req(x['stock_ids']==y['stock_ids']and len(x['actual_ids'])==len(y['actual_ids']),'matched actual cardinality');card.append(dict(source=r['key'],point=pt,stock=len(x['stock_ids']),preserve=len(x['actual_ids']),sham=len(y['actual_ids'])))
        elif r['stage']=='arm_terminal':
            arm=ARMS[len(terminals)];req(r['arm']==arm and len([1 for a,k in panels if a==arm])==(8 if arm=='g8_direct_preserve'else 10)and r['owner']==start['owner']and r['W']==start['W']and r['tick']==start['tick'],'actual complete arm exact owner/W/tick restore');terminals.append(arm)
        elif r['stage']=='terminal':continue
        else:raise RuntimeError('unexpected raw stage '+r['stage'])
    terminal=next((x for x in rows if x['stage']=='terminal'),None)
    if terminal:
        req(len(terminals)==len(ARMS)and len(panels)==58 and terminal['panels']==58 and terminal['stock_exact_parity']==24 and terminal['direct_g8_exact_parity']==8 and terminal['train_ticks']==0 and terminal['release_permitted'] is False and terminal['matched_cardinality']==card and terminal['scope_status']=={k:v for k,v in scope.items()if k in ('v11_physical_receipt','v11_physical_receipt_refused')},'actual complete runner terminal reconstructed')
    return dict(scope='Independent actual read-only V11 audit, no owner/teacher/learning. Raw parity strict; caller-only diagnostics not waiver.',prefix=prefix,completed=terminal is not None,completed_arms=terminals,counts=dict(counts),scope_counts=dict(scope),comparisons=comparisons,matched_cardinality=card,pair_contrasts=pair_contrasts(panels,cases,audit),panels={f'{a}/{k}':v for (a,k),v in audit.items()},terminal=terminal)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--vocab',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw,a.vocab);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print({k:d[k]for k in ('prefix','completed','completed_arms','counts','scope_counts')if k in d})
