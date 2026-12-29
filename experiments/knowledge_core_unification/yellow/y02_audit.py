#!/usr/bin/env python3
"""Independent read-only Y02 raw audit. Rehash native FP32 arrays and score bytes.
Do not treat distinct physical states or onset tokens as acquired language.
"""
from __future__ import annotations
import argparse, base64, hashlib, itertools, json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

MODES=('off','context','sham')
def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def arr(t):
    raw=base64.b64decode(t['b64'],validate=True)
    req(sha(raw)==t['sha256'],'raw tensor digest')
    dtype=np.dtype(t['dtype']);req(dtype.kind in 'bifu' and len(t['shape'])<=4,'unexpected captured dtype/shape')
    x=np.frombuffer(raw,dtype=dtype).reshape(t['shape']);req(np.isfinite(x).all(),'nonfinite raw tensor');return x

def physical(r):return [e for e in r['events']if e['stage']=='physical']
def decode(r):return [e for e in r['events']if e['stage']=='decoder_component']
def sel(r):return [e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
def apical(r):return [e for e in r['scoped']if e['stage']=='scoped_apical' and e['row']is not None]
def tc(r):return [e for e in r['scoped']if e['stage']=='context_transport']
def geometry(r):return [e['geometry']for e in r['scoped']if e['stage']=='scoped_cleanup' and e['geometry']is not None]
def fingerprint(r,stage,field):return tuple(e[field]['sha256'] if e[field] is not None else None for e in r['events']if e['stage']==stage)
def frames(r,field):return tuple(e[field]['sha256']if e[field]is not None else None for e in physical(r)if e['position']==0)
def first_score(r):return r['ranks'][0]['score_f32_sha256']
def first_read(r):return r['ranks'][0]['feature_sha256']
def eventful(r):return bool(r['ranks'][0]['eventful'])
def winner(r):return r['receipts'][0]['argmax']
def score(r):return np.frombuffer(base64.b64decode(r['ranks'][0]['score_f32_b64'],validate=True),dtype='<f4')
def l2(a,b):return float(np.linalg.norm(a.astype(np.float64)-b.astype(np.float64)))

def check_nested(x):
    if isinstance(x,dict):
        if set(('shape','dtype','sha256','b64'))<=set(x):arr(x);return 1
        return sum(check_nested(v)for v in x.values())
    if isinstance(x,list):return sum(check_nested(v)for v in x)
    return 0

def audit(path):
    blob=Path(path).read_bytes();rows=[json.loads(line)for line in blob.splitlines()]
    start,terminal=rows[0],rows[-1];req(start['stage']=='start'and terminal['stage']=='terminal','raw endpoint inventory')
    req(terminal['status']=='COMPLETE','nonterminal/failure '+str(terminal))
    req(start['seed']==terminal['seed']and start['seed']in (2947,2953),'preregistered seed')
    d=start['design'];req(d['modes']==list(MODES) and len(d['known'])==12 and len(d['unknown'])==7 and d['decision_cap']==1,'design')
    trained=next(x for x in rows if x['stage']=='trained_anchor');req(len(trained['rows'])==4 and len({tuple(x['key'])for x in trained['rows']})==4,'stable row inventory')
    writes=[r for r in rows if r['stage']=='scoped_ca3_write'];traces=[r for r in rows if r['stage']=='scoped_native_trace'];actual=[r for r in rows if r['stage']=='ca3_write'];training=[r for r in rows if r['stage']=='training']
    req(len(writes)==len(traces)==len(actual)==4 and len(training)==1 and training[0]['physical_ticks']==40 and training[0]['expected_positions']==8,'actual training budget and writes')
    for w,t,a in zip(writes,traces,actual):req(w['source']==t['source']==a['key'] and w['row']==t['row']==a['selected'] and t['status']=='unique' and w['admission']=='APPEND','exact writer/trace join')
    req(all(a['bank_after']==b['bank_before']for a,b in zip(writes,writes[1:])) and writes[-1]['bank_after']==trained['bank'],'native bank chain')
    req(all(trained[k]==terminal[k]for k in ('owner','w','bank','sidecar')) and terminal['execution_permitted'] is False and terminal['release_permitted'] is False,'native terminal')
    panels={(x['tag'],x['key'],x['mode']):x for x in rows if x['stage']=='panel'};caps={(x['tag'],x['key'],x['mode']):x for x in rows if x['stage']=='transport_capture'}
    expected={(tag,k,m)for tag,keys in [('known',d['known']),('unsupported',d['unknown']),('partner_revoked',[d['partner_revoke']]),('row_revoked',[d['row_revoke']])]for k in keys for m in MODES}
    req(set(panels)==set(caps)==expected and len(panels)==63 and sum(x['stage']=='panel'for x in rows)==63 and sum(x['stage']=='transport_capture'for x in rows)==63,'fixed paired panel')
    counts=Counter();permode=defaultdict(Counter);arrays=0;mixangles=[]
    for key,r in panels.items():
        tag,source,mode=key;c=caps[key];r0=panels[tag,source,'off'];known=tag in ('known','partner_revoked')
        req(r['owner_after']==trained['owner']and r['sidecar_after']==trained['sidecar'],'same exact restored owner/sidecar')
        req(len(r['ranks'])==len(r['receipts'])==1 and r['ranks'][0]['position']==0 and r['ranks'][0]['full_vocabulary_count']==50257,'complete native one-position score')
        raw=base64.b64decode(r['ranks'][0]['score_f32_b64'],validate=True);s=score(r)
        req(sha(raw)==first_score(r) and len(s)==50257 and np.isfinite(s).all() and int(np.argmax(s))==winner(r),'native full score digest/winner')
        p=physical(r);req(len(p)==r['actual']['physical_ticks']and [e['tick']for e in p]==list(range(41,41+len(p))),'physical ticks exact')
        arrays+=check_nested(r['events'])+check_nested(c)
        permode[mode]['ticks']+=len(p);permode[mode]['eventful']+=int(eventful(r));permode[mode]['onset_correct_known']+=int(tag=='known'and eventful(r)and winner(r)==r['expected'][0]);counts['score_vectors']+=1
        if known:
            sr=sel(r);req(len(sr)==1 and apical(r)and all(a['row']==sr[0]['row']and a['trace_status']=='unique'for a in apical(r)),'real known scoped row and trace')
            req(sr[0]['row']==sel(r0)[0]['row'] and fingerprint(r,'selected_query','q')==fingerprint(r0,'selected_query','q'),'stable selected row+query across modes')
            permode[mode]['authority_known']+=1
        else:req(not sel(r)and not apical(r)and all(not e['authority']for e in r['scoped']if e['stage']=='scoped_cleanup'),'unsupported/revoked false authority')
        transports=tc(r);mixes=c['mixes'];transmissions=c['transmissions']
        if mode=='off':req(not transports and not mixes,'disabled transport executed')
        else:
            req(len(transports)>=1 and len(mixes)==sum(e['applied']or e['reason']=='current_source_and_context'for e in transports),'actual mix invocation inventory')
            for e in transports:
                req(e['authority_created'] is False and e['execution_permitted'] is False,'transport authority')
                matched=[x for x in transmissions if x['input']['sha256']==e['transported_mesh']and x['output']['sha256']==e['actual_transmitted']]
                req(matched,'actual native encoded transport join')
                if tag!='known':req(e['applied'] is False and e['native_mesh']==e['transported_mesh'],'unsupported/revoked partner changed context')
                if e['applied']:
                    matching=[x for x in mixes if x['input']['sha256']==e['native_mesh']and x['output']['sha256']==e['transported_mesh']and x['residual']['sha256']==e['context_residual']and x['applied']]
                    req(matching,'actual input/residual/mix join');x=matching[0];u=arr(x['input']).astype(np.float64);v=arr(x['output']).astype(np.float64)
                    norm=np.linalg.norm(u);unit=u/norm;cos=float(unit@v/np.linalg.norm(v));req(abs(cos-math.cos(.125))<2e-6 and abs(norm-np.linalg.norm(v))<2e-5*max(1,norm),'actual angle/norm')
                    residual=arr(x['residual']).astype(np.float64)
                    if mode=='sham':
                        residual=np.zeros_like(unit);residual[int(np.argmin(np.abs(unit)))]=1.
                    tangent=residual-float(residual@unit)*unit;req(np.linalg.norm(tangent)>1e-6,'invalid tangent direction')
                    predicted=norm*(math.cos(.125)*unit+math.sin(.125)*tangent/np.linalg.norm(tangent))
                    req(x['mode']==mode and float(np.max(np.abs(predicted-v)))<2e-6*max(1,norm),'actual tangent direction differs from declared arm')
                    mixangles.append(math.acos(min(1,max(-1,cos))));permode[mode]['applied']+=1
        if tag!='known'and mode!='off':
            req(first_score(r)==first_score(r0) and first_read(r)==first_read(r0) and r['events']==r0['events'],'refused transport changed actual native state')
        if tag=='known':
            counts['same_tick_'+mode]+=int(len(p)==len(physical(r0)))
    # Within each stable row, compare the predeclared three source contexts.
    grouping=defaultdict(list)
    for k in d['known']:grouping[sel(panels['known',k,'off'])[0]['row']].append(k)
    req(len(grouping)==4 and all(len(v)==3 for v in grouping.values()),'fixed three contexts per stable key')
    pair_metrics={};by_mode={};known_margin_deltas={}
    for mode in MODES:
        counter=Counter();dist=[];read_dist=[];details=[];classes=defaultdict(Counter);class_dist=defaultdict(list);class_read_dist=defaultdict(list)
        for row,keys in grouping.items():
            for a,b in itertools.combinations(keys,2):
                x,y=panels['known',a,mode],panels['known',b,mode]
                gx,gy=geometry(x),geometry(y);req(gx and gy and gx[0]['anchor']==gy[0]['anchor'],'same stable anchor')
                tx,ty=tc(x),tc(y)
                fields=dict(context_residual=gx[0]['context_residual']!=gy[0]['context_residual'],stable_q=fingerprint(x,'selected_query','q')!=fingerprint(y,'selected_query','q'),presented=fingerprint(x,'decoder_component','presented')!=fingerprint(y,'decoder_component','presented'),physical_input=frames(x,'input')!=frames(y,'input'),router=frames(x,'router')!=frames(y,'router'),mesh=frames(x,'mesh')!=frames(y,'mesh'),spikes=frames(x,'spikes')!=frames(y,'spikes'),read=first_read(x)!=first_read(y),full_scores=first_score(x)!=first_score(y),winner=winner(x)!=winner(y),both_eventful=eventful(x)and eventful(y),matched_ticks=len(physical(x))==len(physical(y)))
                if mode!='off':fields['transported_mesh']=tuple(e['transported_mesh']for e in tx)!=tuple(e['transported_mesh']for e in ty);fields['encoded']=tuple(e['actual_transmitted']for e in tx)!=tuple(e['actual_transmitted']for e in ty)
                kind="changed_partner" if a in d["known"][8:] or b in d["known"][8:] else "same_partner_wrapper"
                classes[kind]["pairs"]+=1
                for name,val in fields.items():
                    counter[name]+=int(val);classes[kind][name]+=int(val)
                dl=l2(score(x),score(y));dist.append(dl);class_dist[kind].append(dl)
                rx,ry=decode(x)[-1]["read"],decode(y)[-1]["read"];rl=l2(arr(rx),arr(ry));read_dist.append(rl);class_read_dist[kind].append(rl)
                details.append(dict(row=row,keys=[a,b],kind=kind,distinct=fields,full_score_l2=dl,decoder_read_l2=rl))
        pair_metrics[mode]=dict(pairs=len(details),distinct=dict(counter),mean_full_score_l2=float(np.mean(dist)),mean_decoder_read_l2=float(np.mean(read_dist)),by_pair_type={k:dict(v,mean_full_score_l2=float(np.mean(class_dist[k])),mean_decoder_read_l2=float(np.mean(class_read_dist[k])))for k,v in classes.items()},details=details)
        by_mode[mode]=dict(permode[mode])
        deltas=[]
        for k in d["known"]:
            x,y=panels["known",k,mode],panels["known",k,"off"]
            if eventful(x) and eventful(y):
                target=x["expected"][0];sx,sy=score(x),score(y)
                deltas.append(float(sx[target]-sx[50256])-float(sy[target]-sy[50256]))
        known_margin_deltas[mode]=dict(n=len(deltas),mean=float(np.mean(deltas))if deltas else None,positive=sum(v>0 for v in deltas),negative=sum(v<0 for v in deltas))
    return dict(status='INDEPENDENT_NATIVE_TRANSPORT_AUDIT_PASS',seed=start['seed'],raw_sha256=sha(blob),raw_bytes=len(blob),panels=len(panels),tensor_receipts=arrays,full_score_vectors=counts['score_vectors'],physical_train_ticks=40,matched_known_ticks={m:counts['same_tick_'+m]for m in MODES},angle_range=[min(mixangles),max(mixangles)]if mixangles else [],modes=by_mode,within_key=pair_metrics,known_target_eos_margin_change_vs_off=known_margin_deltas,execution_permitted=False,release_permitted=False,acquisition_claim=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(result['status'],result['seed'],result['panels'],result['tensor_receipts'])
if __name__=='__main__':main()
