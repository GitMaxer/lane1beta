#!/usr/bin/env python3
"""Archived actual G12c first-read localization and frozen target-free bridge.

This never owns a native model; no teacher labels, W matrices or score values
enter the bridge, even for qualification. Final scores only fingerprint drift.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import g12_read_bridge as bridge
from audit_native_v3 import iter_receipts,req,unpack

ARMS=('stock','precleanup_only','conflict_true'); BLOCKS={'u':(0,64),'history':(64,128),'binding':(128,384),'population':(384,512),'rates':(512,516),'whole':(0,516)}

def native_ob(r,raw):
    q=[x for x in r['events']if x['stage']=='selected_query'];d=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0]
    req(len(q)==len(d)==1 and len(q[0]['indices'])<=1 and r['ranks'][0]['position']==0,'actual source onset selected query/row/read join')
    q=q[0];d=d[0];return bridge.Observation(raw,r['owner_after'],q['indices'][0]if q['indices']else-1,unpack(q['q']).astype(np.float32),unpack(d['read']).astype(np.float32),bool(r['ranks'][0]['eventful']))

def source_index(r):
    out={}
    for x in r['cases']:
        raw=x['prompt'].encode();f=bridge.parse(raw)
        req(hashlib.sha256(raw).hexdigest()==x['raw_sha']and f is not None and f.template==x['template']and repr(bridge.route(raw))==x['route_key'],'exact literal source witness bytes')
        # Explicitly discard teacher response/IDs/target.
        out[x['key']]=dict(raw=raw,category=x['category'],split=x['split'],template=f.template,facet=f.facet,key=bridge.route(raw),source_sha=x['raw_sha'])
    req(len(out)==72,'frozen source cohort');return out

def load_train(path):
    cases=None;panels={}
    for r in iter_receipts(path):
        if r['stage']=='start':cases=source_index(r)
        if r['stage']!='panel':continue
        c=cases[r['key']]
        if c['split']!='train'or c['facet']!='color':continue
        a=r.get('arm');tag=r['tag']
        if (a,tag) in (('stock_A','post-first'),('conflict_true','retention-first')):panels[a,r['key']]=native_ob(r,c['raw'])
    req(len(panels)==32,'actual complete TRAIN paired onset reads')
    pairs={}
    for k,c in cases.items():
        if c['split']=='train'and c['facet']=='color':pairs[c['key'],c['template']]=bridge.Pair(panels['stock_A',k],panels['conflict_true',k])
    req(len(pairs)==16,'actual paired fit/CAL TRAIN literal sources');return cases,pairs

def fit_cal(path,seed):
    cases,pairs=load_train(path);charts={k:bridge.fit(v)for(k,t),v in pairs.items()if t==0};req(len(charts)==8,'fixed eight source charts');cal={k:(bridge.calibrate(pairs[k,1],c,charts,seed),pairs[k,1].current)for k,c in charts.items()}
    meta={repr(k):dict(fit_source_sha=c.fit_raw_sha,fit_q_sha=bridge.sha(c.fit_q),fit_row=c.fit_row,delta_u_sha=bridge.sha(c.delta_u),delta_b_sha=bridge.sha(c.delta_b),fit_delta_u=c.delta_u.tolist(),fit_delta_binding=c.delta_b.tolist(),CAL_source_sha=hashlib.sha256(cal[k][1].raw).hexdigest(),CAL_q_sha=bridge.sha(cal[k][1].q),CAL_row=cal[k][1].row,CAL_result=cal[k][0])for k,c in sorted(charts.items())}
    return cases,charts,cal,meta

def val(t):return unpack(t).reshape(-1)
def comp(x,y):
    return dict(same=np.array_equal(x,y),norm_before=bridge.norm(x),norm_after=bridge.norm(y),l2=float(np.linalg.norm(x-y)),cosine=bridge.cos(x,y)if bridge.norm(x)>bridge.EPS and bridge.norm(y)>bridge.EPS else None)
def phase_frames(r,prep):
    return [x for x in r['events']if x['stage']=='physical'and (x['prep']if prep else not x['prep']and x['position']==0)]
def physical(a,b,prep):
    x,y=phase_frames(a,prep),phase_frames(b,prep);req(x and y,'actual first onset/prep frames')
    fields={}
    for z in ('input','router','weights','mesh'):
        fields[z]=dict(first=comp(val(x[0][z]),val(y[0][z])),last=comp(val(x[-1][z]),val(y[-1][z])),mean=comp(np.stack([val(t[z])for t in x]).mean(0),np.stack([val(t[z])for t in y]).mean(0)))
    def spikes(fr):return np.stack([np.abs(unpack(t['spikes'])).reshape(4,-1).sum(1)for t in fr]).sum(0).tolist()
    return dict(n_before=len(x),n_after=len(y),active_before=[t['active']for t in x],active_after=[t['active']for t in y],same_active_first=x[0]['active']==y[0]['active'],same_active_sequence=[t['active']for t in x]==[t['active']for t in y],spike_abs_sum_before=spikes(x),spike_abs_sum_after=spikes(y),fields=fields)

def geometry(ra,rb,c):
    a,b=native_ob(ra,c['raw']),native_ob(rb,c['raw']);blocks={k:comp(a.read[s:e].astype(float),b.read[s:e].astype(float))for k,(s,e)in BLOCKS.items()}
    return dict(source_sha=c['source_sha'],category=c['category'],route=repr(c['key']),eventful_before=a.eventful,eventful_after=b.eventful,selected_q=comp(a.q.astype(float),b.q.astype(float)),row_before=a.row,row_after=b.row,same_W_hash=ra['W_after']==rb['W_after'],same_fullscore_hash=ra['ranks'][0]['score_f32_sha256']==rb['ranks'][0]['score_f32_sha256'],same_read_hash=bridge.sha(a.read)==bridge.sha(b.read),blocks=blocks,prefill=physical(ra,rb,True),decoder_first=physical(ra,rb,False))

def med(ts):
    ts=[t for t in ts if t is not None];return float(np.median(ts))if ts else None

def summarize(rows):
    out=dict(n=len(rows),same_selected_q=sum(r['selected_q']['same']for r in rows),same_row=sum(r['row_before']==r['row_after']for r in rows),both_eventful=sum(r['eventful_before']and r['eventful_after']for r in rows),same_W=sum(r['same_W_hash']for r in rows),same_fullscore=sum(r['same_fullscore_hash']for r in rows),same_read=sum(r['same_read_hash']for r in rows),blocks={k:{z:med([r['blocks'][k][z]for r in rows])for z in ('norm_before','norm_after','l2','cosine')}for k in BLOCKS})
    for stage in ('prefill','decoder_first'):
        rs=[x[stage]for x in rows];out[stage]=dict(same_active_first=sum(x['same_active_first']for x in rs),same_active_sequence=sum(x['same_active_sequence']for x in rs),median_frames_before=med([x['n_before']for x in rs]),median_frames_after=med([x['n_after']for x in rs]),median_total_zonal_spike_proxy_before=med([sum(x['spike_abs_sum_before'])for x in rs]),median_total_zonal_spike_proxy_after=med([sum(x['spike_abs_sum_after'])for x in rs]),per_field={z:{frame:dict(same=sum(x['fields'][z][frame]['same']for x in rs),median_cos=med([x['fields'][z][frame]['cosine']for x in rs]),median_l2=med([x['fields'][z][frame]['l2']for x in rs]))for frame in ('first','last','mean')}for z in ('input','router','weights','mesh')})
    return out

def run(path,seed=3577):
    # First pass reads true TRAIN only. Freeze all chart coefficients and CAL
    # qualification before second pass touches held actual read tensors.
    cases,charts,cal,meta=fit_cal(path,seed);frozen=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    ps={}
    for r in iter_receipts(path):
        if r['stage']!='panel':continue
        a,t=r.get('arm'),r['tag']
        if (a,t)==('stock_A','post-first')or(a in ARMS and t=='retention-first')or(a=='conflict_true'and t=='post-second'):ps[a,t,r['key']]=r
    req(len(ps)==5*36,'complete actual 36 source cohort per relevant completed panel')
    localization={};evaluations=[]
    for arm in ARMS:
        rows={k:geometry(ps['stock_A','post-first',k],ps[arm,'retention-first',k],c)for k,c in cases.items()if c['facet']=='color'}
        localization[arm]=dict(all=summarize(list(rows.values())),by_category={cat:summarize([r for r in rows.values()if r['category']==cat])for cat in sorted({z['category']for z in rows.values()})},rows=rows)
    for k,c in cases.items():
        if c['facet']=='color'and c['split']=='train':continue
        tag='retention-first'if c['facet']=='color'else'post-second';ob=native_ob(ps['conflict_true',tag,k],c['raw']);out,reason=bridge.apply(ob,charts,cal,seed);admitted=reason=='admitted_detached';old=native_ob(ps['stock_A','post-first',k],c['raw'])if c['facet']=='color'else None
        if c['facet']!='color'or c['category'] in ('new_partner','unknown_ref'):req(not admitted and all(np.array_equal(out[m],ob.read)for m in ('candidate','angle_sham','deranged')),'exact stock safety for novel/unseen/B route')
        if not admitted:req(all(np.array_equal(out[m],ob.read)for m in ('candidate','angle_sham','deranged')),'any refused source exact unchanged stock')
        row=dict(source=k,source_sha=c['source_sha'],category=c['category'],facet=c['facet'],reason=reason,admitted_detached=admitted,current_q_sha=bridge.sha(ob.q),current_row=ob.row,stock_read_sha=bridge.sha(ob.read),candidate_sha=bridge.sha(out['candidate']),angle_sham_sha=bridge.sha(out['angle_sham']),deranged_sha=bridge.sha(out['deranged']),angle_u=out['angle_u'],angle_binding=out['angle_binding'],deranged_source=out['deranged_source'],prior_observed_geometry_available=old is not None,distances={m:bridge.chord(out[m],old.read)for m in ('candidate','angle_sham','deranged')}if old is not None else None)
        if old is not None:row['distances']['stock']=bridge.chord(ob.read,old.read)
        evaluations.append(row)
    req(hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==frozen,'frozen fit/CAL before/after held unchanged')
    groups={}
    for facet,cat in sorted({(x['facet'],x['category'])for x in evaluations}):
        xs=[x for x in evaluations if x['facet']==facet and x['category']==cat];adm=[x for x in xs if x['admitted_detached']];groups[facet+'/'+cat]=dict(n=len(xs),admitted=len(adm),status_counts=dict(collections.Counter(x['reason']for x in xs)),admitted_only_distances={m:med([x['distances'][m]for x in adm if x['distances']is not None])for m in ('stock','candidate','angle_sham','deranged')},all_distances={m:med([x['distances'][m]for x in xs if x['distances']is not None])for m in ('stock','candidate','angle_sham','deranged')})
    return dict(scope='archived actual native read/physical localization plus detached target-free source-local read candidate; no W/score target or new native owner',seed=seed,fit_CAL_snapshot_sha=frozen,fit_charts=len(charts),CAL_charts_qualified=sum(x[0]['qualified']for x in cal.values()),charts=meta,held_safety_groups=groups,held_safety_proposals=evaluations,localization=localization)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:d[k]for k in ('fit_charts','CAL_charts_qualified','held_safety_groups')})
if __name__=='__main__':main()
