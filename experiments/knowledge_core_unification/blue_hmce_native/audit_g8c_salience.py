#!/usr/bin/env python3
"""Independent actual native marker salience/read-only held source audit.

Checks exact captured occurrence vectors/stock weights, positive matched
weight-dose sham, actual one-temporal-transmit proposal arithmetic, actual
CA3/physical read frames and true full-vocab scores. Source pairs from frozen
protocol; no teacher, no native efficacy claim.
"""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,unpack,score,req

def run(path,protocol):
    design=json.loads(protocol.read_text());src={r['source_id']:r for r in design['rows']};req(len(src)==72,'frozen source inventory')
    start=None;terminal=None;cap={};prop={};cal={};panels=collections.defaultdict(dict);done=set();applications=[];refusals=collections.Counter();n=0;free=0;scores=0
    for r in iter_receipts(path):
        n+=1;st=r['stage']
        if st=='start':start=r;req(start['seed']==3559 and start['teacher_targets']==0 and start['protocol_sha']==hashlib.sha256(protocol.read_bytes()).hexdigest(),'exact frozen source protocol')
        elif st=='token_capture':
            x=src[r['source']];req(r['split']==x['split'] and r['full_ids']==x['bpe']['ids'],'actual native BPE source')
            pieces=b''.join(bytes.fromhex(t)for t in r['full_pieces']);req(pieces==b' '+x['raw'].encode(),'actual exact BPE byte partition')
            v=unpack(r['vectors']);w=unpack(r['stock_weights']);b=unpack(r['base_pretemporal']);z=unpack(r['actual_temporal_output']);sites=r['filter']['actual_sites']
            req(v.shape==(len(sites),64)and w.shape==(len(sites),)and b.shape==z.shape==(64,)and np.all(w>0),'actual occurrence inventory')
            cap[(r['source'],r['point'])]=dict(row=r,v=v,w=w,b=b,z=z)
        elif st=='actual_vector_calibration':cal[r['point']]=r['summary']
        elif st=='fixed_source_proposal':
            c=cap[(r['source'],r['point'])];w=unpack(r['actual_weights']);s=unpack(r['weight_sham']);a=unpack(r['analog']);b=unpack(r['weight_sham_analog'])
            req(w.shape==s.shape==c['w'].shape and a.shape==b.shape==(64,)and np.all(w>0)and np.all(s>0),'positive actual proposal weights')
            req(abs(float(w.sum()-c['w'].sum()))<1e-8*max(1.,float(c['w'].sum())) and abs(float(s.sum()-c['w'].sum()))<1e-8*max(1.,float(c['w'].sum())),'matched proposed total weight')
            # Exact protocol literal ref/mass field budget; no weight change outside
            # either participant's retained marker+value sites. Optional ref
            # marker may be filtered, but protected ref value stays present.
            sp=src[r['source']]['spans'];local={site:i for i,site in enumerate(c['row']['filter']['actual_sites'])};used=set()
            for participant in ('participant0.sender','participant1.recipient'):
                for fields in (('ref_marker','ref'),('mass_marker','mass')):
                    ids={local[i]for field in fields for i in sp[participant+'.'+field]['sites']if i in local};req(ids and not used.intersection(ids),'disjoint exact participant field budget');used.update(ids);ix=list(ids)
                    req(abs(float((w[ix]-c['w'][ix]).sum()))<=1e-8*max(1.,float(c['w'][ix].sum())) and abs(float((s[ix]-c['w'][ix]).sum()))<=1e-8*max(1.,float(c['w'][ix].sum())),'exact participant ref/mass weight conservation')
            other=[i for i in range(len(w))if i not in used];req(np.array_equal(w[other],c['w'][other])and np.array_equal(s[other],c['w'][other]),'unrelated literal occurrence weights unchanged')
            req(abs(float(np.abs(w-c['w']).sum()-np.abs(s-c['w']).sum()))<=1e-8*max(1.,float(np.abs(w-c['w']).sum())),'matched positive candidate/sham weight L1 dose')
            prop[(r['source'],r['point'])]=dict(row=r,w=w,s=s,a=a,b=b)
        elif st=='panel':
            req(r['key']in src and src[r['key']]['split']=='heldout','physical held only')
            req(r['owner_after']==start['owner']and r['W_after']==start['W'],'exact read-only owner/W restore')
            [score(z)for z in r['ranks']];scores+=len(r['ranks']);ff=[x for x in r['events']if x['stage']=='physical'];free+=len(ff);req(len(ff)==r['actual']['physical_ticks']and all(y['tick']==x['tick']+1 for x,y in zip(ff,ff[1:])),'actual physical frame ticks')
            geom=r['geometry'];stim=[z for z in geom if z['stage']=='actual_native_stimulus'];cl=[z for z in r['events']if z['stage']=='ca3_cleanup'];sel=[z for z in r['events']if z['stage']=='selected_query'];req(len(sel)==1,'native selected cue observed')
            for z in cl:unpack(z['q']);unpack(z['pole'])
            for z in geom:
                if z['stage']=='native_weight_refusal':refusals[(r['arm'],z['reason'])]+=1
                if z['stage']!='native_weight_applied':continue
                req(r['arm']!='preserve_stock'and z['source_sha']==src[r['key']]['raw_sha'],'actual source qualified native occurrence intervention')
                k=(r['key'],z['point']);p=prop[k];c=cap[k];chosen=p['w']if r['arm']=='fixed_marker'else p['s'];expected=p['a']if r['arm']=='fixed_marker'else p['b'];v=unpack(z['actual_pretemporal']);tx=unpack(z['actual_transmitted'])
                req(np.max(np.abs(v-expected))<=2e-6 and z['proposal']['proposal_sha']==p['row']['proposal_sha'],'actual native arithmetic matches frozen proposal')
                req(z['proposal']['original_sha']==start['method_sha']and len(z['occurrence_calls'])==len(chosen)==len(z['ids']),'pinned real method occurrence count')
                for i,(pos,tid,old,new)in enumerate(z['occurrence_calls']):
                    req(pos==i and tid==z['ids'][i]and abs(old-c['w'][i])<1e-10*max(1.,abs(old)) and abs(new-chosen[i])<1e-10*max(1.,abs(new)),'actual native occurrence scalar replaced as planned')
                req(any(x['vector_sha']==z['actual_transmitted']['sha256']and x['delivered_ids']==z['ids']for x in stim),'actual transmitted vector joined to real source filter stimulus')
                req(any(x['q']['sha256']==z['actual_transmitted']['sha256']for x in cl),'actual transformed output used at native CA3 cleanup')
                applications.append(dict(arm=r['arm'],source=r['key'],point=z['point'],actual_pretemporal_sha=z['actual_pretemporal']['sha256'],actual_transmitted_sha=z['actual_transmitted']['sha256'],proposal_sha=z['proposal']['proposal_sha']))
            first=r['ranks'][0]if r['ranks']else None;dc=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0]
            panels[r['arm']][r['key']]=dict(raw=cl[0]['q']if cl else None,selected=sel[0]['q'],read=dc[0]['read']if len(dc)==1 else None,first_eventful=bool(first and first['eventful']),score_sha=first['score_f32_sha256']if first else None)
        elif st=='arm_terminal':done.add(r['arm']);req(r['owner']==start['owner']and r['W']==start['W']and r['tick']==start['tick'],'same pristine held owner')
        elif st=='terminal':terminal=r
    req(len(cap)==len(prop)==144 and set(cal)=={'primary','fallback'},'complete actual occurrence FIT/CAL/HELD capture')
    req(terminal is not None and terminal['status']=='COMPLETE'and terminal['train_ticks']==0,'completed no native training')
    req(set(panels)==done=={'preserve_stock','fixed_marker','weight_sham'},'three prospectively declared arms complete')
    req(all(c['model'] is None and not c['execution_permitted'] and c['native_updates']==0 for c in cal.values()),'no unqualified adaptive-weight release')
    # This run's declared fixed source intervention may explicitly refuse;
    # no silent missing occurrence application is permitted.
    for arm in ('fixed_marker','weight_sham'):
        observed=[(x['source'],x['point'])for x in applications if x['arm']==arm]
        req(len(observed)==len(set(observed)),'unique real weight application per source/point')
        missing={(key,point)for key in panels[arm]for point in ('primary','fallback')}-set(observed)
        req(len(missing)==sum(v for (a,_),v in refusals.items()if a==arm),'explicit application or refusal per actual source/point')
    out={};threshold=math.sqrt(2*(1-.985))
    for arm,rs in panels.items():
        req(arm in done and len(rs)==36,'complete actual held arm')
        pairs=collections.defaultdict(list)
        for p in design['certificate']['pairs']:
            if p['split']!='heldout':continue
            x,y=rs[p['base']],rs[p['altered']];z={}
            for field in ('raw','selected','read'):
                if x[field]is None or y[field]is None:continue
                a,b=unpack(x[field]).reshape(-1),unpack(y[field]).reshape(-1);n1,n2=np.linalg.norm(a),np.linalg.norm(b)
                if n1<=1e-12 or n2<=1e-12:continue
                xdist=float(np.linalg.norm(a/n1-b/n2));z[field]=dict(distance=xdist,above_CA3_merge_distance=xdist>=threshold,exact=x[field]['sha256']==y[field]['sha256'])
            pairs[p['axis']].append(dict(group=p['group'],keys=[p['base'],p['altered']],vectors=z,both_eventful=x['first_eventful']and y['first_eventful'],score_equal=x['score_sha']==y['score_sha']))
        out[arm]=dict(eventful=sum(x['first_eventful']for x in rs.values()),applications=sum(x['arm']==arm for x in applications),pairs=dict(pairs),summary={k:dict(n=len(v),both_eventful=sum(x['both_eventful']for x in v),score_equal=sum(x['score_equal']for x in v),selected_above_CA3_merge_distance=sum(x['vectors'].get('selected',{}).get('above_CA3_merge_distance',False)for x in v),selected_median_distance=float(np.median([x['vectors']['selected']['distance']for x in v if 'selected'in x['vectors']]))if any('selected'in x['vectors']for x in v)else None)for k,v in pairs.items()})
    return dict(scope='actual native retained occurrence weight control, held physical read only; no teacher/learning',seed=start['seed'],status=terminal['status'],rows=n,actual_token_captures=len(cap),actual_fixed_proposals=len(prop),actual_native_weight_applications=applications,refusals={'/'.join(k):v for k,v in refusals.items()},actual_vector_calibration=cal,held_physical_ticks=free,score_receipts=scores,CA3_merge_unit_distance=threshold,arms=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input,a.protocol);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print({k:v for k,v in d.items()if k not in('arms','actual_native_weight_applications','actual_vector_calibration')})
    for k,v in d['arms'].items():print(k,v['eventful'],v['applications'],v['summary'])
if __name__=='__main__':main()
