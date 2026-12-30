#!/usr/bin/env python3
"""Independent actual Y03 crossed-context verifier. Uses no native owner/model fit."""
from __future__ import annotations
import argparse,base64,itertools,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from y02_audit import req,sha,arr,physical,decode,sel,apical,tc,geometry,fingerprint,frames,first_score,first_read,eventful,winner,score,l2,check_nested

MODES=('off','raw','factorized','sham')
ROLES=('giver','receiver')

def factor_reference(vectors,role):
    rng=np.random.default_rng(72019);q,r=np.linalg.qr(rng.normal(size=(64,64)));basis=(q*np.where(np.diag(r)<0,-1.,1.)).astype(np.float32).astype(np.float64)
    x=np.asarray(vectors,dtype=np.float64).sum(axis=0);x/=np.linalg.norm(x)
    p=basis[:,:24].T@x;p/=np.linalg.norm(p);z=np.zeros(64);i=ROLES.index(role);z[24*i:24*(i+1)]=p;return z

def audit(path):
    blob=Path(path).read_bytes();rows=[json.loads(line)for line in blob.splitlines()];start,terminal=rows[0],rows[-1]
    req(start['stage']=='start'and terminal['stage']=='terminal'and terminal['status']=='COMPLETE','nonterminal/failure '+str(terminal))
    req(start['seed']==terminal['seed']and start['seed']in (2963,2969),'preregistered fresh seed')
    d=start['design'];req(d['modes']==list(MODES)and len(d['known'])==16 and len(d['negative'])==3 and len(d['groups'])==4 and d['decision_cap']==1,'design')
    declarations={x['source_id']:x for x in start['source_declaration']};req(len(declarations)==19,'current source declarations')
    # Four crossed source keys; same two templates applied to two distinct partners.
    for g in d['groups']:
        ks=g['cases'];req(len(ks)==4 and g['partner_a']!=g['partner_b'],'crossed groups')
        for i,k in enumerate(ks):
            v=declarations[k];roles={o['role']:o['literal']for o in v['occurrences']};role,literal=g['source_key'];partner=ROLES[1-ROLES.index(role)]
            req(v['requested_role']==role and roles[role]==literal and roles[partner]==(g['partner_a']if i<2 else g['partner_b'])and v['template']==i%2,'actual crossed source identity/partner/template')
    trained=next(x for x in rows if x['stage']=='trained_anchor');req(len(trained['rows'])==4 and len({tuple(x['key'])for x in trained['rows']})==4,'stable row inventory')
    writes=[r for r in rows if r['stage']=='scoped_ca3_write'];traces=[r for r in rows if r['stage']=='scoped_native_trace'];actual=[r for r in rows if r['stage']=='ca3_write'];training=[r for r in rows if r['stage']=='training']
    req(len(writes)==len(traces)==len(actual)==4 and len(training)==1 and training[0]['physical_ticks']==40 and training[0]['expected_positions']==8,'actual training budget and writes')
    for w,t,a in zip(writes,traces,actual):req(w['source']==t['source']==a['key'] and w['row']==t['row']==a['selected']and t['status']=='unique'and w['admission']=='APPEND','exact writer/trace join')
    req(all(a['bank_after']==b['bank_before']for a,b in zip(writes,writes[1:]))and writes[-1]['bank_after']==trained['bank'],'native bank chain')
    req(all(trained[k]==terminal[k]for k in('owner','w','bank','sidecar'))and terminal['execution_permitted']is False and terminal['release_permitted']is False,'terminal ownership')
    panels={(x['tag'],x['key'],x['mode']):x for x in rows if x['stage']=='panel'};caps={(x['tag'],x['key'],x['mode']):x for x in rows if x['stage']=='transport_capture'}
    expected={(tag,k,m)for tag,keys in [('known',d['known']),('unsupported',d['negative']),('partner_revoked',[d['partner_revoke']]),('row_revoked',[d['row_revoke']])]for k in keys for m in MODES}
    req(set(panels)==set(caps)==expected and len(panels)==84 and sum(x['stage']=='panel'for x in rows)==84 and sum(x['stage']=='transport_capture'for x in rows)==84,'fixed paired panel')
    by_mode=defaultdict(Counter);arrays=0;mixangles=[];factors={};targets=defaultdict(list)
    for key,r in panels.items():
        tag,source,mode=key;c=caps[key];r0=panels[tag,source,'off'];known=tag in ('known','partner_revoked')
        req(r['owner_after']==trained['owner']and r['sidecar_after']==trained['sidecar'],'same exact restored owner/sidecar')
        req(len(r['ranks'])==len(r['receipts'])==1 and r['ranks'][0]['position']==0 and r['ranks'][0]['full_vocabulary_count']==50257,'complete native one-position score')
        raw=base64.b64decode(r['ranks'][0]['score_f32_b64'],validate=True);s=score(r)
        req(sha(raw)==first_score(r)and len(s)==50257 and np.isfinite(s).all() and int(np.argmax(s))==winner(r),'native full score digest/winner')
        p=physical(r);req(len(p)==r['actual']['physical_ticks']and [e['tick']for e in p]==list(range(41,41+len(p))),'physical ticks exact')
        arrays+=check_nested(r['events'])+check_nested(c)+check_nested(r['scoped']);by_mode[mode]['ticks']+=len(p);by_mode[mode]['eventful']+=int(eventful(r));by_mode[mode]['full_score_vectors']+=1
        if known:
            sr=sel(r);req(len(sr)==1 and apical(r)and all(a['row']==sr[0]['row']and a['trace_status']=='unique'for a in apical(r)),'real known scoped row and trace')
            req(sr[0]['row']==sel(r0)[0]['row'] and fingerprint(r,'selected_query','q')==fingerprint(r0,'selected_query','q'),'stable selected row+query across modes')
            by_mode[mode]['authority_known']+=1
        else:req(not sel(r)and not apical(r)and all(not e['authority']for e in r['scoped']if e['stage']=='scoped_cleanup'),'unsupported/revoked false authority')
        if tag=='known':
            by_mode[mode]['onset_correct_known']+=int(eventful(r)and winner(r)==r['expected'][0]);by_mode[mode]['matched_known_ticks']+=int(len(p)==len(physical(r0)))
            if eventful(r)and eventful(r0):
                t=r['expected'][0];s0=score(r0);targets[mode].append(float(s[t]-s[50256])-float(s0[t]-s0[50256]))
        transport=tc(r);mixes=c['mixes'];transmissions=c['transmissions'];fs=[e for e in r['scoped']if e['stage']=='factorization'];refused=[e for e in r['scoped']if e['stage']=='factorization_refused']
        req(not refused,'candidate factorization numerical refusal')
        if mode=='factorized'and tag=='known':
            req(len(fs)==1,'one actual witnessed partner factor');f=fs[0];declaration=declarations[source];partner_role=ROLES[1-ROLES.index(declaration['requested_role'])];partner=next(o for o in declaration['occurrences']if o['role']==partner_role)
            req(f['source']==source and f['partner']==partner['literal']and f['partner_role']==partner_role and f['partner_receipt']==source+':'+partner_role+':'+str(partner['start'])and f['authority_created']is False and f['execution_permitted']is False,'factor source witness and role')
            g=geometry(r);req(g and f['partner_ids']==g[0]['span_ids'][partner_role],'actual original BPE partner span')
            vectors=arr(f['partner_vectors']);z=arr(f['factor']);req(vectors.shape==(len(f['partner_ids']),64)and z.shape==(64,)and float(np.max(np.abs(factor_reference(vectors,partner_role)-z)))<2e-6,'independent partner-only projection')
            raw_mix=caps[tag,source,'raw']['mixes'];req(any(x['residual']['sha256']==f['raw_residual']['sha256']for x in raw_mix),'same parent residual as raw arm')
            factors[source]=f
        else:req(not fs,'factorization applied outside eligible factorized arm')
        if mode=='off':req(not transport and not mixes,'disabled transport executed')
        else:
            req(len(transport)>=1 and len(mixes)==sum(e['applied']or e['reason']=='current_source_and_context'for e in transport),'actual mix invocation inventory')
            for e in transport:
                req(e['authority_created']is False and e['execution_permitted']is False,'transport authority')
                req(any(x['input']['sha256']==e['transported_mesh']and x['output']['sha256']==e['actual_transmitted']for x in transmissions),'actual native encoded transport join')
                if tag!='known':req(e['applied']is False and e['native_mesh']==e['transported_mesh'],'unsupported/revoked partner changed context')
                if e['applied']:
                    matching=[x for x in mixes if x['input']['sha256']==e['native_mesh']and x['output']['sha256']==e['transported_mesh']and x['residual']['sha256']==e['context_residual']and x['applied']];req(matching,'actual input/residual/mix join');x=matching[0]
                    if mode=='factorized':req(x['residual']['sha256']==factors[source]['factor']['sha256'],'factor reached actual native mix')
                    u=arr(x['input']).astype(np.float64);v=arr(x['output']).astype(np.float64);norm=np.linalg.norm(u);unit=u/norm;cos=float(unit@v/np.linalg.norm(v));req(abs(cos-math.cos(.125))<2e-6 and abs(norm-np.linalg.norm(v))<2e-5*max(1,norm),'actual angle and norm')
                    residual=arr(x['residual']).astype(np.float64)
                    if mode=='sham':residual=np.zeros_like(unit);residual[int(np.argmin(np.abs(unit)))]=1.
                    tangent=residual-float(residual@unit)*unit;req(np.linalg.norm(tangent)>1e-6,'invalid tangent direction')
                    predicted=norm*(math.cos(.125)*unit+math.sin(.125)*tangent/np.linalg.norm(tangent));req(x['mode']==('sham'if mode=='sham'else'context')and float(np.max(np.abs(predicted-v)))<2e-6*max(1,norm),'actual tangent direction differs from declared arm')
                    mixangles.append(math.acos(min(1,max(-1,cos))));by_mode[mode]['applied']+=1
        if tag!='known'and mode!='off':req(first_score(r)==first_score(r0)and first_read(r)==first_read(r0)and r['events']==r0['events'],'refused transport changed actual native state')
    metrics={}
    for mode in MODES:
        classes=defaultdict(Counter);dist=defaultdict(list);read_dist=defaultdict(list);details=[]
        for g in d['groups']:
            keys=g['cases'];sr=[sel(panels['known',k,mode])[0]['row']for k in keys];req(len(set(sr))==1,'one stable row per crossed key')
            for (i,a),(j,b)in itertools.combinations(enumerate(keys),2):
                x,y=panels['known',a,mode],panels['known',b,mode];gx,gy=geometry(x),geometry(y);req(gx and gy and gx[0]['anchor']==gy[0]['anchor'],'same stable anchor')
                kind='same_partner'if i//2==j//2 else'changed_partner';tx,ty=tc(x),tc(y)
                fields=dict(context_residual=gx[0]['context_residual']!=gy[0]['context_residual'],stable_q=fingerprint(x,'selected_query','q')!=fingerprint(y,'selected_query','q'),presented=fingerprint(x,'decoder_component','presented')!=fingerprint(y,'decoder_component','presented'),physical_input=frames(x,'input')!=frames(y,'input'),router=frames(x,'router')!=frames(y,'router'),mesh=frames(x,'mesh')!=frames(y,'mesh'),spikes=frames(x,'spikes')!=frames(y,'spikes'),read=first_read(x)!=first_read(y),read_raw=fingerprint(x,'decoder_component','read')!=fingerprint(y,'decoder_component','read'),full_scores=first_score(x)!=first_score(y),winner=winner(x)!=winner(y),both_eventful=eventful(x)and eventful(y),matched_ticks=len(physical(x))==len(physical(y)))
                if mode!='off':fields.update(transported_mesh=tuple(e['transported_mesh']for e in tx)!=tuple(e['transported_mesh']for e in ty),encoded=tuple(e['actual_transmitted']for e in tx)!=tuple(e['actual_transmitted']for e in ty))
                if mode=='factorized':fields['factor']=factors[a]['factor']['sha256']!=factors[b]['factor']['sha256'];fields['partner_vector']=factors[a]['partner_vectors']['sha256']!=factors[b]['partner_vectors']['sha256']
                classes[kind]['pairs']+=1
                for name,val in fields.items():classes[kind][name]+=int(val)
                dl=l2(score(x),score(y));rl=l2(arr(decode(x)[-1]['read']),arr(decode(y)[-1]['read']));dist[kind].append(dl);read_dist[kind].append(rl);details.append(dict(row=sr[0],keys=[a,b],kind=kind,distinct=fields,full_score_l2=dl,decoder_read_l2=rl))
        req(classes['same_partner']['pairs']==8 and classes['changed_partner']['pairs']==16,'crossed pair denominator')
        metrics[mode]=dict(by_pair_type={k:dict(v,mean_full_score_l2=float(np.mean(dist[k])),mean_decoder_read_l2=float(np.mean(read_dist[k])))for k,v in classes.items()},details=details)
    return dict(status='INDEPENDENT_CROSSED_NATIVE_AUDIT_PASS',seed=start['seed'],raw_sha256=sha(blob),raw_bytes=len(blob),panels=len(panels),tensor_receipts=arrays,full_score_vectors=len(panels),physical_train_ticks=40,angle_range=[min(mixangles),max(mixangles)],modes={k:dict(v)for k,v in by_mode.items()},target_eos_margin_change_vs_off={k:dict(n=len(v),mean=float(np.mean(v)),positive=sum(x>0 for x in v),negative=sum(x<0 for x in v))for k,v in targets.items()},crossed=metrics,execution_permitted=False,release_permitted=False,acquisition_claim=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(result['status'],result['seed'],result['panels'],result['tensor_receipts'])
if __name__=='__main__':main()
