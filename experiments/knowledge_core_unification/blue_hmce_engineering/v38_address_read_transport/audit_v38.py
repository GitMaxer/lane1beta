#!/usr/bin/env python3
"""Exact replay of V17f. Score bytes validated, no counterfactual score computed."""
import argparse,ast,base64,gzip,hashlib,json,struct
from pathlib import Path
import numpy as np
from read_transport import Transport,unit,AddressLedger
RAW='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'
def sha(b):return hashlib.sha256(b).hexdigest()
def req(v,m):
    if not v:raise RuntimeError(m)
def tensor(r,n):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype='<f4')
    req(r['shape']==[n] and r['dtype']=='float32' and len(a)==n and np.isfinite(a).all() and sha(b)==r.get('sha256',r.get('raw_sha')),'exact tensor')
    return a.astype(np.float64),b

def native_hash(b,n):
    raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest()
    return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)

def load(path):
    h=hashlib.sha256();g={k:{} for k in ('A192','A-after-B96','B96')};term=None;count=0
    with gzip.open(path,'rb') as f:
        for l in f:
            h.update(l);count+=1;x=json.loads(l)
            if x['stage']=='terminal':term=x
            if x['stage']!='v17_actual_free' or x['tag'] not in g:continue
            req(not x['teacher_forced'] and not x['target_output_authority'],'target-free free run')
            first=x['ranks'][0];req(first['eventful'] and first['position']==0 and first['target'] is None and first['prefix']==[],'actual first committed read')
            b=base64.b64decode(first['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4')
            req(len(s)==50257 and np.isfinite(s).all() and sha(b)==first['score_f32_sha256'] and int(s.argmax())==first['winner'],'actual full score')
            q=next(z for z in x['source_receipts'] if z['stage']=='v17_source_selected')
            qq,qb=tensor(q['postcleanup'],64);key=ast.literal_eval(q['source_key']);match=[]
            for z in x['events']:
                if z['stage']=='decoder_component' and z['pos']==0:
                    r,rb=tensor(z['read'],516)
                    if native_hash(rb,516)==first['feature_sha256'] and z['q']['sha256']==sha(qb):match.append(r)
            req(bool(match),'exact native feature and source q join')
            src=x['source_instance_sha'];req(src not in g[x['tag']],'duplicate source')
            g[x['tag']][src]={'q':qq,'r':match[-1],'dyad':tuple(sorted(key[0])),'form':int(x['source_id'].rsplit('-',1)[1]),'id':x['source_id'],'qsha':sha(qb),'authority':x['learned_row_authority'],'row':q['selected_row'],'key':q['source_key']}
    req(h.hexdigest()==RAW and term['status']=='ACTUAL_ORDINARY_A192_B96_COMPLETE' and term['exact_original_restore'],'exact complete raw')
    req(len(g['A192'])==len(g['A-after-B96'])==24 and len(g['B96'])==48 and set(g['A192'])==set(g['A-after-B96']),'expected cohort')
    for k in g['A192']:
        a,b=g['A192'][k],g['A-after-B96'][k]
        req(a['qsha']==b['qsha'] and a['row']==b['row'] and a['key']==b['key'],'identical A physical source address')
    return g,count

def arrays(g,keys):return np.stack([g[k]['q'] for k in keys]),np.stack([g[k]['r'] for k in keys])
def stats(err,base):
    return {'n':len(err),'mean_L2':float(np.mean(err)),'median_L2':float(np.median(err)),'improved':int(np.sum(err<base-1e-12)),'worsened':int(np.sum(err>base+1e-12)),'mean_reduction':float(np.mean(base-err))}

def run(path):
    g,n=load(path);a=g['A192'];b=g['A-after-B96'];new=g['B96'];ds=sorted({x['dyad'] for x in a.values()});req(len(ds)==2,'two independent participant dyads')
    req(all(z['authority'] for z in a.values()),'prior actual learned-row authority')
    oldkeys=list(a); allq,_=arrays(a,oldkeys); ledger=AddressLedger.capture('V17f-exposed-owner', [a[k]['row'] for k in oldkeys], allq.astype('<f4'))
    results=[]
    for held in ds:
        other=next(d for d in ds if d!=held)
        fit=[k for k,x in a.items() if x['dyad']==other and x['form']==0]
        cal=[k for k,x in a.items() if x['dyad']==other and x['form']==1]
        test=[k for k,x in a.items() if x['dyad']==held]
        # Third formulation of fit dyad excluded outright, no calibration on held dyad or new task.
        req((len(fit),len(cal),len(test))==(4,4,12),'frozen split cardinality')
        fq,fo=arrays(a,fit);_,fn=arrays(b,fit);cq,co=arrays(a,cal);_,cn=arrays(b,cal);tq,to=arrays(a,test);_,tn=arrays(b,test)
        m=Transport.fit(fq,fo,fn,cq,co,cn);base=np.linalg.norm(to-tn,axis=1)
        out,act=m.apply(tq,tn);delta=out-tn
        uncon,ua=m.propose(tq,scoped=False)
        # Ungated global and local baselines, equal-paired data, cap equal to candidate.
        global_d=np.mean(fo-fn,axis=0);global_d*=min(1.,m.cap/max(np.linalg.norm(global_d),1e-12));global_p=np.broadcast_to(global_d,tn.shape)*m.alpha
        # Exact norm matched, random orthogonal-coordinate surrogate, fixed seed.
        rng=np.random.default_rng(3801);perm=rng.permutation(tn.shape[1]);sign=rng.choice([-1,1],tn.shape[1]);sham=delta[:,perm]*sign
        local_sham=uncon[:,perm]*sign
        req(np.allclose(np.linalg.norm(sham,axis=1),np.linalg.norm(delta,axis=1),rtol=0,atol=1e-12),'matched correction norm')
        nq,nr=arrays(new,list(new));nout,na=m.apply(nq,nr);shift=np.linalg.norm(nout-nr,axis=1)
        row={'fit_dyad':other,'held_dyad':held,'fit_sources':[a[k]['id'] for k in fit],'cal_sources':[a[k]['id'] for k in cal],'held_sources':[a[k]['id'] for k in test],'cal_alpha':m.alpha,'cal_threshold':m.threshold,'cap':m.cap,'held_nearest_cosines':list((unit(tq)@m.q.T).max(axis=1)),'B_nearest_cosine_range':[float((unit(nq)@m.q.T).max(axis=1).min()),float((unit(nq)@m.q.T).max(axis=1).max())], 'held_active':int(act.sum()),'B_active':int(na.sum()),'B_max_shift':float(shift.max()),'B_exact_unchanged':int(np.sum(np.all(nout==nr,axis=1))), 'metrics':{ 'stock':stats(base,base),'qualified':stats(np.linalg.norm(to-out,axis=1),base),'qualified_sham':stats(np.linalg.norm(to-tn-sham,axis=1),base),'ungated_local':stats(np.linalg.norm(to-tn-uncon,axis=1),base),'ungated_local_sham':stats(np.linalg.norm(to-tn-local_sham,axis=1),base),'ungated_global':stats(np.linalg.norm(to-tn-global_p,axis=1),base)},'held_rows':[{'source':a[k]['id'],'norm':float(np.linalg.norm(delta[i])),'pre_post_error':float(base[i]),'corrected_error':float(np.linalg.norm(to[i]-out[i]))} for i,k in enumerate(test)]}
        # Ledger includes only pre-B acquired row/q, never held read targets.
        lout,la=ledger.apply(m,'V17f-exposed-owner',[b[k]['row'] for k in test],tq.astype('<f4'),tn,enabled=True)
        lb,lbact=ledger.apply(m,'V17f-exposed-owner',[z['row'] for z in new.values()],nq.astype('<f4'),nr,enabled=True)
        ldelta=lout-tn; lsham=ldelta[:,perm]*sign
        row['ledger']={'old_addresses':len(ledger.keys),'held_active':int(la.sum()),'B_active':int(lbact.sum()),'B_exact_unchanged':int(np.sum(np.all(lb==nr,axis=1))), 'B_ungated_mean_shift':float(np.linalg.norm(m.propose(nq,scoped=False)[0],axis=1).mean()),'held_global_ledger_metrics':stats(np.linalg.norm(to-tn-global_p*la[:,None],axis=1),base),'held_metrics':stats(np.linalg.norm(to-lout,axis=1),base),'matched_sham':stats(np.linalg.norm(to-tn-lsham,axis=1),base)}
        row['ledger']['geometry_gate']=bool(la.all() and not lbact.any() and np.array_equal(lb,nr) and row['ledger']['held_metrics']['improved']==12 and row['ledger']['held_metrics']['mean_L2']<row['ledger']['matched_sham']['mean_L2'])
        row['pass']=bool(row['held_active']==12 and row['B_exact_unchanged']==48 and row['metrics']['qualified']['improved']==12 and row['metrics']['qualified']['mean_L2']<row['metrics']['qualified_sham']['mean_L2'])
        results.append(row)
    return {'raw_decompressed_sha256':RAW,'raw_lines':n,'scope':'detached actual first-read geometry only; no native W matrix, no generated counterfactual scores, no learned EOS claim; two dyads in one exposed seed; calibration shares fit dyad, B participants overlap A', 'folds':results,'strict_geometry_gate':all(x['pass'] for x in results),'address_ledger_geometry_gate':all(x['ledger']['geometry_gate'] for x in results),'native_release_permitted':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.archive);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({'folds':[{k:v for k,v in x.items() if k in ('fit_dyad','held_dyad','cal_alpha','cal_threshold','held_active','B_active','B_exact_unchanged','metrics','ledger','pass')} for x in d['folds']],'strict_geometry_gate':d['strict_geometry_gate'],'address_ledger_geometry_gate':d['address_ledger_geometry_gate']},indent=2))
