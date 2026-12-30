#!/usr/bin/env python3
"""Read-only independent raw audit of V19a exposed mechanism; no owner."""
import argparse,base64,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
MODES=('own','opposite_role_same_ref','nonrole_same_role_other_ref','orthogonal_sham')
def need(x,m):
    if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def rec(x):
    b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy();need(sha(b)==x['sha256'] and a.size==math.prod(x['shape'])and np.isfinite(a).all(),'actual FP32 hash and shape');return a
def cos(x,y):
    a=x.astype(np.float64);b=y.astype(np.float64);n=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/n,-1,1))if n>1e-12 else None
def history_targets(path):
    h=hashlib.sha256();d={}
    with path.open('rb')as f:
        for l in f:
            h.update(l);z=json.loads(l)
            if z.get('stage')=='panel' and z.get('mode')=='source_cue'and z.get('tag')=='post':d[z['key']]=dict(target=z['expected'][0],decisions=z['actual']['decision_ids'],scores=[r.get('score_f32_sha256')for r in z['ranks']])
    need(h.hexdigest()=='3ac5671ef5048b765526cddf328e6d25ec20b204c07383d2e0552af54afbe8f0'and len(d)==32,'exact historical actual source cohort expected labels audit only');return d
def audit(path,history):
    h=hashlib.sha256();n=0;stages=collections.Counter();outer=None;owner=None;mech=None;terminal=None;panels={};training=[];verified_scores=0
    with gzip.open(path,'rb')as f:
        for l in f:
            h.update(l);n+=len(l);z=json.loads(l);st=z['stage'];stages[st]+=1
            if st=='v19a_verified_narrow_approval':outer=z
            elif st=='v19_frozen_owner':owner=z;need(z['tick']==720 and z['actual_historical_poles_W_exact'] and z['all_source_train_keys'],'actual historical source arm reconstructed same W/poles')
            elif st=='training':training.append(z)
            elif st=='v19_panel':
                need(owner and z['owner']==owner['owner']and z['W']==owner['W']and z['tick']==owner['tick']and z['side']==owner['side'] and not z['output_authority'],'exact current read-only owner/W/tick/side rollback')
                k=(z['key'],z['mode']);need(k not in panels and z['mode']in MODES,'fixed one source/control receipt')
                rows=z['probe'];need(len(rows)==1,'one actual first cue probe')
                t=rows[0];need(t['position']==0 and t['prefix']==[] and not t['teacher_injected']and not t['foreign_row_authority']and not t['output_authority'],'no later teacher trace output or foreign authority')
                q=t['cue'];own=q['own'];opp=q['opposite'];non=q['nonrole'];need(own['key'][2]==opp['key'][2]and own['key'][1]!=opp['key'][1] and own['key'][1]==non['key'][1]and own['key'][2]!=non['key'][2]and len({own['row'],opp['row'],non['row']})==3 and q['context_row']==own['row'] and not q['trace_replaced'],'source-only own/ref-role/nonrole provenance')
                x=rec(q['original']);y=rec(q['actual_return']);need(sha(x.tobytes())==own['pole_sha'],'actual first original own source pole')
                c=cos(x,y);angle=math.acos(c);norm=np.linalg.norm(y.astype(np.float64))/np.linalg.norm(x.astype(np.float64));need(abs(norm-1)<2e-6 and (np.array_equal(x,y)if z['mode']=='own'else abs(angle-.35)<2e-6),'independent actual angle/norm')
                if t['actual_code_consumed']:need(rec(t['code']['input']).tobytes()==y.tobytes(),'actual native apical code received transformed cue')
                tr=rec(t['transmit']['input']);out=rec(t['transmit']['output']);present=rec(t['presented']);rd=rec(t['read']);need(np.array_equal(out,present),'actual transmitted cue state and native presented')
                phys=[e for e in z['events']if e['stage']=='physical'and not e['prep']and e['position']==0 and e['tick']in t['native_frames']]
                need(phys and all(np.array_equal(rec(e['input']),out)for e in phys),'actual physical pin exact first cue')
                comp=[e for e in z['events']if e['stage']=='decoder_component'and e['pos']==0 and e['read']['sha256']==t['read']['sha256']]
                need(comp and z['join']['physical_pin_exact']and z['join']['actual_read_sha']==t['read']['sha256'],'actual native read and full-score join')
                ranks=z['ranks'];dec=[];first=None
                for a in ranks:
                    if not a['eventful']:continue
                    b=base64.b64decode(a['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4').copy();need(s.size==50257 and np.isfinite(s).all()and sha(b)==a['score_f32_sha256'] and int(s.argmax())==a['winner'],'actual independent full-vocab native score bytes and winner');dec.append(a['winner']);verified_scores+=1
                    if a['position']==0:first=s
                need(not all(r['eventful']for r in ranks)or dec==z['actual']['decision_ids'],'actual native decisions matched score winners')
                target=history[z['key']]['target'];margin=None if first is None else float(first[target]-np.max(np.delete(first,target)));rank=None if first is None else int((first>first[target]).sum())+1
                if z['mode']=='own':need(z['actual']['decision_ids']==history[z['key']]['decisions']and [r.get('score_f32_sha256')for r in ranks]==history[z['key']]['scores'],'actual own baseline historical full score/decision exact')
                panels[k]=dict(target=target,target_margin=margin,target_rank=rank,source=z['key'],split=z['split'],mode=z['mode'],role_ref=own['key'],own_row=own['row'],angle=angle,norm_ratio=float(norm),actual_code=t['actual_code_consumed'],physical_pin=True,read=rd,physical=out,mesh=rec(phys[0]['mesh']),transmit=tr,score=first,eventful=ranks[0]['eventful'],decision=z['actual']['decision_ids'],exact=z['exact'],learned_eos=z['actual']['learned_eos'])
            elif st=='v19_terminal':mech=z
            elif st=='terminal':terminal=z
    need(outer and terminal and not terminal['release_permitted'],'actual prior approval and terminal no release')
    result=[]
    if terminal['status']=='V19A_MECHANISM_COMPLETE_EXACT_RESTORE':
        need(mech and owner and len(panels)==64 and len(owner['sources'])==16 and mech['same_owner'] and mech['no_trace_replacement']and mech['no_writes_in_test']and terminal['approval_closed'],'full predeclared 16 source x4 live read-only controlled panels')
    for s in sorted({k[0]for k in panels}):
        if (s,'own')not in panels:continue
        a=panels[(s,'own')]
        for mode in MODES:
            b=panels.get((s,mode))
            if b is None:continue
            av,bv=a['score'],b['score'];score_delta=None if av is None or bv is None else float(np.linalg.norm(av.astype(np.float64)-bv.astype(np.float64)))
            result.append(dict(source=s,split=b['split'],mode=mode,role_ref=b['role_ref'],own_row=b['own_row'],angle=b['angle'],actual_code=b['actual_code'],eventful=b['eventful'],decision=b['decision'],exact=b['exact'],natural_eos=b['learned_eos'],physical_cos=cos(a['physical'],b['physical']),mesh_cos=cos(a['mesh'],b['mesh']),read_cos=cos(a['read'],b['read']),score_delta=score_delta,target=b['target'],target_margin=b['target_margin'],target_rank=b['target_rank'],target_margin_delta=None if a['target_margin']is None or b['target_margin']is None else b['target_margin']-a['target_margin'],first_winner_changed=bool(a['decision']and b['decision']and a['decision'][0]!=b['decision'][0])))
    groups={}
    for mode in MODES:
        r=[x for x in result if x['mode']==mode];groups[mode]=dict(n=len(r),eventful=sum(x['eventful']for x in r),exact=sum(x['exact']for x in r),natural_eos=sum(x['natural_eos']for x in r),changed_winner=sum(x['first_winner_changed']for x in r),actual_code=sum(x['actual_code']for x in r),median_physical_cos=float(np.median([x['physical_cos']for x in r if x['physical_cos']is not None]))if r else None,median_mesh_cos=float(np.median([x['mesh_cos']for x in r if x['mesh_cos']is not None]))if r else None,median_read_cos=float(np.median([x['read_cos']for x in r if x['read_cos']is not None]))if r else None)
    return dict(raw_sha=h.hexdigest(),raw_bytes=n,gzip_sha=sha(path.read_bytes()),stages=dict(stages),verified_probe_full_scores=verified_scores,training=[dict(wave=z.get('wave'),scored=z.get('scored'),physical_ticks=z.get('physical_ticks'))for z in training],owner=owner,terminal=terminal,mechanism=mech,groups=groups,per_source=result,scope='Exposed seed mechanism-only; actual physical geometry, not independent efficacy or learned role parsing.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--history',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=audit(a.raw,history_targets(a.history));a.out.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in z.items()if k!='per_source'},sort_keys=True))
