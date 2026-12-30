#!/usr/bin/env python3
"""G10a actual native apical code and SWR writer, isolated fresh component."""
from __future__ import annotations
import argparse,base64,gzip,hashlib,json,sys,resource,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from source_protocol_common import sha,require,canonical
HERE=Path(__file__).resolve().parent
BLUE=HERE.parents[2]
RUNTIME=BLUE.parent/'lane1-shared-md4'
sys.path.insert(0,str(RUNTIME));sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'))
import crossed_panel as cp
import torch
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.readout_math import ReadoutMath
ARCHIVE_SHA='5bc250a7aa65a24479f1a45b53fe83e3206cbcf5aee4d7ad1ccaa07966a3441a'
PINS={'ziwago/cognition/language/readout.py':'0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519','ziwago/cognition/language/parts/readout_math.py':'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f','ziwago/cognition/language/parts/banks.py':'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294','ziwago/organism/flat.py':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'}
ANGLE=.35;MATCH_DOSE=.01;SEED=3543;EOS=50256;VARIANTS=('native_duplicate','typed_source','rotated_source_sham')
def tensor(r):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);require(sha(b)==r['sha256']and np.isfinite(a).all(),'exact archived native tensor');return torch.from_numpy(a.copy())
def tsh(x):return sha(x.detach().cpu().contiguous().numpy().tobytes())
def receipt(x):
    a=x.detach().cpu().contiguous().numpy();b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())
def unit(x):
    a=np.asarray(x,float);n=float(np.linalg.norm(a));require(np.isfinite(n)and n>1e-12,'nonzero source geometry');return a/n
def codevec(*parts):
    h=hashlib.sha256(canonical([SEED,*parts]).encode()).digest();b=hashlib.shake_256(h).digest(64*4);return unit(np.frombuffer(b,dtype='<u4').astype(float)*2/(2**32-1)-1)
def literal(raw):
    f=cp.parse(raw);require(f is not None,'exact V4 literal source');p=f.participants;parts=[]
    for r in p:
        parts.append(dict(role=r.grammatical_role,ref=r.identity.text(raw),mass=r.measurement.text(raw),kind=r.kind.text(raw),texture=r.texture.text(raw)))
    role=f.query_marker.text(raw);require(role in ('sender','recipient')and b'badge color'in raw,'literal query role/facet only')
    key=(cp.relation_key(raw),role,'badge')
    return dict(parts=parts,query=role,context=f.situation.text(raw),key=repr(key))
def chart(raw):
    f=literal(raw);parts=f['parts'];anchor=unit(sum(codevec('ref',p['ref'])for p in parts));role=unit(sum(codevec('role-ref',p['role'],p['ref'])for p in parts));prop=unit(sum(codevec('property',p['role'],p['mass'],p['kind'],p['texture'])for p in parts));q=codevec('query',f['query']);c=codevec('context',f['context'])
    return unit(.4*anchor+.6*role+.25*prop+.3*q+.2*c)
def cue(raw,base,variant):
    if variant=='native_duplicate':return base.clone()
    t=chart(raw)
    if variant=='rotated_source_sham':
        rng=np.random.default_rng(np.random.SeedSequence([SEED,1733]));perm=rng.permutation(64);sign=rng.choice([-1.,1.],size=64);t=t[perm]*sign
    a=base.numpy().astype(float);norm=float(np.linalg.norm(a));q=unit(a);z=t-float(t@q)*q;require(np.linalg.norm(z)>1e-10,'nondegenerate typed tangent');out=(norm*(np.cos(ANGLE)*q+np.sin(ANGLE)*unit(z))).astype(np.float32);require(abs(np.linalg.norm(out)-norm)<2e-6 and abs(float(np.arccos(np.clip(unit(out)@q,-1,1)))-ANGLE)<1e-6,'exact norm and angle')
    return torch.from_numpy(out)

def extract(path):
    H=hashlib.sha256();by=defaultdict(list)
    with path.open('rb')as f:
        for i,line in enumerate(f,1):
            H.update(line);x=json.loads(line);st=x['stage']
            if st in ('start','relation_write','ca3_write','relation_trace','native_pair_credit','trained','terminal','arm_terminal')or(st=='panel'and x['tag']=='post'and x['arm']=='apical'):by[st].append((i,x,sha(line)))
    require(H.hexdigest()==ARCHIVE_SHA,'exact G7b finished retry original raw archive')
    start=by['start'][0][1];trained=by['trained'][0][1];terminal=by['terminal'][0][1];require(start['seed']==SEED and terminal['status']=='COMPLETE'and trained['rows']==8 and trained['actual_trace_status']==['unique']*8 and len(by['panel'])==16,'actual completed source cohort and8 unique traces')
    c={x['key']:x for x in start['cases']};require(len(c)==16,'actual source cases');sources={}
    for k,s in c.items():
        raw=s['prompt'].encode();f=literal(raw);require(sha(raw)==s['raw_sha']and f['key']==s['source_key'],'exact literal source key/no labels');sources[k]=dict(source=k,raw=s['prompt'],raw_sha=s['raw_sha'],split=s['split'],pair=s['pair'],source_key=f['key'],factors=f)
    # First freeze source-only inventory; authority separate from candidate geometry.
    rows={};seqs={};schedule=[];registrations=[]
    require(all(len(by[s])==96 for s in ('relation_write','ca3_write','relation_trace','native_pair_credit')),'all96 actual registered receipts')
    for w0,c0,t0,p0 in zip(*(by[s]for s in ('relation_write','ca3_write','relation_trace','native_pair_credit'))):
        wn,w,wh=w0;cn,z,ch=c0;tn,t,th=t0;pn,p,ph=p0;k=w['source'];row=w['row'];s=sources[k]
        require(wn<cn<tn<pn and k==z['key']==t['source']and row==z['selected']==t['row']and t['status']=='unique'and s['split']=='train'and w['raw_sha']==s['raw_sha']and w['source_key']==s['source_key'],'exact actual source/row write and unique trace')
        require(p['lesson_id']==f"wave{z['wave']}-{z['lesson']}-{k}" and p['wave']==z['wave'],'native pair credit exact lesson join')
        actual=sorted(p['actual'],key=lambda x:x['target_position']);ids=tuple(x['target_token_id']for x in actual)
        require(len(ids)==2 and ids[-1]==EOS and [x['target_position']for x in actual]==list(range(len(ids)))and all(x['prefix_ids']==list(ids[:i])for i,x in enumerate(actual))and list(ids[:-1])==z['response_content_ids']==c[k]['response_ids'],'actual sequence IDs incl real EOS / native content data flow')
        if row in seqs:require(seqs[row]==ids and rows[row]['source_key']==s['source_key'],'same row registered unique observed trace every exposure')
        seqs[row]=ids;rows[row]=dict(source_key=s['source_key'],pole=z['pole_after'],sdr=z['sdr_after'],salience=z['salience_after'],source=k,final_line=cn);schedule.append(row)
        registrations.append(dict(source=k,row=row,actual_sequence=list(ids),write_line=wn,write_sha=wh,ca3_line=cn,ca3_sha=ch,trace_line=tn,trace_sha=th,pair_credit_line=pn,pair_credit_sha=ph,status=t['status']))
    require(set(rows)==set(range(8))and len({r['source_key']for r in rows.values()})==8 and len(set(x[0]for x in seqs.values()))==8 and Counter(schedule)=={i:12 for i in rows},'eight actual unique row/first-token exposures')
    for n,p,h in by['panel']:
        k=p['key'];s=sources[k];require(p['owner_after']==trained['owner']and p['W_after']==trained['W'],'same actual acquired source checkpoint')
        ev=p['events'];cl=[e for e in ev if e['stage']=='ca3_cleanup'];aw=[e for e in p['apical']if e['stage']=='apical_provenance'];ret=[e for e in p['apical']if e['stage']=='apical_returned'];require(len(cl)==len(aw)==len(ret)==1,'exact unique actual source read')
        a=aw[0];r=ret[0];row=a['actual_returned_row'];require(row==a['witnessed_row']==r['row']==cl[0]['top_index']and r['trace_status']==a['actual_status']=='unique'and a['source_sha']==s['raw_sha']and rows[row]['source_key']==s['source_key'],'actual source qualified row/trace authority')
        require(cl[0]['pole']['sha256']==rows[row]['pole']['sha256']and torch.equal(tensor(cl[0]['pole']),tensor(rows[row]['pole'])),'actual final row pole bytes match returned native cleanup')
        s.update(row=row,pole=rows[row]['pole'],panel_line=n,panel_sha=h,actual_trace_status='unique')
    require(all('row'in s for s in sources.values()),'actual source witness every source')
    # The source candidate uses no trace fields. Full registered trace is only
    # returned in separate authority table for writer/scorer.
    return sources,rows,seqs,schedule,registrations,dict(archive=path.name,archive_sha=H.hexdigest(),actual_rows=8,actual_registrations=96,trace_tensor_dump=False,trace_authority='exact pinned native batch response_ids data flow + actual content/position/unique status receipts',runtime=start['runtime'],native_owner=trained['owner'],actual_W=trained['W'])

def build(rows,seqs,schedule):
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,max_pos=64,seed=SEED+1405)
    ro.w_ca3_attractors=torch.stack([tensor(rows[i]['pole'])for i in range(8)])
    ro.w_ca3_sdr=torch.stack([tensor(rows[i]['sdr'])for i in range(8)])
    ro.w_ca3_salience=torch.tensor([float(rows[i]['salience'])for i in range(8)],dtype=torch.float32)
    for i in range(8):require(ro.register_episode_trace(i,list(seqs[i]))=='unique' and ro.episode_trace(i)==list(seqs[i]),'actual native trace method reconstructed observed sequence')
    for i in schedule:
        for tid in seqs[i]:ro._ensure_token_col(tid)
    require(len(ro.col_to_tok)==9 and EOS in ro.col_to_tok,'small isolated actual trace vocabulary only')
    return ro

def sim(a,b):
    x=a.detach().numpy().astype(float);y=b.detach().numpy().astype(float);ax=set(np.flatnonzero(x));ay=set(np.flatnonzero(y));return dict(exact=bool(np.array_equal(x,y)),cos=float(unit(x)@unit(y)),jaccard=len(ax&ay)/max(1,len(ax|ay)),support_overlap=len(ax&ay))
def sparse_receipt(x):
    idx=torch.nonzero(x,as_tuple=False).flatten();return dict(sha=tsh(x),n=int(idx.numel()),indices=idx.tolist(),values=x[idx].tolist())
def evaluate(ro,codes,sources,seqs):
    out=[]
    for k,s in sorted(sources.items()):
        logits=ro.apical_logits(codes[k],gate=1.);require(logits is not None and logits.shape==(9,)and torch.isfinite(logits).all(),'actual isolated native score vector')
        target=seqs[s['row']][0];tc=ro.tok_to_col[target];other=logits.clone();other[tc]=-torch.inf;margin=float(logits[tc]-other.max());rank=1+int((logits>logits[tc]).sum());idx=int(logits.argmax())
        out.append(dict(source=k,split=s['split'],pair=s['pair'],row=s['row'],target=target,rank=rank,strict_correct=bool(margin>1e-10),winner=ro.col_to_tok[idx],margin=margin,actual_scores=receipt(logits)))
    metrics={}
    for split in ('train','heldout'):
        d=[r for r in out if r['split']==split];groups=defaultdict(list)
        for r in d:groups[r['pair']].append(r)
        require(all(len(v)==2 for v in groups.values()),'actual homonym source pair coverage')
        metrics[split]=dict(n=len(d),strict_correct=sum(r['strict_correct']for r in d),both_correct=sum(all(r['strict_correct']for r in p)for p in groups.values()),pair_n=len(groups),median_margin=float(np.median([r['margin']for r in d])),same_score_pairs=sum(p[0]['actual_scores']['sha256']==p[1]['actual_scores']['sha256']for p in groups.values()))
    return dict(metrics=metrics,rows=out)

def matched_mod(ro,d,target):
    n=len(ro.col_to_tok);ro.shield._ensure(ro.w_swr_dend_out,n);idx=torch.nonzero(d,as_tuple=False).flatten()
    logits=ro._sparse_logits(d,ro.w_swr_dend_out,n)*float(ro.apical_replay_gain);err=-torch.softmax(logits,dim=0);err[ro.tok_to_col[target]]+=1
    atten=ro.shield._attenuation(ro.shield.u_slow.index_select(0,idx));unit_step=float((d[idx]*atten).norm()*err.norm())*.85
    f=MATCH_DOSE/max(unit_step,1e-30);require(np.isfinite(f)and 0<f<=1,'matched actual W dose feasible');limit=float(ro.apical_replay_gain)*.85*f*float(d[idx].square().sum())*float(err.abs().max());require(limit<=.5+1e-8,'matched dose in native trust region')
    return f

def run_variant(variant,regime,sources,rows,seqs,schedule,out):
    ro=build(rows,seqs,schedule);base_hash=tsh(ro.w_dend_out);core_hash=tsh(ro.w_core_dend_out);projector=tsh(ro.w_apical_branch);cues={k:cue(s['raw'].encode(),tensor(s['pole']),variant)for k,s in sources.items()};codes={k:ro.apical_episode_code(x)for k,x in cues.items()}
    codesout={k:dict(cue=receipt(cues[k]),code=sparse_receipt(codes[k]))for k in cues};pairs=[]
    for split in ('train','heldout'):
        by=defaultdict(list)
        for k,s in sources.items():
            if s['split']==split:by[s['pair']].append(k)
        for pair,(a,b)in sorted(by.items()):pairs.append(dict(kind='homonym',split=split,pair=pair,first=a,second=b,cue_cos=float(unit(cues[a].numpy())@unit(cues[b].numpy())),code=sim(codes[a],codes[b])))
    for row in rows:
        a,b=[k for k,s in sources.items()if s['row']==row];require(sources[a]['split']!=sources[b]['split'],'one train and held paraphrase per actual row');pairs.append(dict(kind='paraphrase',row=row,first=a,second=b,cue_exact=bool(torch.equal(cues[a],cues[b])),code=sim(codes[a],codes[b])))
    lookup={s['row']:k for k,s in sources.items()if s['split']=='train'};checkpoints={'0':evaluate(ro,codes,sources,seqs)};writes=[]
    for j,row in enumerate(schedule,1):
        k=lookup[row];target=seqs[row][0];d=codes[k];f=1. if regime=='fixed'else matched_mod(ro,d,target)
        before=ro.w_swr_dend_out[:,:len(ro.col_to_tok)].clone();st=ro.imprint_apical_replay([cues[k]],[target],f_mod=f);require(st['apical_replay_updates']==1 and st['apical_replay_skipped']==0,'actual native SWR write')
        delta=ro.w_swr_dend_out[:,:len(ro.col_to_tok)]-before;dose=float(delta.norm());nrows=int(torch.count_nonzero(torch.any(delta!=0,dim=1)));require(nrows==st['apical_replay_rows']==codesout[k]['code']['n'],'actual native sparse writer rows')
        if regime=='matched':require(abs(dose-MATCH_DOSE)<=2e-6,'actual matched per-step Frobenius W dose')
        writes.append(dict(lesson=j,row=row,source=k,target=target,f_mod=f,actual_W_delta=dose,actual_rows=nrows,actual_writer=st))
        if j in (8,32,96):checkpoints[str(j)]=evaluate(ro,codes,sources,seqs)
    require(tsh(ro.w_dend_out)==base_hash and tsh(ro.w_core_dend_out)==core_hash and tsh(ro.w_apical_branch)==projector,'only isolated SWR weights updated, fixed projector')
    # Save active W only, full capacity SHA and actual shield trace.
    p=dict(variant=variant,regime=regime,projector_sha=projector,base_W_sha=base_hash,core_W_sha=core_hash,vocabulary=ro.col_to_tok,cues_codes=codesout,pairs=pairs,writes=writes,checkpoints=checkpoints,W_active=receipt(ro.w_swr_dend_out[:,:len(ro.col_to_tok)]),W_full_sha=tsh(ro.w_swr_dend_out),shield_trace=receipt(ro.shield.u_slow),dose=dict(writes=len(writes),sum=sum(w['actual_W_delta']for w in writes),min=min(w['actual_W_delta']for w in writes),max=max(w['actual_W_delta']for w in writes),step_limited=sum(w['actual_writer']['apical_replay_step_limited']for w in writes)))
    (out/f'{regime}_{variant}.json').write_text(canonical(p)+'\n');print(regime,variant,p['dose'],checkpoints['96']['metrics'],flush=True)
    return dict(variant=variant,regime=regime,dose=p['dose'],pairs=pairs,checkpoints={k:v['metrics']for k,v in checkpoints.items()},projector_sha=projector)
def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1);t=time.perf_counter()
    require(all(sha((RUNTIME/k).read_bytes())==v for k,v in PINS.items()),'exact native code pins')
    require(sha((HERE.parent/'blue_hmce_relation_gate/relation_gate.py').read_bytes())=='c675914fe215b7412ff91122a450fc3754947f72ad980624511d59cdcea497f8','actual native registration wrapper source pin')
    sources,rows,seqs,schedule,registrations,archive=extract(a.archive)
    (a.out/'authority.json').write_text(canonical(dict(archive=archive,sources=sources,rows=rows,registered_sequence_by_row=seqs,actual_schedule=schedule,registration_receipts=registrations))+'\n')
    results=[]
    for regime in ('fixed','matched'):
        for variant in VARIANTS:results.append(run_variant(variant,regime,sources,rows,seqs,schedule,a.out))
    (a.out/'summary.json').write_text(canonical(dict(source_pins=PINS,archive=archive,seed=SEED,readout_constructor=dict(d_vec=64,d_dend=8192,max_pos=64,seed=SEED+1405),angle=ANGLE,matched_dose=MATCH_DOSE,torch=torch.__version__,elapsed_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,results=results,scope='isolated actual native apical code and writer; archived row vector and derived trace authority, fresh SWR weights; no full owner/physical/free generation/knowledge'))+'\n')
if __name__=='__main__':main()
