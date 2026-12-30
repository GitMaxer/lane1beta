"""P100 actual P89 receipt replay: source-only scope parsing and native writer/cleanup.

Uses exact original captured tensors in private donor package. Only summary
counts, hashes, small scalar results are emitted; no raw tensor, answer, prompt
or owner checkpoint is distributed.
"""
import base64,collections,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
from scope_completion import Bank,OrderedCompletion,FIELDS,observed_scope
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
PIN_RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
PIN={
'teacher_A.json':'6ce4625f98393111e14d38a5ab22facdb0bb85c305823cd3d7abe60bd433b6ef',
'free.json':'cecfe1e8b4de101d92b5ed7dbd10551fa6e2317b09099ca15a8319fef2966e36',
'train.jsonl.gz':'891fec4cab6b1881a1552a62fc73fd8977f91d083ae6c41c1700562de8333f1a',
'postA.native.jsonl.gz':'29b6869c287dd13e626d4390ce0457c77f7cadfec7b80c24f554cf17e0ba6d61',
'initial.pt':'3497e15e40b699cc4fa428353766ef90aad941ad4ca3044dc7ea5e8276455dd6',
'postA.pt':'afd7823d3cb9473ab09f3819a659b7c43c0453b8164feff82b3b19bbe92242fc'}
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(x,msg):
    if not x:raise RuntimeError(msg)
def tensor(d,shape=None):
    raw=base64.b64decode(d['b64'],validate=True);need(d['dtype']=='float32' and sha(raw)==d['sha256'],'actual tensor pin')
    x=torch.from_numpy(np.frombuffer(raw,dtype=np.float32).reshape(d['shape']).copy());need(torch.isfinite(x).all() and (shape is None or tuple(x.shape)==shape),'tensor shape')
    return x
def ledger(p):
    with gzip.open(p,'rt')as f:return [json.loads(l)for l in f]
def state(path):
    payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    return payload['state']['core']['dendritic_plateau_readout']['attributes'],payload['state']['core']['dialogue_state']['attributes']['recent_pole_vectors'],payload['meta']
def bank(src):
    from types import SimpleNamespace
    return Bank(SimpleNamespace(**{k:src[k] for k in FIELDS}))
def make(root):
    root=Path(root);need(runtime_source_sha256()==PIN_RUNTIME,'runtime pin')
    for f,h in PIN.items():need(fsha(root/f)==h,'exact donor '+f)
    teacher=json.load(open(root/'teacher_A.json'));owner=teacher['owner'];source_rows={r['occurrence']:r['prompt']for r in teacher['rows']}
    writes=[r for r in ledger(root/'train.jsonl.gz')if r['stage']=='ca3_write']
    need(len(writes)==36 and len(source_rows)==12,'observed source training panel')
    initial,_,imeta=state(root/'initial.pt');post,recent,pmeta=state(root/'postA.pt');need(not recent,'postA actual empty recent state')
    sb=bank(initial);oldbank=bank(post)
    cand=OrderedCompletion(owner,sb);source_only=OrderedCompletion(owner,sb,source_only=True)
    counts=collections.Counter();wave1={};repeat=0;rows=[]
    for r in writes:
        q=tensor(r['q'],(64,));s=r['stimulus_ids'];t=r['response_content_ids'];g=r['gain'];prompt=source_rows[r['key']]
        need(data_sha256(sb.w_ca3_attractors)==r['bank_before'],'stock prewrite exact')
        row=ReadoutBanks._imprint_ca3_pole(sb,q,s,t,g)
        need(row==r['selected'] and len(sb.w_ca3_attractors)==r['n_after'] and data_sha256(sb.w_ca3_attractors)==r['bank_after'],'stock native row/pole replay')
        need(torch.equal(sb.w_ca3_attractors[row],tensor(r['pole_after'],(64,)))and torch.equal(sb.w_ca3_sdr[row],tensor(r['sdr_after'],(2048,)))and float(sb.w_ca3_salience[row])==r['salience_after'],'stock row final')
        counts['native_stock_write_exact']+=1
        receipt=str(r['wave'])+':'+r['key']
        d=cand.observe(prompt,receipt,q,s,t,g);ds=source_only.observe(prompt,receipt,q,s,t,g)
        need((d.row,d.status)==(ds.row,ds.status),'source-only geometry must be same')
        counts['scoped_'+d.status]+=1
        if d.status!='REFUSE':
            pin=cand.bank.digest()
            dup=cand.observe(prompt,receipt,q,s,t,g)
            need(dup.status=='DUPLICATE' and dup.row==d.row and pin==cand.bank.digest(),'exact duplicate idempotent')
            repeat+=1
        if r['wave']==1:
            key=observed_scope(owner,prompt);wave1[key]=(q.clone(),d.row,r['selected'])
        rows.append(dict(wave=r['wave'],scope_role=observed_scope(owner,prompt).role,stock=r['selected'],candidate=d.row,status=d.status))
    need(all(torch.equal(getattr(sb,k),getattr(oldbank,k)) for k in FIELDS),'all stock bank fields byte exact postA')
    counts['all_stock_postA_fields_exact']=4
    counts['duplicate_replay_no_mutation']=repeat
    pairs=[]
    for k,(q,a,st) in wave1.items():
        rev=type(k)(k.owner,k.right,k.action,k.relation,k.left,k.role)
        if rev in wave1 and k.left<k.right:
            qr,ar,str_=wave1[rev];pairs.append(dict(source_pair_sha=sha(repr(k).encode()),role=k.role,cosine=float(q@qr),stock_same=st==str_,scoped_distinct=a!=ar,
                retained_q_exact=torch.equal(cand.bank.w_ca3_attractors[a],q)and torch.equal(cand.bank.w_ca3_attractors[ar],qr)))
    need(len(pairs)==6,'six observed reverse role pairs')
    return teacher,oldbank,cand,source_only,counts,pairs,rows
def audit(root):
    teacher,stock,cand,source_only,counts,pairs,writes=make(root)
    root=Path(root)
    cases=json.load(open(root/'free.json'))['rows'];raw=ledger(root/'postA.native.jsonl.gz')
    records={r['case']:r for r in raw if r['stage']=='native_free'}
    need(len(records)==len(cases)==75,'actual 75 free panel')
    results=[];before=stock.digest();cpin=cand.bank.digest();sourcepin=source_only.bank.digest()
    for r in cases:
        row=records[r['case']];source=row['actual'];need(all(x==r['prompt_ids']for x in source['actual_prompt_encodings']),'consumed BPE exact')
        clean=[x for x in source['physical_source_events']if x['stage']=='ca3_cleanup']
        key=observed_scope(cand.owner,r['prompt']);known=key in cand.map
        scalars=[];stored=[];source_stored=[];native_first=None
        for e in clean:
            q=tensor(e['q'],(64,));sdr=tensor(e['sdr'],(2048,))if e['sdr']is not None else None
            pole,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(stock,q,sdr)
            exact=(torch.equal(pole,tensor(e['pole'],(64,))) and stock.last_top_pole_idx==e['top_index'] and
                stock.last_top_pole_resonance==e['resonance'] and stock.last_ca3_no_match==e['no_match'] and len(poles)==len(e['candidates']) and all(
                    sc==x['score'] and torch.equal(p,tensor(x['vector'],(64,)))for (sc,p),x in zip(poles,e['candidates'])))
            need(exact,'stock actual cleanup byte-exact')
            counts['native_cleanup_exact']+=1
            d=cand.cleanup(r['prompt'],q,sdr)
            sd=source_only.cleanup(r['prompt'],q,sdr)
            # Fresh actual q passed into untouched native scorer. No synthetic
            # q, no threshold change, no reference to response or target.
            if native_first is None:native_first=e['top_index']
            if d.status=='CANDIDATE' and d.score>=.25:stored.append(d.vector)
            if sd.status=='CANDIDATE' and sd.score>=.25:source_stored.append(sd.vector)
            if not known:
                need(d.status=='REFUSE' and sd.status=='REFUSE','unobserved/no parsed scope refuses')
                counts['unobserved_candidate_cleanup_refused']+=1
            counts['scoped_cleanup_candidate']+=d.status=='CANDIDATE'
            counts['scoped_cleanup_at_least_native_clause_threshold']+=d.status=='CANDIDATE'and d.score>=.25
            counts['source_only_cleanup_at_least_native_clause_threshold']+=sd.status=='CANDIDATE'and sd.score>=.25
            scalars.append(dict(native=e['top_index'],native_score=e['resonance'],scoped=d.row,score=d.score,source_only=sd.row,source_only_score=sd.score))
        counts['known_prompt_scope'if known else 'unknown_prompt_scope']+=1
        if stored:
            need(all(torch.equal(p,stored[0])for p in stored),'single eligible distinct source address')
            native_row,res=ReadoutMath.resolve_episode_pole(cand.bank,stored[0])
            counts['scoped_single_pole_native_985_same_row']+=native_row==cand.map[key]
            counts['known_with_native_clause_candidate']+=1
        else:native_row,res=None,None
        if source_stored:counts['known_with_source_only_clause_candidate']+=1
        prep=next(x for x in source['physical_source_events']if x['stage']=='preparation')
        counts['actual_multi_pole_known'if known else 'actual_multi_pole_unknown']+=int(len(prep['poles'])>1)
        if len(prep['poles'])>1 and stored:counts['known_multi_pole_scope_could_select_single']+=1
        if known:
            # wrong caller owner and claimed scope cannot authorize even exact q
            e=clean[0];q=tensor(e['q']);sd=tensor(e['sdr'])
            reverse=type(key)(key.owner,key.right,key.action,key.relation,key.left,key.role)
            if reverse!=key:
                need(cand.cleanup(r['prompt'],q,sd,claimed_scope=reverse).status=='REFUSE','wrong direction claim')
                counts['wrong_order_claim_refused']+=1
            need(cand.cleanup(r['prompt'],q,sd,owner='different-owner').status=='REFUSE','wrong owner claim')
            counts['wrong_owner_refused']+=1
        results.append(dict(case_hash=sha(r['case'].encode()),known=known,scope_role=key.role if key else None,actual_poles=len(prep['poles']),source_candidate=bool(stored),source_only_candidate=bool(source_stored),scoped_native_985_row=native_row,scoped_native_985_resonance=res,cleanups=scalars))
    need(stock.digest()==before and cand.bank.digest()==cpin and source_only.bank.digest()==sourcepin,'all component reads nonmutating')
    return dict(status='CANDIDATE_ONLY_NO_NATIVE_SCOPE_AUTHORITY',runtime=PIN_RUNTIME,pins=PIN,stock_rows=len(stock.w_ca3_attractors),scoped_rows=len(cand.map),source_only_rows=len(source_only.map),counts=dict(counts),pairs=pairs,writes=writes,results=results,bank_sha=cpin,source_only_bank_sha=sourcepin)
if __name__=='__main__':
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);result=audit(root)
    out.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('results','writes','pairs','pins')},flush=True)
