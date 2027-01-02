"""Matched real native trainer and teacher/free output on exact byte paths."""
import argparse,copy,json,math
from pathlib import Path
import torch
from control import setup,vals
from control_fit import warm
from layout import raw,exact
from span_receipt import boundaries,verify_positions,joint_boundaries,relation,role_boundaries,canonicalize,inspect_own_prefix,multiplicity
from literal_ledger import row_fingerprint,snapshot
from probe import clock,sha,wt,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from position import centered_cos
from witness import validated,seal
from context_live import observe
from sequence import free_sequence

FIXTURE={187:[('emit first literal',' abc',3),('emit second literal',' notebook',5),('emit third literal',' café',4)],188:[('repeat symbolic string',' friendship',7),('repeat compound object',' notebook',5),('repeat accent phrase',' café',5)],189:[('record alphabet string',' abc',3),('record friendship',' friendship',8),('record unicode label',' 世界',3)]}

def variants(c,text,cut):
    v=c._id_to_token_raw;b=text.encode();inv={raw(v,[i]):i for i in v if i!=c.eos_token_id}
    can=exact(text);splits=[(n,[inv[b[:n]],inv[b[n:]]]) for n in range(1,len(b)) if b[:n] in inv and b[n:] in inv]
    # Prefer different boundary and same token count when possible. For UTF8 use byte fallback when no alternative.
    shifted=[x for n,x in splits if x!=can and n!=cut and (len(can)!=2 or n!=len(raw(v,can[:1])))]
    alt=shifted[-1] if shifted else [inv[bytes([x])] for x in b]
    atcut=[x for n,x in splits if n==cut]
    ref=atcut[0] if atcut and atcut[0]!=alt else can
    if ref==alt:alt=[inv[bytes([x])] for x in b]
    assert ref!=alt and raw(v,ref)==raw(v,alt)==b
    return dict(ref=ref,alt=alt,canonical=can,byte=[inv[bytes([x])] for x in b],cut=cut,bytes_hex=b.hex(),text=text)

def state(c):
    p=c.life._last_hippo;h=c.life.hippo.episodic;l=c.spiking_language_loop
    q=p.hippo
    return dict(tick=clock(c),ec=sha(q.ec),dg=sha(q.dg),ca3=sha(q.ca3),context=sha(h._context_ema),prediction=vals(p.predicted_next) if p.predicted_next is not None else None,prediction_sha=sha(p.predicted_next) if p.predicted_next is not None else None,chem=[float(c.life.modulator_bundle(c)[t]) for t in ('ach','ne','da')],projector=sha(l.w_projector))

def train(o,c,source,targets,pair_id,wave,scope='joint',history=(),hf=None):
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;eos=c.eos_token_id;start=clock(c);s0=int(l.total_updates);n0=len(h.episodes);w0=sha(l.w_projector)
    observed=[seal(observe(c,hf,txt)) for txt in history] if history else [];onset=clock(c)+1
    if observed:assert validated(observed,onset,v)==list(history) or tuple(validated(observed,onset,v))==tuple(history)
    op=c._prepare_language_query;ov=c._episodic_language_votes;orr=c.life.record_credit;pre=[];post=[];prep=[]
    def p(*args,**kw):
        r=op(*args,**kw);prep.append(state(c));return r
    def votes(q,prefix):
        s=state(c);r=ov(q,prefix);pre.append(dict(before=clock(c),prefix=list(prefix),state=s,query_sha=sha(q),memory_status=r[1],memory_votes=len(r[0])));return r
    def record(core,cue,co,loss,*args,**kw):
        rec=copy.deepcopy(kw['learning_receipt']);r=orr(core,cue,co,loss,*args,**kw)
        post.append(dict(after=clock(c),receipt=rec,terminal=bool(kw.get('store_hippocampus')),accepted=bool(r),cue=sha(cue),after_state=state(c)));return r
    c._prepare_language_query=p;c._episodic_language_votes=votes;c.life.record_credit=record
    pair=TokenizedDialogPair(pair_id,c.encode_text(source),list(targets));targets=[*targets,eos]
    try:r=o.train_wave_with_neuromodulator_reward([pair],wave,training_modules=scope,query_preparation_mode='consistent')
    finally:c._prepare_language_query=op;c._episodic_language_votes=ov;c.life.record_credit=orr
    st=r['pair_training_statuses'][0];assert len(pre)==len(post)==len(targets) and len(prep)==1
    assert [x['receipt'] for x in post]==st['token_credit_receipts']
    rows=[dict(x,**y) for x,y in zip(pre,post)];cert=verify_positions(v,targets,eos,rows)
    added=len(h.episodes)-n0;assert added==st['module_updates']['hippocampus']==int(post[-1]['accepted'])
    key=':'.join(map(str,[*pair.stimulus_ids,-1,*targets]));matches=[(i,e) for i,e in enumerate(h.episodes) if e[5]['key']==key];assert len(matches)==1
    i,ep=matches[0];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(i,ep,eid)])[i]
    if added:assert [sha(x) for x in (*ep[:3],ep[5]['query_context'])]==[prep[0][m] for m in ('ec','dg','ca3','context')]
    if scope=='hippocampus':assert s0==int(l.total_updates) and w0==sha(l.w_projector)
    return dict(source=source,targets=targets,bytes_hex=raw(v,targets[:-1]).hex(),eid=eid,fingerprint=row_fingerprint(ep),key=key,accepted=bool(added),before=start,after=clock(c),onset=onset,history=observed,prep=prep[0],rows=rows,cert=cert,sll=int(l.total_updates)-s0,projector_before=w0,projector_after=sha(l.w_projector),scope=scope,status=st['training_status'])

def probe(o,c,source,targets,history=(),teacher=True,owner=None,max_tokens=None,verify_trace=False):
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;eos=c.eos_token_id;begin=clock(c);weights=wt(h);wp=sha(l.w_projector);s0=int(l.total_updates);rows=[];evidence=[];native_e=c.life.hippo.language_evidence;native_d=c._language_token_distribution
    def ev(out,q,prefix,**kw):
        if kw.get('return_diagnostics'):
            r=native_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True));vv,status,d=r
            evidence.append(dict(tick=clock(c),prefix=list(prefix),state=state(c),votes={str(t):x for t,x in vv.items()},status=status,diagnostics=d));return r
        return native_e(out,q,prefix,**kw)
    def dist(q,prefix,pos,*args,**kw):
        b=clock(c);n=len(evidence);r=native_d(q,prefix,pos,*args,**kw);ids,lg,out,_=r
        assert len(ids)==50257 and torch.equal((l.decoder_input(l.last_features).to(l.w_projector)@l.w_projector).to(lg),lg)
        assert len(evidence)==n+1;target=targets[pos] if pos<len(targets) else None
        rank=1+int((lg>lg[ids.index(target)]).sum()) if target is not None else None
        rows.append(dict(before=b,after=clock(c),prefix=list(prefix),offset=len(raw(v,prefix)),pos=pos,target=target,rank=rank,logit_sha=sha(lg),argmax=int(ids[int(lg.argmax())]),input=sha(out.presented_input),features=vals(l.last_features),features_sha=sha(l.last_features),state=state(c),evidence=evidence[-1],fresh=bool(l.last_spike_nonzero),vocab_size=len(ids)))
        return r
    with c.evaluation_context():
        warm(c,history);c.life.hippo.language_evidence=ev;c._language_token_distribution=dist
        try:
            if teacher:
                c.moe_cortex.release_fast_spike_adaptation();q,poles,_=c._prepare_language_query(source,c.compute_stimulus_vec64(c.encode_text(source)),fast=True,query_preparation_mode='consistent');q=c._decoder_query(q,poles);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.)
                for pos,t in enumerate(targets):c._language_token_distribution(q,targets[:pos],pos)
                r={}
            else:r=o.generate_response(source,max_tokens=max_tokens or max(2,len(targets)+2),query_preparation_mode='consistent')
            end=clock(c)
        finally:c.life.hippo.language_evidence=native_e;c._language_token_distribution=native_d
    assert clock(c)==begin and weights==wt(h) and wp==sha(l.w_projector) and int(l.total_updates)==s0
    ids=r.get('selected_decoder_decision_token_ids',[]);has_eos=bool(ids and ids[-1]==eos and eos not in ids[:-1]);content=ids[:-1] if has_eos else ids
    produced=raw(v,content) if eos not in content else b'';expected=raw(v,targets[:-1])
    result=dict(source=source,targets=targets,teacher=teacher,history=list(history),owner=owner,rows=rows,decisions=ids,bytes_hex=produced.hex(),expected_hex=expected.hex(),literal_equal=bool(not teacher and produced==expected),observed_eos=has_eos,complete=bool(not teacher and produced==expected and has_eos),exact_ids=ids==targets,finish=r.get('generation_finish_reason'),ticks=end-begin,begin=begin,end=end)
    if verify_trace and not teacher:
        from span_receipt import completion_receipt
        result['verified_completion']=completion_receipt(v,expected,r,eos,end-begin,max_tokens or max(2,len(targets)+2))
        assert result['verified_completion']['complete']==result['complete']
    return result

def compare(c,a,b,cut):
    v=c._id_to_token_raw;es=c.eos_token_id
    js=joint_boundaries(v,a['targets'],b['targets'],es);joint=[]
    for off,i,j in js:
        x,y=a['rows'][i],b['rows'][j];s=x['evidence']['state'];t=y['evidence']['state']
        joint.append(dict(offset=off,a_pos=i,b_pos=j,a_tick=x['before'],b_tick=y['before'],clock_equal=x['before']==y['before'],input_equal=x['input']==y['input'],state_equal={k:s[k]==t[k] for k in ('ec','dg','ca3','context','prediction_sha')},prediction_cos=centered_cos(s['prediction'],t['prediction']),feature_cos=centered_cos(x['features'],y['features']),logits_equal=x['logit_sha']==y['logit_sha'],a_rank=x['rank'],b_rank=y['rank']))
    aa=boundaries(v,a['targets'],es);bb=boundaries(v,b['targets'],es)
    return dict(common=joint,role_a=role_boundaries(aa,cut),role_b=role_boundaries(bb,cut),a_boundaries=[q['start'] for q in aa],b_boundaries=[q['start'] for q in bb])

def run(a,seed,arm):
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;eos=c.eos_token_id
    bootstrap=train(o,c,'emit neutral anchor',c.encode_text('ready'),'bootstrap',1)
    specs=[dict(source=s,**variants(c,t,cut)) for s,t,cut in FIXTURE[seed]]
    checkpoint=dict(clock=clock(c),projector=sha(l.w_projector),boot=bootstrap['fingerprint'],physical=state(c))
    rows=[bootstrap];observed=[];fre=[];comparisons=[];canonical=[]
    for w in range(2,a.waves+2):
        for k in ((0,1,2) if w%2==0 else (2,1,0)):
            s=specs[k];ts=s[arm] if arm!='canonicalized_alt' else canonicalize(v,s['alt'],eos)
            if arm=='canonicalized_alt':assert ts==s['canonical']
            tr=train(o,c,s['source'],ts,'wave17-'+str(k),w);rows.append(tr)
        print('trained',seed,arm,w,clock(c),flush=True)
    for i,s in enumerate(specs):
        for history in ((),('outside weather',)):
            x=probe(o,c,s['source'],s['ref']+[eos],history,True);y=probe(o,c,s['source'],s['alt']+[eos],history,True)
            assert x['begin']==y['begin'];observed.extend([x,y]);comparisons.append(dict(i=i,history=list(history),**compare(c,x,y,s['cut'])))
            chosen=s[arm] if arm!='canonicalized_alt' else s['canonical']
            z=probe(o,c,s['source'],chosen+[eos],history,False);fre.append(z)
        canonical.append(dict(i=i,ref=canonicalize(v,s['ref'],eos),alt=canonicalize(v,s['alt'],eos),byte=canonicalize(v,s['byte'],eos)))
    return dict(seed=seed,arm=arm,checkpoint=checkpoint,specs=specs,train=rows,teacher=observed,free=fre,comparisons=comparisons,canonicalization=canonical,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in observed+fre),sll=int(l.total_updates),verified_owners=sum(x['accepted'] for x in rows),public_calls=len(fre),teacher_calls=len(observed)),o,c

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=['ref','alt','canonical','canonicalized_alt'],required=True);p.add_argument('--waves',type=int,default=5);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    result,_,_=run(a,a.seed,a.arm);(a.dir/f'actual_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=result),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
