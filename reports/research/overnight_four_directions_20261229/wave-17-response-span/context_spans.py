"""Actual hippocampal-only repeated and alternate segmentations with independent context observations.
Strict candidate filter uses only native returned IDs and positive exact-token evidence.
"""
import argparse,copy,json,collections
from pathlib import Path
import torch
from actual import train,variants,state
from control import setup,vals
from probe import clock,sha,wt,PIN
from context_live import observe
from witness import seal,validated
from literal_ledger import snapshot,row_fingerprint,source_from_key
from span_receipt import relation,boundaries,verify_positions,inspect_own_prefix,canonicalize,multiplicity
from layout import raw
from lease import make_lease,licensed_votes
from ziwago.organism.trainer_handoff import runtime_source_sha256

A=('weather outside','the archive opens');B=A[::-1];C=('daylight observation','ambient silence');D=C[::-1]
E=('unseen place','unseen weather');DUMMY='background interval'

class ContextOwners:
    def __init__(self,h,vocab,rows):
        self.vocab=vocab;resident,self.version=snapshot(h);self.owners={r['eid']:r for r in rows if r['accepted']};assert set(self.owners)==set(resident)
        self.counts=collections.Counter()
        for eid,r in self.owners.items():
            i,ep=resident[eid];src,_=source_from_key(vocab,ep[5]['key']);assert src==r['source'].encode() and row_fingerprint(ep)==r['fingerprint'] and h.check_language_owner_addresses([(i,ep,eid)])[i]
            if r['history']:
                k=validated(r['history'],r['onset'],vocab);assert k is not None;self.counts[(r['source'],k)]+=1
    def admit(self,h,source,history,onset,candidates):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale_namespace'
        if version!=self.version:return None,'stale_namespace'
        hist=validated(history,onset,self.vocab)
        if hist is None:return None,'invalid_observation'
        count=self.counts[(source,hist)]
        if count!=1:return None,'unknown' if count==0 else 'ambiguous'
        found=[]
        for eid in dict.fromkeys(candidates):
            if eid not in self.owners:continue
            r=self.owners[eid]
            if not r['history'] or r['source']!=source or validated(r['history'],r['onset'],self.vocab)!=hist:continue
            i,ep=resident[eid]
            if row_fingerprint(ep)!=r['fingerprint'] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_owner'
            found.append(eid)
        return (found[0],'admitted') if len(found)==1 else (None,'not_returned')

def query(o,c,hf,ledger,source,hist,targets,teacher,guard):
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;eos=c.eos_token_id;start=clock(c);weights=wt(h);wp=sha(l.w_projector);s0=int(l.total_updates)
    old_e=c.life.hippo.language_evidence;old_dist=c._language_token_distribution;old_p=c._prepare_language_query;rows=[];evs=[];obs=[];phase=dict(onset=None,lease=None,first_admission=None)
    def prep(*args,**kw):
        phase['onset']=clock(c)+1;assert validated(obs,phase['onset'],v)==tuple(hist);return old_p(*args,**kw)
    def evid(out,q,prefix,**kw):
        if not kw.get('return_diagnostics'):return old_e(out,q,prefix,**kw)
        raw_e=old_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True));vv,status,d=raw_e
        if not prefix:
            own,reason=ledger.admit(h,source,obs,phase['onset'],d['recalled_episode_ids'])
            phase['first_admission']=[own,reason];phase['lease']=make_lease(h,own,ledger.version,ledger.owners[own]['fingerprint']) if own is not None else None
        own=phase['first_admission'][0] if phase['first_admission'] else None
        cert=inspect_own_prefix(h,v,own,ledger.owners[own]['fingerprint'],list(prefix),eos,ledger.owners[own]['rows']) if own is not None else dict(status='no_admitted_owner')
        licensed=licensed_votes(h,phase['lease'],list(prefix),*raw_e) if cert.get('status')=='exact_native_prefix' else ({},'unlicensed_literal_position',dict(d,status='unlicensed_literal_position',episode_comparisons=[],recalled_episode_ids=[],recall_scores=[],positive_vote_count=0,vote_owner_episode_ids={},vote_winning_episode_ids={}))
        chosen=licensed if guard else raw_e
        for token,value in licensed[0].items():assert token in vv and value<=vv[token]+1e-8
        evs.append(dict(tick=clock(c),prefix=list(prefix),state=state(c),raw_status=status,raw_votes=vv,raw_diag=d,admission=phase['first_admission'],certificate=cert,licensed_status=licensed[1],licensed_votes=licensed[0],used_votes=chosen[0],used_diag=chosen[2]))
        return chosen
    def dist(q,prefix,pos,*args,**kw):
        b=clock(c);n=len(evs);r=old_dist(q,prefix,pos,*args,**kw);ids,lg,out,_=r
        assert len(evs)==n+1 and len(ids)==50257 and torch.equal((l.decoder_input(l.last_features).to(l.w_projector)@l.w_projector).to(lg),lg)
        target=targets[pos] if pos<len(targets) else None
        rows.append(dict(pos=pos,prefix=list(prefix),offset=len(raw(v,prefix)),before=b,after=clock(c),target=target,target_rank=(1+int((lg>lg[ids.index(target)]).sum())) if target is not None else None,argmax=int(ids[int(lg.argmax())]),logit_sha=sha(lg),mesh_input=sha(out.presented_input),evidence=evs[-1],vocab_size=len(ids)))
        return r
    with c.evaluation_context():
        pad=(4-int(c.life.hippo.theta._token_index%8)-len(hist))%8
        for _ in range(pad):observe(c,hf,DUMMY)
        obs=[seal(observe(c,hf,t)) for t in hist];c.life.hippo.language_evidence=evid;c._language_token_distribution=dist;c._prepare_language_query=prep
        try:
            if teacher:
                c.moe_cortex.release_fast_spike_adaptation();q,poles,_=c._prepare_language_query(source,c.compute_stimulus_vec64(c.encode_text(source)),fast=True,query_preparation_mode='consistent');q=c._decoder_query(q,poles);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.)
                for pos,t in enumerate(targets):c._language_token_distribution(q,targets[:pos],pos)
                r={}
            else:r=o.generate_response(source,max_tokens=len(targets)+2,query_preparation_mode='consistent')
            end=clock(c)
        finally:c.life.hippo.language_evidence=old_e;c._language_token_distribution=old_dist;c._prepare_language_query=old_p
    assert clock(c)==start and wt(h)==weights and wp==sha(l.w_projector) and int(l.total_updates)==s0
    ids=r.get('selected_decoder_decision_token_ids',[]);has_eos=bool(ids and ids[-1]==eos and eos not in ids[:-1]);produced=raw(v,ids[:-1] if has_eos else ids);expected=raw(v,targets[:-1])
    return dict(source=source,history=list(hist),targets=targets,observations=obs,onset=phase['onset'],first_admission=phase['first_admission'],teacher=teacher,guard=guard,rows=rows,decisions=ids,bytes_hex=produced.hex(),expected_hex=expected.hex(),literal_equal=not teacher and produced==expected,observed_eos=has_eos,complete=not teacher and produced==expected and has_eos,finish=r.get('generation_finish_reason'),ticks=end-start)

def run(a,seed):
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;eos=c.eos_token_id;hf=copy.deepcopy(h)
    boot=train(o,c,'emit neutral anchor',c.encode_text('ready'),'bootstrap',1)
    s=variants(c,' abc' if seed==190 else ' notebook',3 if seed==190 else 5);source='resolve same literal';amb='resolve ambiguous literal';other='other owner same literal'
    # Same source, distinct context, same literal bytes, distinct native token path.
    # Same context two paths must remain ambiguous. Exact duplicate new context refused by native dedupe.
    plan=[(source,A,s['ref']),(source,B,s['alt']),(source,C,s['ref']),(amb,A,s['ref']),(amb,A,s['alt']),(other,B,s['canonical']),(other,D,s['canonical'])]
    trained=[boot];w0=sha(l.w_projector);s0=int(l.total_updates)
    for i,(src,hist,t) in enumerate(plan):
        x=train(o,c,src,t,'context-span-'+str(i),2+i,'hippocampus',hist,hf);trained.append(x);print('context train',seed,i,x['eid'],x['accepted'],x['after'],flush=True)
    assert w0==sha(l.w_projector) and s0==int(l.total_updates)
    led=ContextOwners(h,v,trained);mult=multiplicity(trained);assert mult[(source,s['bytes_hex'])]==2 and mult[(amb,s['bytes_hex'])]==2
    c.learning_enabled=False;c.life.learning_enabled=False;l.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    tests=[(source,A,s['ref'],True,'own_ref'),(source,A,s['alt'],True,'alternate_under_ref'),(source,B,s['alt'],True,'own_alt'),(source,B,s['ref'],True,'alternate_under_alt'),(amb,A,s['ref'],True,'same_bytes_ambiguous'),(source,C,s['ref'],True,'deduped_new_context'),(source,E,s['ref'],True,'unseen_context'),(other,B,s['canonical'],True,'other_owner'),(source,A,s['ref'],False,'free_ref'),(source,B,s['alt'],False,'free_alt'),(amb,A,s['ref'],False,'free_ambiguous'),(source,E,s['ref'],False,'free_unknown')]
    queries=[]
    for i,(src,hist,t,teach,kind) in enumerate(tests):
        for guard in (False,True):
            z=query(o,c,hf,led,src,hist,[*t,eos],teach,guard);z.update(i=i,kind=kind);queries.append(z)
        assert queries[-1]['observations']==queries[-2]['observations'] and queries[-1]['onset']==queries[-2]['onset']
        print('context query',seed,kind,queries[-1]['first_admission'],[x['evidence']['licensed_status'] for x in queries[-1]['rows']],flush=True)
    # Offline certificate classification tied to actual native rows/physical clocks. Candidate set never grants an unseen context.
    receipts=[]
    for x in trained[1:]:
        if not x['accepted']:continue
        for arm in ('ref','alt','canonical','byte'):
            ts=s[arm]
            for k in range(len(ts)+1):
                p=ts[:k];r=inspect_own_prefix(h,v,x['eid'],x['fingerprint'],p,eos,x['rows']);receipts.append(dict(owner=x['eid'],source=x['source'],arm=arm,prefix=p,classification=r))
    # One deterministic native real-prefix receipt with non-terminated strict string and wrong bytes.
    separate=[dict(targets=[*s['ref'],eos],prefix=s['alt'],relation=relation(v,[*s['ref'],eos],s['alt'],eos)),dict(targets=[*s['ref'],eos],prefix=[eos],relation=relation(v,[*s['ref'],eos],[eos],eos))]
    return dict(seed=seed,spec=s,train=trained,queries=queries,positions=receipts,multiplicity=[dict(source=k[0],bytes=k[1],owners=n) for k,n in mult.items()],controls=separate,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in queries),verified_owners=sum(x['accepted'] for x in trained),sll=int(l.total_updates),public_calls=sum(not x['teacher'] for x in queries),teacher_calls=sum(x['teacher'] for x in queries),projector_before=w0,projector_after=sha(l.w_projector))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed);(a.dir/f'contexts_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
