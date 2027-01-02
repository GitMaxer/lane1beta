"""Existing native LocalProjector on real unambiguous control observations only."""
import copy,json
from types import SimpleNamespace
import torch
from ziwago.cognition.language.local_projector import LocalProjector
from probe import clock,sha,wt
from control import WORDS,PROMPTS,vals
def warm(c,texts):
    for text in texts:
        q=c.compute_stimulus_vec64(c.encode_text(text))
        c.life.present_fast(c,q,concepts=c._language_concept_labels(c.encode_text(text)),hippocampal_learning_override=False)
def teacher(o,c,prompt,target,history):
    life=c.life;h=life.hippo.episodic;loop=c.spiking_language_loop;before=clock(c);weights=wt(h);s0=int(loop.total_updates);rows=[]
    with c.evaluation_context():
        warm(c,history)
        q,poles,_=c._prepare_language_query(prompt,c.compute_stimulus_vec64(c.encode_text(prompt)),fast=True,query_preparation_mode='consistent')
        q=c._decoder_query(q,poles);ids=c.encode_text(target);assert len(ids)==1
        for pos,y in enumerate([ids[0],c.eos_token_id]):
            ts,logits,out,l5=c._language_token_distribution(q,ids[:pos],pos)
            f=loop.last_features.detach().clone();read=loop.decoder_input(f)
            assert torch.equal((read.to(loop.w_projector)@loop.w_projector).to(logits),logits)
            rows.append(dict(pos=pos,target=y,vocab_size=len(ts),logit_sha=sha(logits),target_score=float(logits[ts.index(y)]),target_rank=1+int((logits>logits[ts.index(y)]).sum()),feature=vals(f),read=vals(read),input=sha(out.presented_input),
                             fresh=bool(loop.last_spike_nonzero),spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count),tick=clock(c)))
        after=clock(c)
    assert clock(c)==before and wt(h)==weights and int(loop.total_updates)==s0
    return dict(prompt=prompt,history=history,ticks=after-before,rows=rows)
def free(o,c,prompt,target,history):
    h=c.life.hippo.episodic;loop=c.spiking_language_loop;before=clock(c);weights=wt(h);s0=int(loop.total_updates);rows=[];old=c._language_token_distribution
    def dist(q,prefix,pos,*args,**kw):
        r=old(q,prefix,pos,*args,**kw);ids,lg,out,_=r
        track=[*c.encode_text(target),c.eos_token_id];ix=[ids.index(t) for t in track];top=torch.topk(lg,min(10,len(ids)))
        rows.append(dict(pos=pos,ids=track,logits=vals(lg[ix]),vocab_size=len(ids),logit_sha=sha(lg),top=[(int(ids[i]),float(v)) for i,v in zip(top.indices,top.values)],ranks=[1+int((lg>lg[i]).sum()) for i in ix],
                         features=vals(loop.last_features),input=sha(out.presented_input),spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count)))
        return r
    with c.evaluation_context():
        warm(c,history);c._language_token_distribution=dist
        try:r=o.generate_response(prompt,max_tokens=2,query_preparation_mode='consistent');after=clock(c)
        finally:c._language_token_distribution=old
    assert clock(c)==before and wt(h)==weights and int(loop.total_updates)==s0
    expect=[*c.encode_text(target),c.eos_token_id];decision=r.get('selected_decoder_decision_token_ids',[])
    return dict(prompt=prompt,history=history,expect=expect,decision=decision,correct=decision==expect,ticks=after-before,rows=rows,finish=r.get('generation_finish_reason'))
def fit(o,c,seed):
    loop=c.spiking_language_loop;assert getattr(loop,'decoder_axis',None) is None
    ids=tuple([c.encode_text(w)[0] for w in WORDS[seed]]+[c.eos_token_id]);cols=[loop.token_to_col[t] for t in ids];old=loop.w_projector.detach().clone();w0=sha(old)
    histories=[[],['neutral observation'],['neutral observation']*2,['ambient background']*3,['neutral reference','ordinary daylight'],['ambient background','neutral reference','ordinary daylight','unrelated notice']]
    if seed==178:histories+= [['ordinary background'],['background silence']*2,['ambient reference','weather observation','daylight'],['unrelated thought']*4,['morning observation','quiet room','neutral passage','ordinary fact','ambient report'],['general notice','unrelated archive']]
    probes=[[],['outside weather'],['unrelated note','ambient silence','quiet background']]
    train=[teacher(o,c,PROMPTS[seed][i],WORDS[seed][i],h) for i in (0,1) for h in histories]
    train_rows=[r for t in train for r in t['rows']]
    features=torch.tensor([r['feature'] for r in train_rows]);ys=torch.tensor([r['target'] for r in train_rows],dtype=torch.long);fresh=torch.tensor([r['fresh'] for r in train_rows],dtype=torch.bool)
    pre=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],h) for h in probes for i in (0,1)]
    acc=LocalProjector(loop.d_features,ids,ridge=.1);n=acc.observe_batch(features,ys,fresh)
    supported=bool((acc.counts>0).all());report=dict(support=acc.counts.tolist(),observed=n,ids=ids,old_hash=w0,train=train,before=pre)
    if supported:
        mini=SimpleNamespace(token_ids=list(ids),d_features=loop.d_features,w_projector=old[:,cols].clone());acc.commit(mini);fitted=mini.w_projector.detach().clone();loop.w_projector[:,cols]=fitted
        mask=torch.ones(loop.w_projector.shape[1],dtype=torch.bool);mask[cols]=False;assert torch.equal(loop.w_projector[:,mask],old[:,mask])
        observed_logits=features@fitted
        report.update(new_hash=sha(loop.w_projector),new_weights=vals(fitted),train_top1_supported=sum(ids[int(x.argmax())]==int(y) for x,y in zip(observed_logits,ys)),unsupported_unchanged=True,
                      train_rank=int(torch.linalg.matrix_rank(features)),fit_norm=float((fitted-old[:,cols]).norm()))
        post=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],h) for h in probes for i in (0,1)]
        report['after']=post;accepted=all(x['correct'] for x in post)
        if not accepted:loop.w_projector.copy_(old)
    else:post=[];accepted=False;report['after']=[]
    report.update(accepted=accepted,current_hash=sha(loop.w_projector),physical_ticks=sum(x['ticks'] for x in train+pre+post),public_calls=len(pre)+len(post),
                  teacher_calls=len(train),projection_commits=int(supported))
    print('fit',seed,accepted,[x['decision'] for x in pre],[x['decision'] for x in post],flush=True)
    return report
