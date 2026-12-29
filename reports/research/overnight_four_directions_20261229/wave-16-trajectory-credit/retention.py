"""Reproduce early actual stable trajectory checkpoint; causal continuation probe."""
import argparse,copy,json
from pathlib import Path
import torch
from sequence import run,train_pair,free_sequence,FIXTURE,HIST,prefix_variant
from probe import clock,sha,wt,PIN
def evaluate(a):
    seed=184;arm='span_trust';a.waves=4;a.prefix_role=True
    o,c,early=run(a,seed,arm,return_core=True);h=c.life.hippo.episodic;loop=c.spiking_language_loop;assert early['accepted']
    w_early=loop.w_projector.detach().clone();before_sha=sha(w_early);t_early=clock(c);h_early=wt(h);s_early=int(loop.total_updates)
    # Native runtime state is a complete trusted in-memory checkpoint, including
    # physical/timing state; no opaque serialized upload.
    snapshot=c.export_runtime_state()
    fixture=FIXTURE[seed];train=[];updates=[];measures=[];bank={}
    for wave in range(5,13):
        for i in ((0,1) if wave%2 else (1,0)):
            p,t=fixture[i];r=train_pair(o,c,h,loop,p,t,'wave16-sequence-'+str(i),arm,wave,i,updates,bank);train.append(r)
        if wave==8:
            m=[free_sequence(o,c,*fixture[i],[]) for i in (0,1)];measures.extend(m)
            print('continued8',[x['decision'] for x in m],flush=True)
    t_late=clock(c);s_late=int(loop.total_updates);w_late=loop.w_projector.detach().clone();after_sha=sha(w_late);assert after_sha!=before_sha
    groups=[]
    for armname in ('late_native','late_recovery','late_restore_w','late_restore_w_recovery'):
        loop.w_projector.copy_(w_early if 'restore_w' in armname else w_late)
        rows=[free_sequence(o,c,*fixture[i],hist,extra_windows=1 if 'recovery' in armname else 0) for hist in HIST for i in (0,1)]
        groups.append(dict(arm=armname,projector_sha=sha(loop.w_projector),rows=rows));print(armname,[x['decision'] for x in rows],flush=True)
        assert clock(c)==t_late and int(loop.total_updates)==s_late
    loop.w_projector.copy_(w_late)
    # Same late physical state; changing W should not alter first actual mesh feature.
    for j in (2,3):
        compare=groups[j-2]['rows'];got=groups[j]['rows']
        assert all(x['rows'][0]['features']==y['rows'][0]['features'] and x['rows'][0]['input']==y['rows'][0]['input'] for x,y in zip(compare,got))
    owners=len(h.episodes)
    c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
    # Native snapshot restores physical state; reinstall the declared research
    # prefix method if the ephemeral instance override was removed.
    if getattr(c._language_token_components,'__func__',None) is getattr(type(c),'_language_token_components'):
        c._language_token_components=prefix_variant(c._language_token_components)
    assert clock(c)==t_early and wt(c.life.hippo.episodic)==h_early and sha(c.spiking_language_loop.w_projector)==before_sha
    restored=[free_sequence(o,c,*fixture[i],hist) for hist in HIST for i in (0,1)]
    assert all(x['decision']==y['decision'] and x['rows'][0]['features']==y['rows'][0]['features'] and x['rows'][0]['full_logit_sha']==y['rows'][0]['full_logit_sha'] for x,y in zip(restored,early['final']))
    groups.append(dict(arm='full_early_restore',projector_sha=before_sha,rows=restored))
    print('full restore',[x['decision'] for x in restored],flush=True)
    return dict(seed=seed,early=early,training=train,updates=updates,measurements=measures,groups=groups,drift=float((w_late-w_early).norm()),
                training_ticks=t_late,physical_ticks=early['physical_ticks']+(t_late-t_early)+sum(x['ticks'] for x in measures)+sum(x['ticks'] for g in groups for x in g['rows']),
                sll=s_late,verified_owners=owners,teacher_calls=early['teacher_calls'],public_calls=early['public_calls']+len(measures)+sum(len(g['rows']) for g in groups))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a);(a.dir/'retention.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
