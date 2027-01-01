"""Nine-tick switch challenge. Reference content is explicit, never a held label."""
import json
import numpy as np,torch
from ..vsa2_stage6.physical import reference_memory,learn,score
from ..vsa2_stage8.physical import counts,serial
from ..vsa2_stage8.event_credit import scope as capture
from ..vsa2_stage11.credit import margin_scope
from ...global_merge.native_memory_response import code,interact
from . import efficacy

def run(c,seed,fp,reset,w0):
    rec,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in rec])
    cues=('Report the meaning of this charge.','Which charge is mentioned here?','What kind of charge has occurred here?')
    q=[c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in cues]
    panel=np.stack([[interact(x,z,.65) for z in zs] for x in q]);ticks=0
    def trial(i,j,arm,mode,w=w0,train=None):
        nonlocal ticks
        reset(w)
        before=(int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick))
        outer=margin_scope(c,'margin') if mode=='legacy' else efficacy.scope(c,mode,authorize=train is not None)
        with outer as rr:
            with capture(c,'stock') as es:
                for k in range(9):c._single_tick_cortical_step(torch.as_tensor(panel[i,(j+2)%3 if k<3 else j],dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
        assert len(es)==9 and (c.chemistry.tick,c.moe_cortex.global_clock_tick)==tuple(x+9 for x in before)
        assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w)
        if mode=='legacy':
            rows=rr;summary=dict(near_ticks=sum(x['eligible'] for x in rows),near_cells=sum(int(x['near'].sum()) for x in rows),dose=sum(x['dose'] for x in rows),contacts=sum(x['contacts'] for x in rows),winner_changes=sum(x['source_change'] for x in rows),cf_l2=sum(x['l2'] for x in rows),effective_ticks=sum(x['l2']>1e-8 for x in rows),max_mass_error=max(x['mass_error'] for x in rows))
        else:rows=rr.rows;summary=efficacy.summarize(rows)
        learning=rr.commit(c,sham=train=='rotate') if train else dict(updates=0,delta=0.,receipts=0,rotated_credit_cells=0)
        if train:
            pin=efficacy.owner_pin(c)
            try:rr.commit(c,sham=train=='rotate')
            except ValueError:pass
            else:raise RuntimeError('duplicated native credit accepted')
            assert efficacy.owner_pin(c)==pin
            learning['replay_rejected']=True
        w1=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.clone()
        summary.update(learning=learning,counts=counts(es))
        fp.write(json.dumps(dict(seed=seed,track='challenge',arm=arm,cue=i,index=j,summary=summary,events=es,mesh=efficacy.raw_rows(rows)),default=serial,allow_nan=False)+'\n');fp.flush();ticks+=9
        return summary,np.concatenate([e['mesh'].cpu().numpy().ravel() for e in es[3:]]),w1
    fit=[trial(0,j,'fit','stock') for j in range(3)];rd=learn(np.stack([v for s,v,w in fit]),np.arange(3))
    training={};trained={}
    for mode in ('local','rotate'):
        w=w0;rs=[]
        for j in range(3):
            s,_,w=trial(0,j,'train_'+mode,'efficacy',w,train=mode);rs.append(s)
        trained[mode]=w;training[mode]=dict(updates=sum(s['learning']['updates'] for s in rs),receipts=sum(s['learning']['receipts'] for s in rs),delta=float((w-w0).norm()),qualified_ticks=sum(s['qualified_ticks'] for s in rs),eligible_contacts=sum(s['eligible_contacts'] for s in rs),rotated_credit_cells=sum(s['learning']['rotated_credit_cells'] for s in rs),replay_rejected=all(s['learning']['replay_rejected'] for s in rs))
        print(seed,'challenge training',mode,training[mode],flush=True)
    arms={}
    for name,mode,w in (('stock','stock',w0),('legacy','legacy',w0),('efficacy','efficacy',w0),('slot_sham','slot_sham',w0),('local_learned','stock',trained['local']),('rotate_learned','stock',trained['rotate'])):
        rs=[trial(i,j,name,mode,w) for i in (1,2) for j in range(3)];keys=set(rs[0][0])-{'learning','counts','max_mass_error'}
        a={k:float(sum(s[k] for s,v,w in rs)) for k in sorted(keys)}
        a['max_mass_error']=max(s['max_mass_error'] for s,v,w in rs);a['diagnostic']=score(rd,np.stack([v for s,v,w in rs]),np.tile(np.arange(3),2));arms[name]=a
        print(seed,'challenge',name,a,flush=True)
    reset();return dict(physical_ticks=ticks,held_cues=2,held_per_arm=6,training=training,arms=arms,rollback_exact=True,source_reference_only=True)
