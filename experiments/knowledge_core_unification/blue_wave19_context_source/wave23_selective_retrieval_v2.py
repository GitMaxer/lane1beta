"""Current calibrated uncertainty can select a previously acquired physical
skill, never output a token directly. Source-only state 0..2=singleton
posterior class, 3=multi-element prediction set. Repeated actual TRAIN
selection and exact historical physical pole required. No teacher ID in bank.
"""
import contextlib
from dataclasses import dataclass
from functools import wraps
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import req,interact,hasharray,GAIN
from .authority import current

@dataclass(frozen=True)
class Witness:
    index:int
    pole_sha:str
    state:int
    source_pin:str
    count:int
    sources:tuple

def qualify(stage,training,records,carrier):
    code=stage[carrier];pin=stage['source'].model.source_pin;entries={}
    for r in training:
        prompt=r['prompt'];v=code.visible(prompt);req(v is not None,'source-observed historical cue')
        state=stage['source_label'][v[0]]
        rr=[q for q in records if q['prompt']==prompt and type(q['selected_index'])is int and q['selected_index']>=0]
        if not rr:continue
        last=rr[-1];i=last['selected_index'];sha=last['selected_sha'];n=sum(q['selected_index']==i and q['selected_sha']==sha for q in rr)
        if n>=3:entries.setdefault(i,[]).append((state,sha,n,prompt))
    out={}
    for i,rs in entries.items():
        if len({(r[0],r[1])for r in rs})!=1:continue
        out[i]=Witness(i,rs[0][1],rs[0][0],pin,sum(r[2]for r in rs),tuple(sorted(r[3]for r in rs)))
    return out

@contextlib.contextmanager
def scoped(core,old,new,mode,receipt,*,witness=None,bank=None,carrier='geometry'):
    req(mode in ('capture','qualified','nearest','wrong_state','context_only','local_state','local_cal','local_certified','qualified_certified','context_certified'),'explicit source policy')
    M0,M1=old['source'],new['source'];L0,L1=old['lease'],new['lease'];code=new[carrier]
    req(current(L0,M0,L0.source_pin)and current(L1,M1,L1.source_pin)and L0.owner_pin==M0.owner.digest()and L1.owner_pin==M1.owner.digest(),'two current source authorities and canonical owner pins')
    req((M0.owner.digest()==M1.owner.digest())==(mode=='capture'),'historical capture versus actual revision')
    local=None
    local_name='local_state' if mode=='local_certified'else mode
    if local_name in ('local_state','local_cal'):
        from .wave23_local_state_fast import query_batch
        local={k:s for k,_,s in query_batch(M1,new[local_name+'_lease'])}
        req(local==new[local_name],'local table derived from current issued authority')

    C=type(core);R=type(core.dendritic_plateau_readout);clause0=C.compute_clause_attractor_poles;clean0=R.clean_up_stimulus_in_ca3_attractor;stack=[]
    @wraps(clean0)
    def clean(self,q,*a,**kw):
        if self is not core.dendritic_plateau_readout or not stack:return clean0(self,q,*a,**kw)
        prompt,records=stack[-1];x=q.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);y=torch.as_tensor(interact(x,code[prompt][0],GAIN),dtype=q.dtype,device=q.device);out=clean0(self,y,*a,**kw)
        records.append((y.detach().clone(),out[0].detach().clone(),int(getattr(self,'last_top_pole_idx',-1))));return out
    @wraps(clause0)
    def clause(self,prompt,*a,**kw):
        if self is not core or prompt not in code:return clause0(self,prompt,*a,**kw)
        records=[];stack.append((prompt,records))
        try:out=clause0(self,prompt,*a,**kw)
        finally:stack.pop()
        selected=[(y,p,i)for y,p,i in records if len(out)==1 and torch.equal(p,out[0])]
        if len(selected)!=1:receipt.append(dict(prompt=prompt,status='unqualified_multiple',changed=False));return out
        y,p,i=selected[0];pole=p.detach().cpu().numpy().reshape(64);psha=hasharray(pole);key=code.visible(prompt)[0]
        if mode=='capture':receipt.append(dict(prompt=prompt,index=i,selected_sha=psha,selected=pole.tolist()));return out
        prior=old['source_label'][key];now=(local[key] if key[2]==1 else prior)if local is not None else new['source_label'][key];state='protected_source_state';chosen=i;actual=out[0]
        if now is None:state='local_authority_refused'
        elif now!=prior or (mode in ('context_only','context_certified') and key[2]==1):
            w=witness.get(i)
            if w is None or w.pole_sha!=psha or w.source_pin!=M0.model.source_pin:state='unqualified_historical_row'
            elif w.state==(3 if mode in ('context_only','context_certified') else now) and (not mode.endswith('_certified')or i in bank):state='consistent'
            else:
                state='source_conflict';candidates=[];x=y.detach().cpu().numpy().reshape(64).astype(float);x/=np.linalg.norm(x)
                for j,q in witness.items():
                    if j not in bank:continue
                    v=np.asarray(bank[j]);req(hasharray(v)==q.pole_sha and q.source_pin==M0.model.source_pin,'historical exact physical bank')
                    if mode!='nearest'and q.state!=(now if mode in ('qualified','local_state','local_cal','local_certified','qualified_certified')else 3 if mode in ('context_only','context_certified')else ((now+1)%4)):continue
                    candidates.append((float(x@(v/np.linalg.norm(v))),j,v))
                candidates.sort(key=lambda t:(-t[0],t[1]))
                if not candidates:state='no_qualified_row'
                elif len(candidates)>1 and abs(candidates[0][0]-candidates[1][0])<1e-8 and not np.array_equal(candidates[0][2],candidates[1][2]):state='ambiguous'
                else:
                    _,chosen,v=candidates[0];actual=torch.as_tensor(v,dtype=out[0].dtype,device=out[0].device);state='historical_skill_selected'
        changed=not torch.equal(actual,out[0]);receipt.append(dict(prompt=prompt,status=state,index=i,chosen_index=chosen,source_old_state=prior,source_current_state=now,selected_sha=psha,output_sha=hasharray(actual.detach().cpu().numpy()),changed=changed,source_pin=M1.model.source_pin))
        return [actual]if changed else out
    C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean
    try:yield
    finally:
        C.compute_clause_attractor_poles=clause0;R.clean_up_stimulus_in_ca3_attractor=clean0
        if local is not None:req(local=={k:s for k,_,s in query_batch(M1,new[local_name+'_lease'])},'same current local authority after scoped evaluation')

def acquire(core,old,training,records,carrier):
    w=qualify(old,training,records,carrier);actual=[]
    with scoped(core,old,old,'capture',actual,carrier=carrier):
        for r in training:
            with core.evaluation_context():core.compute_clause_attractor_poles(r['prompt'])
    bank={}
    for r in actual:
        i=r.get('index')
        if i not in w or r.get('selected_sha')!=w[i].pole_sha:continue
        v=tuple(map(float,r['selected']));req(hasharray(v)==w[i].pole_sha,'exact physical row bytes');bank[i]=v
    return w,bank,actual

def certify_bank(witness,bank,training,baseline):
    """Gate on before-revision native skill, using its actually observed source
    teacher and natural EOS, never HELD/revised label or target at inference."""
    train={r['prompt']:r for r in training};post={r['case_id']:r for r in baseline['post']['rows']};rec=baseline['transport'];out={};audit=[]
    for i,w in witness.items():
        if i not in bank:continue
        support=[];fail=[]
        for prompt in w.sources:
            r=train[prompt];q=post[r['key']]
            selected={(x['selected_index'],x['selected_sha'])for x in rec if x['prompt']==prompt}
            actual=selected=={(i,w.pole_sha)}
            ok=actual and q['learned_eos'] and q['observed_output'].strip()==r['teacher']
            (support if ok else fail).append(r['key'])
        accepted=bool(support)
        if accepted:out[i]=bank[i]
        audit.append(dict(index=i,state=w.state,physical_sha=w.pole_sha,support=support,unqualified=fail,admitted=accepted))
    return out,audit
