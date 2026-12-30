"""Actual multirow CA3 diagnostic and optional narrow veto. No source authority via score."""
import torch
import torch.nn.functional as F
from registration import req,tsha
from ziwago.cognition.language.parts.readout_math import ReadoutMath

EPS=1e-6 # predeclared observable unique-winner margin, not authority
class View:
    def __init__(self,bank,usage=None):
        for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):
            setattr(self,k,getattr(bank,k).detach().clone())
        self.sdr_column_usage=(bank.sdr_column_usage if usage is None else usage).clone()
        self.apical_min_resonance=.25

def ranked(bank,q,sdr,*,usage=None,protected_row=None):
    """Call native top-k cleanup and verify full score reconstruction and indices.
    Actual native telemetry only emits top row; independent full scores are diagnostics.
    No recent-pole habituation in the existing scoped component.
    """
    v=View(bank,usage)
    actual,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(v,q,sdr)
    n=len(v.w_ca3_attractors);req(n>0,'nonempty old bank')
    cos=(v.w_ca3_attractors@F.normalize(q,p=2,dim=0)).clamp(min=0.)
    idf=1./torch.sqrt(v.sdr_column_usage)
    qw=F.normalize(sdr*idf+1e-8,p=2,dim=0)
    rw=v.w_ca3_sdr*idf
    drive=(rw@qw)/rw.norm(p=2,dim=1).clamp(min=1e-8)
    drive=torch.where(cos>.01,drive,torch.zeros_like(drive))
    relevance=cos*(.30+.25*(drive>.0125).float())+.60*drive
    sal=1.+.15*torch.tanh(v.w_ca3_salience-1.)
    scores=relevance*sal
    values,indices=torch.topk(scores,k=min(3,n))
    winner=None if float(values[0])<.12 else int(indices[0])
    req(v.last_top_pole_idx==(-1 if winner is None else winner),'native top1 telemetry mismatch')
    if winner is None:
        req(not info and torch.equal(actual,F.normalize(q,p=2,dim=0)),'native threshold refusal')
    else:
        req(len(info)==len(indices) and torch.equal(actual,v.w_ca3_attractors[winner]),'native top-k result mismatch')
        for (f,z),score,i in zip(info,values,indices):
            req(float(f)==float(score) and torch.equal(z,v.w_ca3_attractors[int(i)]),'full top-k value mismatch')
    ret=dict(winner=winner,score=[float(z) for z in scores],top_rows=[int(i) for i in indices],top_values=[float(x) for x in values],
             returned_sha=tsha(actual),drive=[float(x) for x in drive],cos=[float(x) for x in cos])
    if protected_row is not None:
        rs=float(scores[protected_row])
        rival=[float(scores[j]) for j in range(n) if j!=protected_row]
        margin=None if not rival else rs-max(rival)
        ret.update(row_score=rs,margin=margin,above_threshold=rs>=.12,
                   unique_winner=winner==protected_row and (margin is None or margin>EPS))
    return ret

def impact_rows(bank,delta,sdr):
    """Substantive SDR support index; background epsilon prohibits an exact theorem."""
    qmask=sdr>1e-6
    rows=bank.w_ca3_sdr!=0
    d=delta!=0
    query_overlap=bool((qmask&d).any())
    deps=tuple(i for i,row in enumerate(rows) if query_overlap or bool((row&d).any()))
    disjoint=torch.nonzero((~qmask)&(~rows.any(dim=0))).reshape(-1)
    n=int(d.count_nonzero());req(len(disjoint)>=n,'matched disjoint count impossible')
    sham=torch.zeros_like(delta);sham[disjoint[:n]]=.25
    req(int(sham.count_nonzero())==n and float(sham.sum())==float(delta.sum()),'matched count sham')
    return deps,query_overlap,sham

def inspect_transition(session,pending,old_packets):
    owner=session.owner;new=pending.stage.bank;delta=pending.delta
    results=[]
    for p,row in old_packets:
        current=session.scoped_read(owner,p,full_sdr=True)
        req(current[0]==row,'source-selected current row mismatch')
        q=session.anchor(p);sdr=ReadoutMath.compute_cortical_sdr2048(list(p.full_ids))
        pre=ranked(owner,q,sdr,protected_row=row)
        usage=ranked(owner,q,sdr,usage=new.sdr_column_usage,protected_row=row)
        competition=ranked(new,q,sdr,usage=owner.sdr_column_usage,protected_row=row)
        full=ranked(new,q,sdr,protected_row=row)
        deps,qoverlap,sham=impact_rows(owner,delta,sdr)
        disj=ranked(owner,q,sdr,usage=owner.sdr_column_usage+sham,protected_row=row)
        req(disj==pre,'matched disjoint sham changed native competition')
        # All existing row score arithmetic under prospective append must equal
        # corresponding usage-only view, independent of additional candidate row.
        # Row count can change GEMV reduction kernels; report rather than assume.
        scores_exact=full['score'][:len(owner.w_ca3_attractors)]==usage['score']
        cos_exact=full['cos'][:len(owner.w_ca3_attractors)]==usage['cos']
        score_shape_res=max(abs(a-b) for a,b in zip(full['score'],usage['score']))
        cos_shape_res=max(abs(a-b) for a,b in zip(full['cos'],usage['cos']))
        changed=tuple(i for i,(a,b) in enumerate(zip(pre['score'],usage['score'])) if a!=b)
        protected=bool(pre['unique_winner'])
        lost=protected and not full['unique_winner']
        reasons=[]
        if protected:
            if full['winner']!=row:reasons.append('winner_changed')
            if not full['above_threshold']:reasons.append('threshold_lost')
            if full['margin'] is not None and full['margin']<=EPS:reasons.append('margin_lost')
        req(bool(reasons)==lost,'veto reason mismatch')
        results.append(dict(row=row,source=p.receipt.occurrence_id,protected=protected,lost=lost,reasons=reasons,
                            pre=pre,usage_only=usage,competition_only=competition,full=full,
                            deps=deps,changed_old_scores=changed,query_overlap=qoverlap,
                            false_negative_deps=tuple(i for i in changed if i not in deps),
                            full_old_scores_equal_usage_only=scores_exact,full_old_cos_equal_usage_only=cos_exact,score_shape_res=score_shape_res,cos_shape_res=cos_shape_res,scope_score=current[2]))
    return results

def veto(results):
    """A report/optional fixture commit condition; never source admission.
    No old protected witnesses means untested, not a successful retention gate.
    """
    return tuple((r['row'],tuple(r['reasons'])) for r in results if r['lost'])
