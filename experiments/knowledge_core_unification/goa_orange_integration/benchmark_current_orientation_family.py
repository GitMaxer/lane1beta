"""Controlled HKB paired support: exact family acquisition and held orientation selection."""
import argparse,json,time
from ..hkb.body import KnowledgeBody
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_orientation_family import OrientationFamilyArm,fit_current_orientation_family
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(27401,27403,27407),required=True);a=parser.parse_args()
    rows=[];original=KnowledgeBody.read
    for d in (2,4,8):
        b,s,F,C,x,y,p=fixture(a.seed,d,groups=11,held_shift=2.);raw=b.dumps()
        arms=tuple(OrientationFamilyArm(mode,mode,(.01,.1,1.),128)for mode in ('raw_diagonal','cross_diagonal','cross_full'))
        kw=dict(namespace=b._owner.namespace,specs=s,fit=F,select=C)
        seen=[0]
        def counted(self,packet):
            if self is b:seen[0]+=1
            return original(self,packet)
        KnowledgeBody.read=counted
        try:
            direct=[]
            for arm in arms:
                seen[0]=0;t=time.perf_counter();v=fit_current_contrastive(b,**kw,mode=arm.mode,regs=arm.regs,maxiter=arm.maxiter);ms=(time.perf_counter()-t)*1000
                assert v.proof is not None and seen[0]==v.source_calls
                direct.append((v,ms))
            seen[0]=0;t=time.perf_counter();family=fit_current_orientation_family(b,**kw,arms=arms,serving_budget_bytes=32*d);fms=(time.perf_counter()-t)*1000
            assert tuple(z.proof for z in family.items)==tuple(v.proof for v,_ in direct) and family.source_calls==seen[0]
            requests=tuple(ContrastiveRankRequest(x[i],y[i//4*4:i//4*4+4])for i in range(len(x)))
            held=[]
            for item in family.items:
                proof=item.proof;seen[0]=0
                rank=batch_rank_current_contrastive(b,proof=proof,requests=requests)
                assert rank.status=='complete' and seen[0]==rank.source_calls
                ranks=[v.numeric_order.index(y[i].anchor)+1 for i,v in enumerate(rank.rankings)]
                held.append(dict(key=item.key,serving_bytes=proof.model.model_bytes,cal_mrr=proof.selection_mrr,converged=proof.model.converged,
                    proof_sha=proof.binding_sha,held_mrr=sum(1/z for z in ranks)/len(ranks),held_top1=sum(z==1 for z in ranks),held_n=len(ranks),held_calls=rank.source_calls,held_bytes=rank.source_bytes))
            rows.append(dict(seed=a.seed,facets=d,exact_proofs=len(arms),family_calls=family.source_calls,family_source_bytes=family.source_bytes,family_ms=fms,
                direct_calls=sum(v.source_calls for v,_ in direct),direct_source_bytes=sum(v.source_bytes for v,_ in direct),direct_ms=sum(ms for _,ms in direct),
                serving_budget=family.serving_budget_bytes,selected_key=family.selected_key,status=family.status,arms=held))
        finally:KnowledgeBody.read=original
        assert b.dumps()==raw
        print(a.seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(rows=rows),indent=2))
if __name__=='__main__':main()
