"""Reusable detached source panel equivalent to P120 acquisition; independent held pair set."""
from hashlib import sha256
import numpy as np
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,read,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..global_merge.native_memory_response import unit
from ..blue_distributed_tangent.gram_sham import compile_sham,interact
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
GAIN=.75

def prepare(core,seed,torch,pairs,forms):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    codec=ThetaGammaSpikingPhaseMultiplexer(d_vec=64,n_gamma_slots=6,bins_per_gamma=20)
    names=codec.ROLE_SLOT_NAMES
    fitrows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","greeted"),("Carol","David","noticed"),
                                  ("Erin","Frank","noticed"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,v2,s2,h2=capture(core,b,a,"was "+verb+" by",".")
        fitrows.append(Pair("grammar-"+str(i),h,h2,segments(v,s)[1],segments(v2,s2)[1],0,1))
    G=fit(fitrows)
    M=Memory();source_rows=[]
    def anchor(a,b,mid,suffix,kind,label,group):
        nonlocal M
        _,v,s,h=capture(core,a,b,mid,suffix)
        _,midspan,post=segments(v,s)
        e=Observation(h,group,kind,midspan if kind=="predicate" else post,label)
        source_rows.append(e);M=M.write(e,expected_digest=M.digest)
    for i,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
        anchor(a,b,"helped",".","predicate","helped","predicate-"+str(i))
    for i,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
        anchor(a,b,"certainly helped",".","predicate","helped","modified-"+str(i))
    for i,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
        anchor(a,b,"met",".","scope","plain","scope-"+str(i))
    def qualified(c,m=M,context="plain",wrongpin=False):
        text,v,s,h=c
        rec=ContextReceipt.from_observation(context,h,v,s)
        q=read(G,m,v,s,rec,expected_grammar=G.digest,expected_memory=m.digest,expected_source=("0"*64 if wrongpin else h))
        assert not q.execution_permitted and not q.fact_authority
        if q.status!="candidate_only":return q,None
        raw=arrange_slots(v,s,q.role)
        assert q.vector_sha==sha256(np.asarray(raw,dtype="<f8").tobytes()).hexdigest()
        _,mid,_=segments(v,s);matched=set()
        for rule in G.rules:
            if rule.actor!=q.role or len(mid)<=len(rule.before)+len(rule.after):continue
            if mid[:len(rule.before)]!=rule.before:continue
            if rule.after and mid[-len(rule.after):]!=rule.after:continue
            span=mid[len(rule.before):len(mid)-len(rule.after)]
            if m.read("predicate",span)==q.predicate:matched.add(span)
        assert len(matched)==1
        span=next(iter(matched))
        av,pv=unit(raw[:64]),unit(raw[64:128]);verb=unit(np.mean(span,axis=0))
        data={names[0]:torch.as_tensor(av),names[1]:torch.as_tensor(verb),names[2]:torch.as_tensor(pv)}
        raster,_=codec.encode_roles_into_theta_spike_train(data)
        decoded,report=codec.decode_roles_from_theta_spike_train(raster,return_report=True)
        assert int(raster.count_nonzero())==192 and all(report["roles"][k]["available_neurons"]==64 for k in data)
        A,V,P=(unit(decoded[n].detach().float().cpu().numpy().astype(float)) for n in names[:3])
        return q,unit(np.roll(A,7)+np.roll(P,29)+np.roll(V,43))
    cues=[];codes=[];pins=[];qualified_count=0
    for pair in pairs:
        for mid,passive in forms:
            for direction in (0,1):
                agent=pair[direction];patient=pair[1-direction]
                a,b=(patient,agent) if passive else (agent,patient)
                c=capture(core,a,b,mid,".")
                q,z=qualified(c)
                assert q.status=="candidate_only" and q.role==passive and q.predicate=="helped" and q.scope=="plain"
                cues.append(stimulus(c[0]));codes.append(z);pins.append(c[3]);qualified_count+=1
    assert len(set(pins))==16
    assert not set(pins)&({e.source for e in source_rows}|{p.source_a for p in fitrows}|{p.source_b for p in fitrows})
    cues=np.array(cues);codes=np.array(codes)
    shaminfo=compile_sham(cues,seed+65119);assert shaminfo is not None
    rotation,rank,dim=shaminfo
    mixed=np.array([interact(x,z,GAIN) for x,z in zip(cues,codes)])
    sham=np.array([interact(x,rotation@z,GAIN) for x,z in zip(cues,codes)])
    gram=float(np.max(abs(mixed@mixed.T-sham@sham.T)))
    a,b=mixed.astype("<f4").astype(float),sham.astype("<f4").astype(float)
    gram32=float(np.max(abs(a@a.T-b@b.T)));assert gram<=1e-9 and gram32<=1e-6
    direct=codes*np.linalg.norm(cues,axis=1)[:,None]
    arrays=dict(stock=cues,direct_role=direct,bound75=mixed,sham75=sham)
    for v in arrays.values():np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.linalg.norm(cues,axis=1),atol=1e-7,rtol=0.)
    return dict(cues=cues,direct=direct,mixed=mixed,sham_role=np.asarray([rotation@z*np.linalg.norm(x) for x,z in zip(cues,codes)]),
                grammar=G.digest,memory=M.digest,source_count=qualified_count,source_sha256=sha256("".join(pins).encode()).hexdigest(),
                sham_rank=rank,sham_complement=dim)
