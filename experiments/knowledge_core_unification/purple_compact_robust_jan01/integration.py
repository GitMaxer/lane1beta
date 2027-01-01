"""Actual sole-M repair, source revision/revoke and semantic competitor parity."""
from pathlib import Path
from time import perf_counter
import json,gc,tracemalloc
import numpy as np
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..hkb.compact_hybrid import CompactPage,RAW
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from ..purple_compact_issued_jan01.benchmark import route_panel
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_structure_jan01.benchmark import check
from .gate import RepairGate
from .benchmark import mutated
from .parity import unpack9

def audit(g,keys):
    truth={k:factual(g.owner,_probe(k)).paired for k in keys if factual(g.owner,_probe(k)).paired.rows};p=q=0
    for i in range(0,len(keys),16):x,y=check(keys[i:i+16],g.issued.read_batch(keys[i:i+16]),truth);p+=x;q+=y
    return dict(positive=p,negative=q)
def proposals(g,ids,places):
    kw={'top_k':16,'max_pages':256,'min_coverage':.5,'min_margin':.01,'level_weight':.5};return [(r,kw|{'max_score':score},g.propose((r,),**(kw|{'max_score':score})))for r,score in route_panel(g.owner,ids,places)]
def proposal_check(g,refs,exact):
    out=[]
    for r,kw,prior in refs:
        v=g.propose((r,),**kw);err,eligible=compare_proposals(v,prior)
        if exact:assert v.request_sha==prior.request_sha and v.generation==prior.generation and v.source_directory==prior.source_directory and v.epoch==prior.epoch
        else:assert v.generation!=prior.generation and v.source_directory==prior.source_directory and v.epoch==prior.epoch
        out.append(dict(status=v.status,eligible=eligible,error=err))
    return out

def run(seed,regime,n):
    b,states,places,receipts=make(seed,n,regime);g=RepairGate(b,CodecPolicy(('sense',),seed,'compact','context',n*4096+65536,1<<20,128<<10),1<<30);ids=[w for w in states if w!='duplicate'];keys=tuple(key(w,places[w])for w in states)+(key('spare',('lab','absent',7)),);initial=g.allocation();index=max(range(len(g.issued.pages)),key=lambda i:(g.issued.pages[i].width,-len(g.issued.pages[i].slots)))
    # Exact repair of actual adaptive carrier, with marked data+parity erasure.
    old=g.issued;p=old.pages[index];payload=p.payload;refs=proposals(g,ids,places);t=g.enroll_repair(index,extra_cap=800);protected=g.allocation();rng=np.random.default_rng(seed);missing=tuple(sorted(map(int,rng.choice(len(payload),min(24,len(payload)),replace=False))));symbols=unpack9(t.redundancy,sum(t.header.counts));symbols[:min(2,len(symbols))]=-1
    object.__setattr__(p,'payload',mutated(payload,missing));assert not old.current();start=perf_counter();exact=g.repair_page(t,missing,parity_symbols=symbols);exact['ms']=(perf_counter()-start)*1e3;assert exact['status']=='exact_repaired'and g.issued.pages[index].payload==payload and not old.current();exact.update(width=p.width,mode=p.mode,facets=sum(s.mask.bit_count()for s in p.slots),payload_bytes=len(payload),redundancy=t.extra,audit=audit(g,keys),semantic=proposal_check(g,refs,True),initial=initial,protected=protected)
    # Explicit research codec conversion during a source-only epoch: RAW chosen
    # to exercise authenticated geometric semantic repair rather than byte equality.
    old=g.issued;w=ids[0];d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));pages=list(old.pages);p=pages[index];raw=CompactPage.capture(b,p.slots,p.width,p.seed,p.geo,policy=RAW);assert raw is not None;pages[index]=raw;m=CompactM.assemble(b,g.policy,d.epoch,tuple(pages));g.issue(m,d);old=g.issued;refs=proposals(g,ids,places);t=g.enroll_repair(index,method='structured',extra_cap=1800);h=t.header;p=old.pages[index];missing=tuple(range(h.prefix,min(len(p.payload),h.prefix+h.block_words*h.word)));object.__setattr__(p,'payload',mutated(p.payload,missing));start=perf_counter();proposal=g.repair_page(t,missing);proposal_ms=(perf_counter()-start)*1e3
    if proposal['status']=='semantic_candidate_only':
        assert not old.current();start=perf_counter();semantic=g.repair_page(t,missing,allow_semantic=True);semantic['ms']=(perf_counter()-start)*1e3;assert semantic['status']=='semantic_reissued'
    else:semantic=proposal;semantic['ms']=proposal_ms
    semantic.update(proposal_status=proposal['status'],proposal_ms=proposal_ms,width=p.width,mode=p.mode,extra=t.extra,block_words=h.block_words,missing=len(missing))
    if semantic['status'] in ('semantic_reissued','exact_repaired'):semantic.update(audit=audit(g,keys),semantic=proposal_check(g,refs,semantic['status']=='exact_repaired'))
    else:return dict(seed=seed,regime=regime,n=n,exact=exact,structured=semantic,revision=None,revoke=None)
    # A legitimate local source revision invalidates previous repair authority.
    t=g.enroll_repair(index,extra_cap=800);old=g.issued;s=t.desc.slots[0];who=s.key[5];state={j:(x[1],x[2],x[0])for j,x in states[who].items()};ops=tuple(Write(report('obs-'+who,c,who,state,revision=1,place=places[who]),0)for c in ('red','blue'));d=g.commit(g.prepare(old,ops));new=g.issue(g.build_candidate(d),d);assert g.repair_page(t,())['status']=='stale_or_invalid_ticket';revision=dict(epoch=new.epoch,generation=new.generation,stale_ticket=True,audit=audit(g,keys))
    # Independent old source revocation and competitor exclusion.
    who2=next(w for w in ids if w!=who);t=g.enroll_repair(0,extra_cap=800);old=g.issued;d=g.commit(g.prepare(old,tuple(Revoke(x)for x in receipts[who2])));new=g.issue(g.build_candidate(d),d);assert g.repair_page(t,())['status']=='stale_or_invalid_ticket';assert g.issued.read_batch((key(who2,places[who2]),))[0][1]is None;revoke=dict(epoch=new.epoch,generation=new.generation,stale_ticket=True,revoked_missing=True,audit=audit(g,keys));print(seed,regime,'exact',exact['width'],exact['ms'],'structured',semantic['status'],semantic['width'],semantic['ms'],flush=True)
    return dict(seed=seed,regime=regime,n=n,exact=exact,structured=semantic,revision=revision,revoke=revoke)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('integration_results.json')
    for args in ((22981,'skew',24),(22983,'mixed',48),(22987,'dense',24),(22989,'dense',48)):
        out.append(run(*args));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
