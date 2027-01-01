"""Fresh actual-Atlas three-Gate cold/source/read/wide/rollback/RSS comparison."""
from dataclasses import replace
from hashlib import sha256
import json,sys,subprocess,resource
from ..hkb.bound_world import draws,report,record,ROLES,HOME
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode
from ..hkb.joint import factual
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_compact_issuance_jan01.issuance import Gate as Compact
from ..purple_hkb_key_audit_jan01.issuance import Gate as Strict
from ..purple_hkb_key_audit_jan01.bench import measure
from ..purple_hkb_compact_issuance_jan01.directory import seal,records
from ..purple_hkb_compact_issuance_jan01.accounting import sizes,wire,heap
from .atlas import PersistentAtlas,bootstrap,observations
from .persistent import key_wire
from .issuance import Gate as Persistent
GATES={"compact":Compact,"strict":Strict,"persistent":Persistent,"shared":Persistent}
CASES=((271201,64,256,"stock"),(271203,512,512,"hybrid"),(271207,1200,512,"hybrid"))

def materialized(o):
    """Same explicit binary source/head/index reference wire for all modes.

    Journal reconstructs source/typed history; stable ordinal references
    materialize indexes. Persistent-only node digests/topology accounted
    separately; no existing checkpoint restore claim.
    """
    a=o._atlas;h=tuple(a._history);stamp={id(e):i for i,e in enumerate(h)}
    base=0
    for table in (a._sources,a._heads):
        base+=sum(2+len(key_wire(k))+4 for k,e in table.items())
        assert all(id(e) in stamp for e in table.values())
    base+=sum(2+len(key_wire(k))+4+8*len(rows) for k,rows in a._index.items())
    persistent=0;nodes=0
    if type(a)is PersistentAtlas:
        s=a._state
        maps=(s.sources,s.heads,s.index,s.history.mapping,s.orders)
        seen=set()
        def visit(node):
            if node is None or id(node) in seen:return
            seen.add(id(node));visit(node.left);visit(node.right)
        for m in maps:visit(m.root)
        for b in s.index.values():
            if b.large is not None:visit(b.large.root)
        nodes=len(seen)
        unique_refs=sum(len(observations(e))for e in s.sources.values())
        # node digest+topology flag; witness ref digest; bucket digest;
        # order map key/reference, history ordinal, component+state roots
        persistent=(33*nodes+32*unique_refs+32*len({id(b)for b in s.index.values()})+
                    sum(2+len(key_wire(k))+4 for k in s.orders)+4*len(s.history)+224)
    return dict(shared_index_source_reference_bytes=base,persistent_extra_metadata_bytes=persistent,
                persistent_map_nodes=nodes,materialized_metadata_total=base+persistent)

def build(kind,seed,n):
    states=draws(seed,n);o=KnowledgeBody("measurement",[*states,"single","sensor"],{"sense":ROLES})
    if kind in ("persistent","shared"):PersistentAtlas.attach(o,share_metadata=kind=="shared")
    for who,state in states.items():record(o,"obs-"+who,who,state)
    return o,states

def read_probe(o,n):
    keys=[(*HOME,"sense","agent","held-"+str(i),"patient")for i in range(16)]
    keys += [("lab","west",7,"sense","agent","held-"+str(i),"patient")for i in range(16)]
    rows=[]
    for k in keys:
        f=factual(o,_probe(k));rows.append((k,f.evidence.status,f.evidence.pins,f.paired.rows))
    return sha256(encode(rows)).hexdigest()

def run(kind,seed,n,width,codec_kind):
    (o,states),build_metric=measure(lambda:build(kind,seed,n))
    initial=bootstrap(o)
    if kind in ("persistent","shared"):assert initial.seal==o._atlas._state.seal
    initial_root=initial.seal.hex();del initial
    codec=Memory if codec_kind=="stock" else HybridMemory
    m,acquire=measure(lambda:codec.acquire(o,("sense",),width=width,seed=seed))
    g,gate_boot=measure(lambda:GATES[kind](m,o))
    out=dict(kind=kind,seed=seed,n=n,source_receipts=2*n,width=width,codec=codec_kind,build=build_metric,acquire=acquire,gate_boot=gate_boot,
             atlas_initial_root=initial_root,initial_hkb_root=seal(g.issued.root),boot_heap=sizes(g),boot_wire=wire(g),boot_atlas_wire=materialized(o),
             steps=[],rollbacks=[],reads=[])
    prior_rows=records(g.issued.root)
    def read(label):
        o._cache.clear();o._used=0
        cold,ct=measure(lambda:read_probe(o,n));warm,wt=measure(lambda:read_probe(o,n))
        assert cold==warm;out["reads"].append(dict(label=label,pin=cold,cold=ct,warm=wt))
    def step(label,ops):
        nonlocal prior_rows
        oldroot=seal(g.issued.root);oldepoch=o._atlas.epoch
        delta,source=measure(lambda:g.commit(g.prepare(g.issued,ops)))
        candidate,refresh=measure(lambda:g.issued.memory.refresh())
        pending=sizes(g,(candidate,))
        result,issue=measure(lambda:g.issue(candidate,delta))
        full_state=bootstrap(o);root=full_state.seal.hex()
        if kind in ("persistent","shared"):assert root==o._atlas._state.seal.hex()
        del full_state
        actual=_source_inventory(o,("sense",));expected={k:(hex(slot.mask),slot.proof) for k,(slot,_f) in actual.items()}
        rows=records(result.root);assert rows==expected and result.count==len(rows)
        full=CompleteSeal.issue(result.memory,o)
        pin=sha256(encode([(k,mask,proof) for k,(mask,proof) in sorted(rows.items())])).hexdigest()
        assert pin==full.directory_pin
        if label=="epoch only insufficient source":assert seal(result.root)==oldroot and o._atlas.epoch==oldepoch+1
        out["steps"].append(dict(label=label,ops=len(ops),slots=result.count,protected=sum(rows.get(k)==v for k,v in prior_rows.items()),
             root=seal(result.root),atlas_root=root,generation=result.generation,full_pin=pin,
             source=source,refresh=refresh,issue=issue,total_ms=source["ms"]+refresh["ms"]+issue["ms"],
             pending_heap=pending,steady_heap=sizes(g),steady_wire=wire(g),atlas_wire=materialized(o),metrics=result.metrics))
        prior_rows=rows
    def rollback(label,ops):
        a=o._atlas;prior=g.issued
        refs=(a._index,a._sources,a._heads,a._history,o._active,o._postings,o._counts,o._members,o._journal,getattr(a,"_state",None),getattr(a,"_last_delta",None))
        epoch=a.epoch;raw=a._raw_bytes
        def fail():
            try:g.commit(g.prepare(prior,ops));raise AssertionError()
            except ValueError:pass
        _,metric=measure(fail)
        assert prior.current() and prior is g.issued and epoch==a.epoch and raw==a._raw_bytes
        assert all(x is y for x,y in zip(refs,(a._index,a._sources,a._heads,a._history,o._active,o._postings,o._counts,o._members,o._journal,getattr(a,"_state",None),getattr(a,"_last_delta",None))))
        out["rollbacks"].append(dict(label=label,ops=len(ops),metric=metric,exact=True,heap=sizes(g),wire=wire(g)))
    read("initial")
    narrow=[Write(report("obs-held-1",grp,"held-1",states["held-2"],revision=1),0)for grp in ("red","blue")]
    rollback("narrow partial CAS",[narrow[0],replace(narrow[1],expected_prior=99)])
    step("narrow source revise",narrow)
    step("exact replay",[replace(op,expected_prior=1)for op in narrow])
    step("epoch only insufficient source",[Write(report("single-insufficient","red","single",states["held-0"]),None)])
    step("cross-context conflicting event",[Write(report("obs-held-1","green","held-1",states["held-3"],place=("lab","south",7)),None)])
    step("revoke conflicting event",[Revoke(_receipt(o._active["obs-held-1.green"][0]))])
    names=[f"held-{i}"for i in range(3,27)]
    ops=[Write(report("obs-"+s,grp,s,states[f"held-{(i+29)%n}"],revision=1),0)for i,s in enumerate(names)for grp in ("red","blue")]
    rollback("wide 48-source partial CAS",ops[:-1]+[replace(ops[-1],expected_prior=99)])
    step("wide 48-source revise",ops)
    step("wide 48-source revoke",[Revoke(_receipt(o._active["obs-"+s+"."+grp][0]))for s in names for grp in ("red","blue")])
    step("wide 48-source reacquire",[Write(report("obs-"+s,grp,s,states[s],revision=2),1)for s in names for grp in ("red","blue")])
    read("final")
    out["process_high_water"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return out

if __name__=="__main__":
    if len(sys.argv)>1:
        _,kind,seed,n,width,codec=sys.argv
        print(json.dumps(run(kind,int(seed),int(n),int(width),codec)))
    else:
        for i,c in enumerate(CASES):
            order=["compact","strict","persistent"];order=order[i%3:]+order[:i%3];group=[]
            for kind in order:
                p=subprocess.run([sys.executable,"-m",__package__+".bench",kind,*map(str,c)],capture_output=True,text=True,check=True)
                x=json.loads(p.stdout);group.append(x);print(json.dumps(x),flush=True)
            assert len({(x["atlas_initial_root"],x["initial_hkb_root"])for x in group})==1
            assert len({tuple((s["root"],s["atlas_root"],s["generation"],s["full_pin"],s["protected"])for s in x["steps"])for x in group})==1
            assert len({tuple(r["pin"]for r in x["reads"])for x in group})==1
