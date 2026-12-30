from __future__ import annotations
import argparse,collections,dataclasses,hashlib,importlib.util,json,itertools,platform,time,statistics
from pathlib import Path
from types import MappingProxyType
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.core.sdr import CompositionalVSABPEEncoder
from registration import *
from reader import ReadLease
from edge_index import EdgeIndex,Schema,Cue
from index import Entity,Relation,Edge,Query,Hierarchical,matches,path_edges,deep_size,digest,require

ROUTES=Relation('routes','ORIGIN','DESTINATION')
FEEDS=Relation('feeds','SUPPLIER','RECEIVER')
PRIMARY=Relation('primary','OWNER','ASSIGNEE')
RELATIONS=(ROUTES,FEEDS,PRIMARY)
MODES={'sparse':('sparse',0),'hash':('hash',0),'hybrid':('hybrid',0),
       'h64':('hfilter',64),'h256':('hfilter',256),'h8_collision':('hfilter',8),'h1_collision':('hfilter',1)}
DAY=('day','zone1');NIGHT=('night','zone1');TRAIL=('trackA',);OTHER=('trackB',)
WORLD='alpha';BETA='beta'
def elapsed(fn):
    t=time.perf_counter_ns();v=fn();return v,time.perf_counter_ns()-t
def imported(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def fresh_entity(s,cls='person'):return Entity(cls,s)
def specs_fixture(seed,held):
    # Disjoint literal inventories and genuinely different topologies.
    # Labels intentionally stable across *declared* class/world alias controls.
    prefix='Helios' if not held else 'Selene'
    nr,nm,nt=(3,12,5) if not held else (4,16,5)
    A=[fresh_entity(f'{prefix}Root{i:02d}') for i in range(nr)]
    M=[fresh_entity(f'{prefix}Mid{i:02d}') for i in range(nm)]
    T=[fresh_entity(f'{prefix}End{i:02d}') for i in range(nt)]
    X=fresh_entity(f'{prefix}Unknown');P=fresh_entity(M[0].identity,'place')
    specs=[]
    def add(tag,relation,start,end,status='positive',world=WORLD,context=DAY,trajectory=TRAIL,initial=True):
        specs.append((tag,Edge(world,context,trajectory,relation,start,end),status,initial))
    if not held:
        sets=(range(8),range(8,12),range(2,6))
        feeds={i:([0] if i<=4 else [1] if i<=7 else [2])+([3] if i in (0,3,6) else []) for i in range(nm)}
    else:
        sets=((0,1,2),tuple(range(2,16,2)),tuple(range(1,16,2)),tuple(range(16)))
        feeds={i:([0] if i%4==0 or i==2 else [])+([1] if i%4==1 else [])+([2] if i%2==0 else [3]) for i in range(nm)}
    for j,inds in enumerate(sets):
        for i in inds:add(f'r-{j}-{i}',ROUTES,A[j],M[i])
    for i,ends in feeds.items():
        for j in ends:add(f'f-{i}-{j}',FEEDS,M[i],T[j])
    # Explicit same path under repeated testimony and negative conflict.
    add('dup-feed',FEEDS,M[0],T[0])
    add('refute-r',ROUTES,A[0],M[1],'negative')
    add('negative-feed',FEEDS,M[1],T[4],'negative')
    add('unknown-feed',FEEDS,M[2],T[4],'unknown')
    # Coherent class collision: same lexical M0 distinct from person M0.
    add('place-feed',FEEDS,P,T[4])
    add('person-route',ROUTES,A[0],M[0]) # repeated identical edge, different evidence receipt.
    # Deferred observation: declaration and registry already exist before capture;
    # after adding this observed edge, registry epoch must be unchanged.
    add('deferred-place-route',ROUTES,A[1],P,initial=False)
    add('functional1',PRIMARY,A[2],M[0]);add('functional2',PRIMARY,A[2],M[3])
    add('beta1',ROUTES,A[0],M[0],world=BETA);add('beta2',FEEDS,M[0],T[0],world=BETA)
    add('night-only',ROUTES,A[0],M[0],context=NIGHT)
    add('trajectory-only',FEEDS,M[0],T[0],trajectory=OTHER)
    # Opposite direction actual valid control shares the literal middle.
    add('reverse-route',ROUTES,T[0],M[0]);add('reverse-feed',FEEDS,M[0],A[0])
    # More tiny disjoint support pairs, to expose useful conservative fast rejects.
    add('tiny-r',ROUTES,X,M[-1]);add('tiny-f',FEEDS,M[-2],T[4])
    queries=[]
    def q(tag,start,end,first=ROUTES,second=FEEDS,middle=None,world=WORLD,context=DAY,trajectory=TRAIL,current=True):
        queries.append((tag,Query(world,context,trajectory,start,first,second,end,middle),current))
    for j,a in enumerate(A):
        for k,t in enumerate(T):q(f'grid-{j}-{k}',a,t)
    q('ambiguous',A[0],T[0] if not held else T[2])
    q('via-person',A[0],T[0],middle=M[0]);q('wrong-middle',A[0],T[0],middle=M[-1])
    q('wrong-class',A[0],T[0],middle=P);q('class-place-path',A[1],T[4],middle=P)
    q('class-person-no-path',A[0],T[4],middle=M[0]);q('class-collision',A[0],T[4],middle=P)
    q('reverse-valid',T[0],A[0]);q('reverse-order',A[0],T[0],first=FEEDS,second=ROUTES)
    q('functional-conflict',A[2],T[0],first=PRIMARY,middle=M[0]);q('functional-other',A[2],T[0],first=PRIMARY,middle=M[3]);q('functional-release',A[2],A[0],first=PRIMARY,middle=M[0])
    q('refuted-hop',A[0],T[4],middle=M[1]);q('unknown-hop',A[0],T[4],middle=M[2])
    q('beta-valid',A[0],T[0],world=BETA);q('beta-foreign',A[1],T[4],world=BETA)
    q('night',A[0],T[0],context=NIGHT);q('wrong-trail',A[0],T[0],trajectory=OTHER)
    q('unknown-end',A[0],X);q('tiny-disjoint',X,T[4]);q('no-source',A[0],T[0],current=False)
    return specs,queries

def testimony(tag,e,status):
    prefix=f'In {e.world} {e.context[0]} {e.context[1]} on {e.trajectory[0]}, '.encode()
    between=f' {e.relation.name} '.encode() if status=='positive' else f' {status} {e.relation.name} '.encode()
    a=e.start.identity.encode();b=e.end.identity.encode();raw=prefix+a+between+b+b'.'
    return (LiteralOccurrence(e.world,tag,0,tag+':left',raw,len(prefix),len(prefix)+len(a),e.relation.left_role,e.start.cls,e.start.identity),
            LiteralOccurrence(e.world,tag,0,tag+':right',raw,len(prefix)+len(a)+len(between),len(raw)-1,e.relation.right_role,e.end.cls,e.end.identity))

def query_receipts(tag,q):
    chunks=[f'In {q.world} {q.context[0]} {q.context[1]} on {q.trajectory[0]}, '.encode(),
            q.start.identity.encode(),f' {q.first.name} then {q.second.name} '.encode()]
    fields=[('START',q.start,len(chunks[0]))]
    if q.middle is not None:
        chunks.append(b'via ')
        fields.append(('MID',q.middle,sum(map(len,chunks))))
        chunks.append(q.middle.identity.encode());chunks.append(b' ')
    chunks.append(b'to ');fields.append(('END',q.end,sum(map(len,chunks))))
    chunks.extend((q.end.identity.encode(),b'?'));raw=b''.join(chunks)
    return tuple(LiteralOccurrence(q.world,tag,0,tag+':'+role,raw,pos,pos+len(entity.identity.encode()),role,entity.cls,entity.identity) for role,entity,pos in fields)

def edge_from_fact(fact):
    name,world,context,trajectory,parts=fact
    require(len(parts)==2 and all(r[0]==world for r in parts),'FactView role scope')
    a,b=parts
    return Edge(world,context,trajectory,Relation(name,a[1],b[1]),Entity(a[2],a[3]),Entity(b[2],b[3]))

def oracle(graph,reg,active_tags):
    # Independent direct current testimony scan, not native private buckets,
    # hierarchical index, packed postings or hash signatures.
    current=[(e,status) for tag,e,status,rs in graph if tag in active_tags and all(reg._occ.get(r.occurrence_id)is r and reg.current(r) for r in rs)]
    positive={e for e,status in current if status=='positive'}
    negative={e for e,status in current if status=='negative'}
    clean=set()
    for e in positive:
        conflict=e in negative or (e.relation==PRIMARY and any(x!=e and (x.world,x.context,x.trajectory,x.relation,x.start)==(e.world,e.context,e.trajectory,e.relation,e.start) for x in positive))
        if not conflict:clean.add(e)
    return clean

class NativePanel:
    def __init__(self,p58,assets,seed,held):
        self.seed=seed;self.held=held
        self.tok=Tokenizer(*_worker_bpe_state())
        self.enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        self.reg=Registry(cap=4096);self.owner=p58.init_bank();self.scope=PilotScope(self.owner,self.reg,capacity=256)
        self.schemas={r:Schema(r.name,(r.left_role,r.right_role),0,('time','region'),(0,),'functional' if r==PRIMARY else 'multi') for r in RELATIONS}
        specs,self.queries=specs_fixture(seed,held)
        self.graph=[];self.initial_tags=set();self.qrs={}
        for tag,e,status,initial in specs:
            rs=testimony(tag,e,status)
            for x in rs:self.reg.add(x);self.tok.prove(x,self.tok.ids(x.raw))
            self.graph.append((tag,e,status,rs))
            if initial:self.initial_tags.add(tag)
        for tag,q,current in self.queries:
            rs=query_receipts('query-'+tag,q);self.qrs[tag]=rs
            if current:
                for x in rs:self.reg.add(x);self.tok.prove(x,self.tok.ids(x.raw))
        self.edge_index=EdgeIndex(self.owner,self.scope,tuple(self.schemas.values()),cap=1024)
        self.rows=();self.anchors={};self.cues={};self.active=set();self.counts=collections.Counter()
        self.qcache={}
        for tag,e,status,rs in self.graph:
            r=rs[0];q,ids=self.q_for(r)
            if r.key in self.anchors:
                require(torch.equal(self.anchors[r.key][1],q),'same exact role/class anchor changed')
                continue
            bank=capture_bank(self.owner);stage=self.scope.stage(self.owner,bank,self.rows,r,q.numpy(),ids,[],1.)
            require(stage is not None and stage.status=='APPEND' and not stage.execution_permitted,'actual source-only anchor append')
            self.scope.validate_stage(self.owner,bank,self.rows,stage)
            for k in FIELDS:setattr(self.owner,k,getattr(stage.bank,k).detach().clone())
            self.rows=stage.rows;self.anchors[r.key]=(stage.row,q);self.counts['anchor_appends']+=1
        self.bank_digest=self.owner.digest()
        for tag,e,status,rs in self.graph:
            cue=self.edge_index.declare(self.owner,Cue(self.schemas[e.relation],rs,e.context,e.trajectory))
            require(cue is not None,'actual source declaration')
            self.cues[tag]=cue
        for tag in sorted(self.initial_tags):self.observe(tag)
        require(self.owner.digest()==self.bank_digest,'observations modified native owner')
    def q_for(self,r):
        if r.occurrence_id not in self.qcache:
            _,ids=self.tok.prove(r,self.tok.ids(r.raw));sdr=torch.stack([self.enc.encode_token_id(t) for t in ids]).amax(0)
            q=torch.nn.functional.normalize(self.enc.w_proj@sdr,dim=0)
            self.qcache[r.occurrence_id]=(q,ids)
        return self.qcache[r.occurrence_id]
    def decision(self,cue,lease):
        q,ids=self.q_for(cue.anchor);sdr=ReadoutMath.compute_cortical_sdr2048(list(ids))
        d=lease.cleanup(self.owner,cue.anchor.raw.decode(),cue.anchor,q,sdr)
        require(d.authority and not d.execution_permitted and d.receipt.row==self.anchors[cue.anchor.key][0],'exact current native anchor receipt')
        self.counts['native_decisions']+=1
        return d
    def observe(self,tag):
        cue=self.cues[tag];status=next(s for t,e,s,rs in self.graph if t==tag)
        with ReadLease(self.owner,self.scope,self.rows) as lease:
            d=self.decision(cue,lease)
            require(self.edge_index.observe(self.owner,cue,lease,d,'obs-'+tag,status),'actual native observed source')
        self.active.add(tag);self.counts['observations']+=1
    def read(self,tag):
        cue=self.cues[tag]
        with ReadLease(self.owner,self.scope,self.rows) as lease:
            d=self.decision(cue,lease);v=self.edge_index.read(self.owner,cue,lease,d)
        require(not v.execution_permitted and v.native_trace_status=='UNBOUND_FACT_TRACE','observed edge cannot grant learned fact execution')
        if v.status=='OBSERVED':
            require(v.fact==cue.fact and v.row==self.anchors[cue.anchor.key][0],'exact fact/source row')
        self.counts['factview_'+v.status]+=1
        return v
    def generation(self):
        # Counts suffice only under the actual append/revoke-only APIs of this
        # exact EdgeIndex/Registry and fixed owner scope; no raw private mutation.
        # Row sidecar object identity checked separately, not portable witness.
        self.edge_index._check(self.owner);self.scope.check(self.owner)
        return self.reg.epoch,self.owner.digest(),tuple(sorted(self.edge_index.counts().items()))
    def snapshot(self):
        before=self.generation();rows=self.rows
        statuses={};positive={}
        for tag,e,status,rs in self.graph:
            v=self.read(tag);statuses[tag]=v.status
            if v.status=='OBSERVED':
                actual=edge_from_fact(v.fact)
                require(actual==e,'native exact typed identity differed')
                positive.setdefault(actual,tag)
        require(rows is self.rows and before==self.generation(),'changed generation during complete current edge scan')
        require(set(positive)==oracle(self.graph,self.reg,self.active),'actual scoped native fact vs independent testimony oracle')
        return BoundSnapshot(self,before,rows,positive,statuses)
    def validate_query(self,tag,q,rs):
        require(type(q)is Query and q.first in RELATIONS and q.second in RELATIONS and any(t==tag and x==q and current for t,x,current in self.queries),'independently enrolled exact query relation/role/context declaration')
        require(type(rs)is tuple and rs==query_receipts('query-'+tag,q),'exact current ordered query declaration')
        require(all(self.reg._occ.get(r.occurrence_id)is r and self.reg.current(r) for r in rs),'unregistered/stale/copied query source')
        for r in rs:self.tok.prove(r,self.tok.ids(r.raw))
    def common_cost(self):
        # Stable canonical serialization estimate of the shared evidence source
        # data and metadata. Actual owner tensor byte sizes and row vectors
        # separately counted. No claim this is a native checkpoint format or RSS.
        def literal(r):return dict(scope=r.scope,source=r.source_id,revision=r.revision,occurrence=r.occurrence_id,raw_hex=r.raw.hex(),start=r.start,end=r.end,role=r.role,cls=r.source_class,identity=r.identity)
        evidence=dict(records=[dict(tag=t,edge=dataclasses.asdict(e),status=s,initial=(t in self.initial_tags),active=(t in self.active),receipts=[literal(x) for x in rs]) for t,e,s,rs in self.graph],
                      queries=[dict(tag=t,q=dataclasses.asdict(q),current=c,receipts=[literal(x) for x in self.qrs[t]]) for t,q,c in self.queries],
                      revoked=sorted(self.reg._revoked),epoch=self.reg.epoch,anchor_rows=[(k,v[0]) for k,v in sorted(self.anchors.items())],
                      counts=self.edge_index.counts(),bank_digest=self.owner.digest())
        return dict(canonical_common_evidence_bytes=len(json.dumps(evidence,sort_keys=True,separators=(',',':')).encode()),
                    resident_owner_tensor_payload_bytes=sum(getattr(self.owner,k).numel()*getattr(self.owner,k).element_size() for k in FIELDS),
                    row_sidecar_vector_payload_bytes=sum(x.query.nbytes for x in self.rows))

class BoundSnapshot:
    def __init__(self,panel,generation,rows,positive,statuses):
        self.panel=panel;self.generation=generation;self.rows=rows
        self.positive=MappingProxyType(dict(positive));self.statuses=MappingProxyType(dict(statuses));self._issued={}
    def check(self):
        require(self.rows is self.panel.rows and self.generation==self.panel.generation(),'stale/foreign current edge generation')
    def issue(self,kind,seed,d):
        # Construct only from the complete native observed source scan. An
        # arbitrary restored/incomplete/older index is not issued authority.
        self.check();idx=Hierarchical(self.positive,kind,seed,d);self.check()
        self._issued[id(idx)]=idx
        return idx
    def execute(self,idx,tag,q,receipts,stats=None):
        self.check();require(self._issued.get(id(idx))is idx,'unissued/foreign candidate index for this exact generation')
        self.panel.validate_query(tag,q,receipts)
        found=idx.query(q,stats);seen=set()
        for middle in found:
            for e in path_edges(q,middle):
                require(e in self.positive,'candidate outside current exact observed edges')
                if e in seen:continue
                v=self.panel.read(self.positive[e])
                require(v.status=='OBSERVED' and edge_from_fact(v.fact)==e and not v.execution_permitted,'candidate lost current exact native evidence')
                seen.add(e)
        self.check()
        return found

def try_refusal(fn):
    try:fn()
    except ValueError:return True
    raise AssertionError('expected fail-closed refusal')

def qualify_snapshot(panel,snap,phase,results,bench):
    expected=set(snap.positive);n=len(expected)
    # Direct graph oracle cross-product; not Hierarchical support construction.
    qs=[(tag,q) for tag,q,current in panel.queries if current]
    truth={tag:tuple(sorted({a.end for a in expected for b in expected if matches(a,b,q)})) for tag,q in qs}
    evidence_cost=panel.common_cost();arm_results={};arm_bench={};indexes={};restored={}
    for mode,(kind,d) in MODES.items():
        build=lambda:snap.issue(kind,panel.seed,d)
        idx,bns=elapsed(build);indexes[mode]=idx
        blob,pns=elapsed(idx.pack)
        recon,rns=elapsed(lambda:Hierarchical.unpack(blob,digest(blob)));restored[mode]=recon
        require(recon.pack()==blob,'byte-exact restored detached index')
        stats=collections.Counter()
        for tag,q in qs:
            found=idx.query(q,stats)
            require(found==truth[tag] and recon.query(q)==truth[tag],'full exact path set / restore parity')
            require(len(found)==len(truth[tag]),'ambiguity completeness')
        # Corrupt packet rejected even under real expected digest, and opposite
        # expected digest rejects coherent content. No external authority restore.
        bad=bytearray(blob);bad[-1]^=1
        require(try_refusal(lambda:Hierarchical.unpack(bytes(bad),digest(blob))),'corrupt packet')
        require(try_refusal(lambda:Hierarchical.unpack(blob,'0'*64)),'foreign packet digest')
        require(try_refusal(lambda:Hierarchical.unpack(bytes(bad),digest(bytes(bad)))),'corrupt packet rehashed externally')
        # Warm repeats, every result compared independently in qualification above.
        t=[]
        for _ in range(7):
            _,tns=elapsed(lambda:[idx.query(q) for _,q in qs]);t.append(tns/len(qs))
        arm_bench[mode]=dict(build_ns=bns,pack_ns=pns,restore_ns=rns,warm_ns_per_query_median=statistics.median(t))
        acc=idx.accounting();acc['resident_python_approx_bytes']=deep_size(idx)
        acc['complete_accounted_shared_plus_index_bytes']=acc['total_bytes']+sum(evidence_cost.values())
        arm_results[mode]=dict(storage=acc,stats=dict(stats),exact_queries=len(qs),total_paths=sum(map(len,truth.values())),artifact_sha256=digest(blob),restore_exact=True)
    # Source guard and current native evidence validation for every query on each
    # arm. Bench full guarded path (includes exact native read/row and BPE proof).
    for mode,idx in indexes.items():
        durations=[]
        for tag,q in qs:
            found,tns=elapsed(lambda:snap.execute(idx,tag,q,panel.qrs[tag]))
            require(found==truth[tag],'guarded current native path set')
            durations.append(tns)
        arm_bench[mode]['guarded_ns_per_query_median']=statistics.median(durations)
        arm_bench[mode]['guarded_ns_per_query_mean']=statistics.mean(durations)
        arm_results[mode]['guarded_exact_queries']=len(qs)
    # Query evidence itself required; same-value dataclass copies do not grant.
    no_tag,no_q=next((t,q) for t,q,c in panel.queries if not c)
    tag,q=qs[0];idx=indexes['sparse'];rs=panel.qrs[tag]
    require(try_refusal(lambda:snap.execute(idx,no_tag,no_q,panel.qrs[no_tag])),'no-source refusal')
    require(try_refusal(lambda:snap.execute(idx,tag,q,tuple(dataclasses.replace(r) for r in rs))),'copied query receipt')
    require(try_refusal(lambda:snap.execute(idx,tag,dataclasses.replace(q,world='foreign'),rs)),'world spoof')
    require(try_refusal(lambda:snap.execute(idx,tag,dataclasses.replace(q,first=FEEDS,second=ROUTES),rs)),'ordered relation spoof')
    require(try_refusal(lambda:snap.execute(idx,tag,dataclasses.replace(q,first=dataclasses.replace(q.first,left_role='FORGED')),rs)),'same-name forged role spoof')
    require(try_refusal(lambda:snap.execute(restored['sparse'],tag,q,rs)),'detached restored packet is not issued')
    require(try_refusal(lambda:snap.execute(Hierarchical([], 'sparse'),tag,q,rs)),'incomplete candidate catalog cannot grant false no-path')

    require(panel.owner.digest()==panel.bank_digest,'read-only proposal changed bank')
    # Intentional role/class/world-blind ablation: broad false paths if exact
    # hierarchical key and literal identity class discarded. Never an authority.
    blind=collections.Counter()
    for tag,q in qs:
        broad={a.end.identity for a in expected for b in expected if a.start.identity==q.start.identity and b.end.identity==q.end.identity and a.end.identity==b.start.identity and (q.middle is None or a.end.identity==q.middle.identity)}
        exact_names={x.identity for x in truth[tag]}
        blind['queries_false_extras']+=int(bool(broad-exact_names));blind['false_extra_middle_names']+=len(broad-exact_names)
        blind['queries_wrong_complete_names']+=int(broad!=exact_names)
    results[phase]=dict(edges=n,queries=len(qs),positive_queries=sum(bool(v) for v in truth.values()),
                        ambiguous_queries=sum(len(v)>1 for v in truth.values()),path_tuples=sum(map(len,truth.values())),
                        no_path_queries=sum(not v for v in truth.values()),query_refusals=7,blind_ablation=dict(blind),
                        statuses=dict(collections.Counter(snap.statuses.values())),exact_native_edges=True,bank_digest=panel.bank_digest,
                        p85_pair_vector_lower_bound_bytes_D64=n*n*64,p85_pair_vector_lower_bound_bytes_D256=n*n*256,
                        common_cost=evidence_cost,arms=arm_results,
                        records={tag:[dataclasses.asdict(m) for m in truth[tag]] for tag,q in qs})
    bench[phase]=arm_bench
    return indexes

def run_native(p58,assets,seed,held):
    panel,cold=elapsed(lambda:NativePanel(p58,assets,seed,held))
    result=dict(seed=seed,held_topology=held,phases={});bench=dict(native_owner_and_observation_cold_ns=cold,phases={},native_refresh_ns={})
    old,ns=elapsed(panel.snapshot);bench['native_refresh_ns']['initial']=ns
    i0=qualify_snapshot(panel,old,'initial',result['phases'],bench['phases'])
    qtag='via-person';q=next(q for t,q,c in panel.queries if t==qtag)
    # Revoke the unique original feed witness *and* duplicate witness, one
    # duplicate at a time; first refresh must retain the repeated observation.
    def revoke(tag):
        rs=next(rs for t,e,s,rs in panel.graph if t==tag);panel.reg.revoke(rs[1].occurrence_id)
    revoke('dup-feed')
    require(try_refusal(lambda:old.execute(i0['sparse'],qtag,q,panel.qrs[qtag])),'stale generation on partner revoke')
    mid,ns=elapsed(panel.snapshot);bench['native_refresh_ns']['duplicate_revoke']=ns
    require(set(mid.positive)==set(old.positive),'one duplicate removal destroyed still-current fact')
    # Source mutation without epoch change: declaration already existed, but
    # actual observation append must invalidate even an otherwise equal owner.
    old_epoch=panel.reg.epoch
    panel.observe('deferred-place-route');require(panel.reg.epoch==old_epoch,'observation changed registry epoch')
    require(try_refusal(lambda:mid.execute(i0['sparse'],qtag,q,panel.qrs[qtag])),'new observation failed generation guard')
    obs,ns=elapsed(panel.snapshot);bench['native_refresh_ns']['new_observation']=ns
    require(try_refusal(lambda:obs.execute(i0['sparse'],qtag,q,panel.qrs[qtag])),'old index passed under fresh snapshot')
    require(len(obs.positive)==len(mid.positive)+1,'deferred actual observation failed exact graph')
    io=qualify_snapshot(panel,obs,'new_observation',result['phases'],bench['phases'])
    require(len(result['phases']['initial']['records']['class-place-path'])==0 and len(result['phases']['new_observation']['records']['class-place-path'])==1,'class-separated observed path did not resolve only after actual observation')
    revoke('f-0-0');revoke('functional2')
    require(try_refusal(lambda:obs.execute(io['h64'],qtag,q,panel.qrs[qtag])),'revoked source must invalidate HDC view')
    final,ns=elapsed(panel.snapshot);bench['native_refresh_ns']['partner_revoke']=ns
    iff=qualify_snapshot(panel,final,'partner_revoke',result['phases'],bench['phases'])
    require(len(result['phases']['initial']['records']['via-person'])==1 and not result['phases']['partner_revoke']['records']['via-person'],'revocation not propagated to path')
    require(not result['phases']['initial']['records']['functional-conflict'] and not result['phases']['partner_revoke']['records']['functional-conflict'],'functional route effect depends on revoked feed, no phantom result')
    require(not result['phases']['initial']['records']['functional-release'] and len(result['phases']['partner_revoke']['records']['functional-release'])==1,'actual functional rival revocation did not release lawful alternate composition')
    # Explicit alternate target A2 primary M0 -> A0 is a current valid
    # path after functional rival revoked, independent of revoked M0->T0.
    surviving=next(e for e in final.positive if e.relation==PRIMARY)
    require(surviving.start.identity.endswith('Root02') and surviving.end.identity.endswith('Mid00'),'functional conflict release')
    # Copied edge receipt never qualifies in actual EdgeIndex.
    cue=panel.cues['person-route']
    with ReadLease(panel.owner,panel.scope,panel.rows) as lease:
        d=panel.decision(cue,lease);fake=dataclasses.replace(d,receipt=dataclasses.replace(d.receipt))
        require(panel.edge_index.read(panel.owner,cue,lease,fake).status=='NO_AUTHORITY','forged native current row receipt accepted')
    n=panel.owner.digest();require(n==panel.bank_digest,'path operations mutated native owner')
    # Close exact source scope; even immutable detached view cannot execute.
    panel.scope.close()
    require(try_refusal(lambda:final.execute(iff['sparse'],qtag,q,panel.qrs[qtag])),'closed source scope')
    result.update(counts=dict(panel.counts),native_owner_unchanged=True,stale_generation_refusals=3,old_index_fresh_snapshot_refusals=1,closed_scope_refusals=1,forged_native_row_refusals=1,
                  duplicate_revocation_retained=True,new_observation_same_epoch_invalidated=True)
    return result,bench

def detached_scale():
    """Distinct scale stress. No native authority claim, no actual source graph."""
    sizes=[];bench=[]
    for n in (64,256,1024):
        # Two directed role families, same-world local catalog, sparse tails
        # and deliberately dense hubs. Exact independent oracle via direct sets.
        E=set();queries=[];world='scale'
        M=[Entity('person',f'm{i}') for i in range(n)]
        A=[Entity('person',f'a{i}') for i in range(16)]
        T=[Entity('person',f't{i}') for i in range(16)]
        for j,a in enumerate(A):
            chosen=range(n) if j==0 else (i for i in range(n) if i%(j+3)==j%3)
            for i in chosen:E.add(Edge(world,DAY,TRAIL,ROUTES,a,M[i]))
        for j,t in enumerate(T):
            chosen=range(n) if j==0 else (i for i in range(n) if (3*i+1)%(j+4)==j%4)
            for i in chosen:E.add(Edge(world,DAY,TRAIL,FEEDS,M[i],t))
        for a in A:
            for t in T:queries.append(Query(world,DAY,TRAIL,a,ROUTES,FEEDS,t))
        truth={}
        for q in queries:
            aa={e.end for e in E if e.relation==q.first and e.start==q.start}
            bb={e.start for e in E if e.relation==q.second and e.end==q.end}
            truth[q]=tuple(sorted(aa&bb))
        r=dict(n_middle=n,edges=len(E),queries=len(queries),path_tuples=sum(map(len,truth.values())),arms={});b=dict(n_middle=n,arms={})
        for mode,(kind,d) in MODES.items():
            idx,cold=elapsed(lambda:Hierarchical(E,kind,999,d))
            blob,pns=elapsed(idx.pack);restored,rns=elapsed(lambda:Hierarchical.unpack(blob,digest(blob)))
            s=collections.Counter()
            for q in queries:require(idx.query(q,s)==truth[q] and restored.query(q)==truth[q],'detached scale exact parity')
            times=[]
            for _ in range(5):
                _,ns=elapsed(lambda:[idx.query(q) for q in queries]);times.append(ns/len(queries))
            a=idx.accounting();a['resident_python_approx_bytes']=deep_size(idx)
            r['arms'][mode]=dict(storage=a,stats=dict(s),exact_queries=len(queries))
            b['arms'][mode]=dict(build_ns=cold,pack_ns=pns,restore_ns=rns,warm_ns_per_query_median=statistics.median(times))
        sizes.append(r);bench.append(b)
    return sizes,bench

def run(p58_path,assets):
    p58=imported(p58_path,'p58_fixture')
    require(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 source verifier pin')
    require(p58.file_sha(p58_path/'run.py')=='4330e008663fe2e0e883e37c304c9f0cd832ee02cda11120db60c072c5705f1c','P58 fixture pin')
    import edge_index,pilot_scope,reader,writer,ziwago.cognition.language.parts.banks as bmod,ziwago.cognition.language.parts.readout_math as mmod,ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod
    pins={edge_index.__file__:'3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b',
          pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
          reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
          bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
          mmod.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
          smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    require(all(p58.file_sha(p)==h for p,h in pins.items()),'actual native source and BPE asset pins')
    torch.set_num_threads(1);_init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
    native=[];benchmark=[]
    for seed,held in ((149,False),(211,True)):
        r,b=run_native(p58,assets,seed,held);native.append(r);benchmark.append(b)
    scale,sbench=detached_scale()
    return dict(scope='actual native current source-only CA3 and EdgeIndex observed evidence, detached hierarchical path candidate, no learned fact/trace/authority',torch=torch.__version__,native=native,detached_scale=scale),dict(environment=dict(python=platform.python_version(),torch=torch.__version__,machine=platform.machine(),single_torch_thread=True),native=benchmark,detached_scale=sbench)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True);a=p.parse_args()
    r,b=run(a.p58,a.assets);a.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n');a.bench.write_text(json.dumps(b,sort_keys=True,indent=2)+'\n')
