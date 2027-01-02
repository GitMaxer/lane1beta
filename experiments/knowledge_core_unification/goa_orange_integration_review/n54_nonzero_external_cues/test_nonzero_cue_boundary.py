"""Independent source-current nonzero cue confusion controls.

All nonzero cues here are explicit caller-authored fixture values. They are
not Yellow/U16 candidate mappings, navigation queries or semantic labels.
"""
from dataclasses import replace,asdict
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import pytest
from ...hkb.body import KnowledgeBody
from ...hkb.contract import Query,LABELS,encode,decode
from ...goa_orange.cross_space import RegionSpec,_SIMPLEX
from ...goa_orange.test_cross_space import packet,witness
from ...goa_orange_integration.observed_facet_bounds import FacetRequest
from ...goa_orange_integration.current_phase_image import PhaseBasis
from ...goa_orange_integration.current_geometry_batch import PhasePairPlan
from ...goa_orange_integration.geometry_advisory import issue_geometry_advisory
from ...goa_orange_integration.test_current_contrastive_atlas import fixture as atlas_fixture
from ...goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ...goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory
from ...goa_orange_integration.directed_cell_advisory import issue_directed_cell_advisory
from ...goa_orange_integration.progressive_directed_advisory import issue_progressive_directed_advisory
from ...goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ...goa_orange_native.test_role_bridge import fixture as native_fixture
from ...goa_orange_observer_preflight.test_contrastive_observer import actual
from ...goa_orange_observer_preflight import typed_observer_dispatch as u
from ...goa_orange_observer_preflight.test_typed_observer_dispatch import neutral
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from ziwago.memory.native_knowledge_core import digest

def sha(v):return sha256(v).hexdigest()
def cue_hash(v):return sha(encode(tuple(map(float,v))))
def cue_packet(pk,cue):
    d=decode(pk);d['cue64']=tuple(map(float,cue))
    return Query.parse(encode(d)).wire()

def native_values(h):
    x=np.concatenate(h.fields);assert x.shape==(64,)and np.max(np.abs(x))<=1 and np.linalg.norm(x)>0
    return tuple(map(float,x))

def plans_for(body,cue,other=None):
    """Same observed entity/geometry in separate role/context/time charts.
    Optional second cue is a distinct canonical query for exactly same fact.
    """
    basis_a=PhaseBasis(np.tile([.1,.2,-.1,.05],(8,1)),np.zeros(8))
    basis_b=PhaseBasis(np.tile([-.05,.1,.2,-.1],(8,1)),np.full(8,.01))
    plans=[]
    inv=[('forward','target',1,False,cue),('reverse','target',1,True,cue),
         ('context','other',1,False,cue),('time','target',2,False,cue)]
    if other is not None:inv.insert(1,('forward','target',1,False,other))
    for label,ctx,t,reverse,v in inv:
        p=cue_packet(packet(ctx,'a'if reverse else'src:a',time=t,reverse=reverse),v)
        f=body.read(p);assert f.status=='observed'
        # Same chart identifier for same relation, distinct actual cue packet.
        spec=RegionSpec(label,'scope',ctx,t,LABELS[:2],(p,))
        r=FacetRequest(f.anchor,f.identity,p)
        plans.append(PhasePairPlan(spec,r,basis_a,basis_b,(6,6)))
    return tuple(plans)

def world(seed):
    b=KnowledgeBody(f'n54-authored-{seed}',('a','src:a','unknown'),{'loc':('observer','object')})
    point=np.array([[.25,.25,.5],[.3,.3,.4]])@_SIMPLEX
    for ctx,t in (('target',1),('other',1),('target',2)):
        for w in range(2):
            o=decode(witness(ctx,'src:a','a',point.ravel(),f'{ctx}:{t}:group{w}',labels=LABELS[:2],time=t,
                source=f'{ctx}:{t}:source{w}',event=f'{ctx}:{t}:event'))
            b.write(encode(dict(o,before=o['after'])))
    return b

def request(b,plans):
    return u.GeometryObserverRequest(b._owner.namespace,plans,issue_geometry_advisory(b,namespace=b._owner.namespace,plans=plans).wire)

def run(b,r,a,commit=None):
    return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def assert_actual_g94_proofs(b,r,out,reads,frames,fw):
    """Join independently observed complete exact Frame, not merely shared pins."""
    assert out.external_source_calls==len(reads)==len(frames)and out.external_source_bytes==sum(len(p)+len(fw(f))for _,p,f in reads)
    assert all(o is b for o,_,_ in reads)
    d=decode(r.wire,8<<20);decl=d['declared_queries'];proofs=d['source_proofs'];actual={sha(Query.parse(p).wire()):(p,f)for _,p,f in reads}
    assert len(d['results'])==len(r.plans)
    for plan,v,indices in zip(r.plans,d['results'],d['declared_plan_refs'],strict=True):
        q=Query.parse(plan.request.packet);sq=sha(q.wire());o=q.orientations[0];assert len(indices)==1
        e=decl[indices[0]];assert e['query']==sq and e['external_hkb_cue64_sha']==cue_hash(q.cue64)
        assert e['cue_kind']=='external_hkb64_not_native_c' and np.linalg.norm(q.cue64)>0
        assert (e['scope'],e['context'],e['time'],e['from_role'],e['to_role'],e['identity'])==(q.scope,q.context,q.time,o.from_role,o.to_role,o.identity)
        _,frame=actual[sq];p=proofs[v['source']]
        assert frame.query_sha==sq and p['frame']==sha(fw(frame)) and tuple(tuple(x)for x in p['pins'])==frame.pins
        assert tuple(p['role'])==(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
    assert len(actual)==out.external_source_calls

def test_same_fact_distinct_nonzero_cue_and_role_context_time_source(monkeypatch):
    b=world(54021);raw=b.dumps();rng=np.random.default_rng(54021)
    a=rng.normal(size=64);a/=np.linalg.norm(a);c=rng.normal(size=64);c/=np.linalg.norm(c)
    plans=plans_for(b,a,c);r=request(b,plans);doc=decode(r.wire,8<<20)
    # Exact current HKB frames differ by cue query SHA alone for same role/fact.
    f0=b.read(plans[0].request.packet);f1=b.read(plans[1].request.packet);f2=b.read(plans[2].request.packet)
    assert f0.query_sha!=f1.query_sha and replace(f0,query_sha=f1.query_sha)==f1 and sha(f0.wire())!=sha(f1.wire())
    assert f0.pins==f2.pins and f0.query_sha!=f2.query_sha and f0.identity!=f2.identity
    assert f0.pins!=b.read(plans[3].request.packet).pins!=b.read(plans[4].request.packet).pins
    assert all(z['shared_score']==doc['results'][0]['shared_score'] and z['independent_score']==doc['results'][0]['independent_score']for z in doc['results'])
    assert len({z['decision']for z in doc['results']})==5
    assert len({q['external_hkb_cue64_sha']for q in doc['declared_queries']})==2
    assert not b.current(plans[1].request.packet,f0) and b.current(plans[1].request.packet,f1)
    # Cross-source revision changes current exact frame despite same query/cue
    # and identical numerical geometry. No role/frame/packet coalescence.
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='target:1:source0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    new=request(b,plans);nd=decode(new.wire,8<<20)
    assert new.wire!=r.wire and all(x['shared_score']==y['shared_score']for x,y in zip(doc['results'],nd['results']))
    assert nd['results'][0]['decision']!=doc['results'][0]['decision'] and nd['results'][2]['decision']!=doc['results'][2]['decision']
    assert nd['results'][3]['decision']==doc['results'][3]['decision'] and nd['results'][4]['decision']==doc['results'][4]['decision']
    # Commitment changes because wire changed; old wire still reissues and refuses.
    adapter,refs=native_fixture();lease=adapter.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with adapter.open(lease,mode='observe',record_dendrites=False):
        x=run(b,r,adapter);neutral(x);assert not x.canonical_reissue_matched and x.native is None and len(reads)==5
        reads.clear();frames.clear();x=run(b,new,adapter);neutral(x);assert x.native is not None;assert_actual_g94_proofs(b,new,x,reads,frames,fw)
        cold=KnowledgeBody.loads(b.dumps());reads.clear();frames.clear();y=run(cold,new,adapter);assert x==y and all(o is cold for o,_,_ in reads)

def test_actual_flat_cross_product_equal_numeric_cue_still_independent_native_c(monkeypatch):
    b=world(54023);raw=b.dumps()
    with actual(54011)as(q,a,h,other,weight_sha):
        vals=(native_values(h),native_values(other))  # deliberately identical float32 bytes to each native source
        requests=tuple(request(b,plans_for(b,v))for v in vals)
        commits=tuple(u.commit_typed_observer_request(r)for r in requests)
        assert vals[0]!=vals[1] and digest(vals[0])==h.fingerprint and digest(vals[1])==other.fingerprint
        assert all(cue_hash(v)!=digest(v)for v in vals) and commits[0]!=commits[1]
        docs=tuple(decode(r.wire,8<<20)for r in requests);assert requests[0].wire!=requests[1].wire
        assert tuple(z['shared_score']for z in docs[0]['results'])==tuple(z['shared_score']for z in docs[1]['results'])
        reads,frames,fw=instrument(monkeypatch)
        initial=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        observed=[]
        for source in (h,other):
            row=[]
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                for r,commit,v in zip(requests,commits,vals,strict=True):
                    reads.clear();frames.clear();x=run(b,r,a,commit);neutral(x);assert_actual_g94_proofs(b,r,x,reads,frames,fw)
                    assert x.native.native_c_fingerprint==source.fingerprint and x.native.zap is None and not x.native.role_records
                    assert all(p.external_cue64_sha==cue_hash(v)for p in x.inspection.external_declared)
                    assert x.request_commitment_sha==commit.digest
                    row.append(x)
                assert row[0].native==row[1].native
                # New cue plans with old typed commitment: zero source access.
                reads.clear();frames.clear();old=run(b,requests[1],a,commits[0]);assert old.status=='typed_advisory_request_refused'and not reads and old.native is None
                # Old canonical wire resealed for new cue plans: fresh source
                # reissue, different query/frame/decision, no native metadata.
                wrong=replace(requests[1],wire=requests[0].wire)
                reads.clear();frames.clear();old=run(b,wrong,a);assert not old.canonical_reissue_matched and old.native is None and len(reads)==4
                # A raw-float32 hash, even one equal to actual native C,
                # is NOT the canonical external query cue hash. Substituting
                # native representation into external declaration is refused.
                forged=decode(requests[0].wire,8<<20)
                forged['declared_queries'][0]['external_hkb_cue64_sha']=source.fingerprint
                bad=replace(requests[0],wire=encode(forged))
                reads.clear();frames.clear();old=run(b,bad,a);assert not old.canonical_reissue_matched and old.native is None and len(reads)==4
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[];observed.append(row)
        assert observed[0][0].native!=observed[1][0].native
        for i in range(2):
            assert observed[0][i].advisory_sha==observed[1][i].advisory_sha
            assert observed[0][i].inspection.external_proofs==observed[1][i].inspection.external_proofs
            assert observed[0][i].diagnostic_binding_sha!=observed[1][i].diagnostic_binding_sha
        assert initial==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_actual_acquired_component_cue_equal_and_antipodal_with_stock_zap_roles(monkeypatch):
    b=world(54027);a,refs=native_fixture();lease=a.view.compose(*refs);c=native_values(lease.h);neg=tuple(-x for x in c)
    requests=tuple(request(b,plans_for(b,v))for v in (c,neg));reads,frames,fw=instrument(monkeypatch)
    torch=pytest.importorskip('torch');a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    def forbidden(*a,**kw):raise AssertionError('external cue audit tried physical scheduling')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                z=[]
                for r in requests:
                    reads.clear();frames.clear();x=run(b,r,a);neutral(x);assert_actual_g94_proofs(b,r,x,reads,frames,fw);z.append(x)
            assert z[0].native==z[1].native and z[0].native.native_c_fingerprint==digest(c)==lease.h.fingerprint
            assert len(z[0].native.role_records)==3 and z[0].native.zap.deferred_roles==('relation',)and z[0].native.zap.active_zones==(0,)
            assert z[0].native.zap.ca3_sha==w.ca3 and z[0].native.zap.source==lease.h.fingerprint and not w.delivered and not w.frame_rows
            assert z[0].advisory_sha!=z[1].advisory_sha
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_controlled_nonzero_held_cues_preserved_g105_g111_g115(monkeypatch):
    b,s,F,C,x,y,p=atlas_fixture(seed=54031);rng=np.random.default_rng(54031)
    a=rng.normal(size=64);a/=np.linalg.norm(a);c=rng.normal(size=64);c/=np.linalg.norm(c)
    # Fit/select stock authored support unchanged. Add explicit two nonzero
    # versions of each held query/candidate into same exact declared charts.
    def changed(ref,v):return replace(ref,packet=cue_packet(ref.packet,v))
    qs=(changed(x[0],a),changed(x[0],c))
    cand=tuple(tuple(changed(y0,v)for y0 in y[:4])for v in (a,c))
    specs=(replace(s[0],packets=(*s[0].packets,*(r.packet for r in qs))),
           replace(s[1],packets=(*s[1].packets,*(r.packet for row in cand for r in row))))
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=specs,fit=F,select=C,mode='cross_diagonal',regs=(.01,)).proof
    adapter,refs=native_fixture();lease=adapter.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    groups=[]
    for q,cs,v in zip(qs,cand,(a,c),strict=True):
        args=dict(proof=m,query=q,candidates=cs)
        raw=issue_contrastive_advisory(b,**args).wire
        d=args|dict(depths=((8,8),)*4);dw=issue_directed_cell_advisory(b,**d).wire
        p=args|dict(budget_bits=128);pw=issue_progressive_directed_advisory(b,**p).wire
        groups.append((u.ContrastiveObserverRequest(**args,wire=raw),u.DirectedCellObserverRequest(**d,wire=dw),u.ProgressiveObserverRequest(**p,wire=pw),v))
    with adapter.open(lease,mode='observe',record_dendrites=False):
        outs=[]
        for *reqs,v in groups:
            row=[]
            for req in reqs:
                reads.clear();frames.clear();z=run(b,req,adapter);neutral(z);assert z.canonical_reissue_matched and z.native is not None
                assert z.external_source_calls==len(reads)==len(frames)==77 and z.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                child=z.inspection;ref=child.declared_plan_refs
                ix=(ref.held_query,*ref.held_candidates)
                assert all(child.external_declared[i].query.external_cue64_sha==cue_hash(v)for i in ix)
                assert len({child.external_declared[i].query.query_sha for i in ix})==5
                row.append(z)
            outs.append(row)
        for i in range(3):
            old,new=outs[0][i],outs[1][i];assert old.native==new.native and old.advisory_sha!=new.advisory_sha
            assert old.inspection.ranking.binding_sha!=new.inspection.ranking.binding_sha
            x0,x1=old.inspection.ranking,new.inspection.ranking
            if i==0:assert [r.distance for r in x0.rows]==[r.distance for r in x1.rows] and x0.numeric_order==x1.numeric_order
            else:
                assert [(r.lower,r.upper,r.depths,r.known_facets)for r in x0.rows]==[(r.lower,r.upper,r.depths,r.known_facets)for r in x1.rows]
                assert x0.numeric_winner==x1.numeric_winner
            # Explicit new cue but old wire cannot pass even if new commit.
            req=replace(groups[1][i],wire=groups[0][i].wire)
            reads.clear();frames.clear();bad=run(b,req,adapter);assert not bad.canonical_reissue_matched and bad.native is None and len(reads)==77

def test_invalid_external_cue_stops_before_source_read_and_unknown_is_not_fact(monkeypatch):
    b=world(54037);a,refs=native_fixture();lease=a.view.compose(*refs);v=np.full(64,.125);plans=plans_for(b,v);r=request(b,plans)
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        for invalid in ([2.]*64,[.1]*63):
            d=decode(plans[0].request.packet);d['cue64']=invalid;pk=encode(d)
            plan=replace(plans[0],spec=replace(plans[0].spec,packets=(pk,)),request=replace(plans[0].request,packet=pk))
            reads.clear()
            with pytest.raises(ValueError):run(b,replace(r,plans=(plan,*plans[1:])),a)
            assert not reads
        pk=cue_packet(packet('target','unknown'),v);f=b.read(pk);assert f.status=='unknown'
        assert not b.current(pk,b.read(plans[0].request.packet))

def test_float32_alias_and_raw_packet_alias_are_not_same_request(monkeypatch):
    b=world(54039);rng=np.random.default_rng(54039);v=rng.normal(size=64);v/=np.linalg.norm(v)
    w=v.copy();w[0]=np.nextafter(w[0],np.inf)
    assert w[0]!=v[0] and digest(v)==digest(w) and cue_hash(v)!=cue_hash(w)
    assert np.isclose(np.linalg.norm(v),1)and np.isclose(np.linalg.norm(w),1)
    p=plans_for(b,v);q=plans_for(b,w)
    r=request(b,p);other=request(b,q);assert r.wire!=other.wire
    # Raw packet whitespace is deliberately exact canonical equivalent but
    # a distinct explicit typed request commitment (N53).
    alias=replace(p[0],request=replace(p[0].request,packet=b' '+p[0].request.packet+b'\n'))
    same=request(b,(alias,*p[1:]));assert same.wire==r.wire
    assert u.commit_typed_observer_request(same)!=u.commit_typed_observer_request(r)
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        for req in (r,other,same):
            reads.clear();frames.clear();o=run(b,req,a);neutral(o);assert o.canonical_reissue_matched;assert_actual_g94_proofs(b,req,o,reads,frames,fw)
        reads.clear();old=run(b,same,a,u.commit_typed_observer_request(r));assert old.status=='typed_advisory_request_refused'and not reads
        x=run(b,replace(other,wire=r.wire),a);assert not x.canonical_reissue_matched and x.native is None
