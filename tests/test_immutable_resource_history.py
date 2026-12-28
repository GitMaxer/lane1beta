"""Detached public synthetic resource value contracts; no owner/checkpoint."""
import random
import pytest
import torch
from tools.probes.immutable_resource_history import ImmutableResourceHistory, TensorField

PIN='c'*64;OTHER='d'*64

def history(fields=None,**kw):
    fields=fields or (TensorField('u',torch.float32,(4,)),TensorField('v',torch.float32,(4,)))
    return ImmutableResourceHistory(source_pin=PIN,tick_period_ns=1_000_000,fields=fields,
        max_retained_bytes=kw.pop('max_retained_bytes',100_000),**kw)

def add(h,tick,values,**kw):
    return h.append(tick=tick,source_pin=kw.pop('source_pin',PIN),geometry_sha256=kw.pop('geometry_sha256',h.manifest.geometry_sha256),values=values,**kw)

def raw(t):return t.detach().numpy().tobytes(order='C')

def exact(a,b):return a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape) and raw(a)==raw(b)

def vec(x):return torch.tensor(x,dtype=torch.float32)

def pair(a,b):return {'u':vec(a),'v':vec(b)}


def test_exact_typed_value_and_gaps_signed_zero_subnormal():
    tiny=torch.nextafter(torch.tensor(0.,dtype=torch.float32),torch.tensor(1.,dtype=torch.float32)).item()
    u=vec([0.,-0.,tiny,-tiny]);v=vec([1.,2.,3.,4.]);h=history()
    a=add(h,2,{'u':u,'v':v});b=add(h,9,{'u':v.clone(),'v':u.clone()})
    assert h.observed_ticks()==(2,9) and h.last_observed_tick==9 and a.tick==2 and b.tick==9
    assert exact(h.value(2,'u'),u) and exact(h.value(9,'v'),u)
    assert raw(h.value(2,'u'))!=raw(vec([-0.,0.,tiny,-tiny]))
    with pytest.raises(KeyError):h.value(3,'u')
    with pytest.raises(KeyError):h.value(2,'unknown')


def test_independent_retrieval_and_caller_mutation_never_change_history():
    h=history();v=pair([1,2,3,4],[5,6,7,8]);a=v['u'].clone();b=v['v'].clone()
    add(h,0,v);v['u'].fill_(99);v['v'].zero_();x=h.value(0,'u');x[0]=-1
    assert exact(h.value(0,'u'),a) and exact(h.value(0,'v'),b)
    r=h.frame(0);assert dict(r.value_digests)['u']!=dict(r.value_digests)['v']
    with pytest.raises(Exception):r.tick=17


def test_exact_content_dedup_independent_equal_values_and_dtype_shape_separation():
    h=history();u=[1,2,3,4];add(h,1,pair(u,u));q=h.budget()
    assert q.unique_payloads==1 and q.payload_bytes==16 and q.references==2
    add(h,2,pair(u,u));b=h.budget();assert b.unique_payloads==1 and b.payload_bytes==16 and b.references==4
    assert b.retained_logical_bytes-q.retained_logical_bytes==8+32*2
    x=h.value(1,'u');y=h.value(1,'v');assert x.data_ptr()!=y.data_ptr()
    f=(TensorField('a',torch.float32,(2,)),TensorField('b',torch.int32,(2,)),TensorField('c',torch.float32,(1,2)))
    g=history(f);add(g,0,{'a':torch.zeros(2),'b':torch.zeros(2,dtype=torch.int32),'c':torch.zeros((1,2))})
    assert g.budget().unique_payloads==3 and g.budget().payload_bytes==24


def test_explicit_discard_refcount_and_monotonic_even_empty():
    h=history();a=[1,2,3,4];b=[4,5,6,7];c=[8,9,10,11]
    add(h,1,pair(a,b));add(h,2,pair(a,c));assert h.budget().unique_payloads==3
    assert h.discard_before(2)==1 and h.observed_ticks()==(2,)
    q=h.budget();assert q.unique_payloads==2 and q.payload_bytes==32 and q.references==2
    assert h.discard_before(100)==1 and h.budget().payload_bytes==0 and h.budget().unique_payloads==0 and h.last_observed_tick==2
    with pytest.raises(ValueError):add(h,2,pair(a,b))
    add(h,3,pair(a,b));assert h.observed_ticks()==(3,)


def test_exact_retained_budget_rejects_atomically_and_retry_can_dedup():
    a=[1,2,3,4];b=[5,6,7,8];v=pair(a,a)
    ref=history();add(ref,1,v);add(ref,2,v);exact_budget=ref.budget().retained_logical_bytes
    h=history(max_retained_bytes=exact_budget);add(h,1,v);before=h.budget();r=h.frame(1)
    with pytest.raises(ValueError,match='retained logical'):add(h,2,pair(a,b))
    assert h.budget()==before and h.last_observed_tick==1 and h.frame(1)==r
    add(h,2,v);assert h.budget().retained_logical_bytes==exact_budget
    before=h.budget()
    with pytest.raises(ValueError):add(h,3,v)
    assert h.budget()==before and h.last_observed_tick==2
    h.discard_before(2);add(h,3,v);assert h.budget().retained_logical_bytes==exact_budget


def test_frame_limit_and_capture_budget_independent():
    h=history(max_frames=1);v=pair([1,2,3,4],[1,2,3,4]);add(h,1,v)
    with pytest.raises(ValueError,match='frame budget'):add(h,2,v)
    assert h.last_observed_tick==1;h.discard_before(2);add(h,2,v)
    with pytest.raises(ValueError,match='geometry exceeds capture'):history(max_capture_bytes=31)
    assert history(max_capture_bytes=32).budget().frames==0


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_reject_no_mutation(bad):
    h=history();v=pair([1,2,3,4],[5,6,7,8]);add(h,1,v);before=h.budget()
    with pytest.raises(ValueError,match='nonfinite'):add(h,2,pair([1,2,3,4],[5,bad,7,8]))
    assert h.budget()==before and h.last_observed_tick==1


def test_aliases_and_views_rejected_atomic():
    h=history();a=vec([1,2,3,4])
    with pytest.raises(ValueError,match='share/overlap'):add(h,0,{'u':a,'v':a})
    with pytest.raises(ValueError,match='share/overlap'):add(h,0,{'u':a,'v':a.detach()})
    with pytest.raises(ValueError,match='non-owning'):add(h,0,{'u':a.view(4),'v':a.clone()})
    backing=bytearray(20)
    a0=torch.frombuffer(backing,dtype=torch.float32,count=4,offset=0);a1=torch.frombuffer(backing,dtype=torch.float32,count=4,offset=4)
    with pytest.raises(ValueError,match='share/overlap'):add(h,0,{'u':a0,'v':a1})
    assert h.budget().frames==0 and h.last_observed_tick is None


@pytest.mark.parametrize('kind',['shape','dtype','grad','offset','expanded','inventory','inference'])
def test_invalid_tensor_contracts(kind):
    h=history();v=pair([1,2,3,4],[5,6,7,8])
    if kind=='shape':v['v']=torch.zeros((2,2))
    elif kind=='dtype':v['v']=torch.zeros(4,dtype=torch.float64)
    elif kind=='grad':v['v'].requires_grad_()
    elif kind=='offset':v['v']=torch.zeros(5)[1:]
    elif kind=='expanded':v['v']=torch.zeros(1).expand(4)
    elif kind=='inventory':v['unexpected']=torch.zeros(4)
    elif kind=='inference':
        with torch.inference_mode():v['v']=torch.zeros(4)
    with pytest.raises(ValueError):add(h,0,v)
    assert h.budget().frames==0


def test_scalar_int_bool_and_noncanonical_bool_rejection():
    h=history((TensorField('s',torch.float64,()),TensorField('i',torch.int64,(2,)),TensorField('b',torch.bool,(2,))))
    v={'s':torch.tensor(-0.,dtype=torch.float64),'i':torch.tensor([-(1<<63),(1<<63)-1],dtype=torch.int64),'b':torch.tensor([True,False])}
    add(h,0,v)
    for k,t in v.items():assert exact(h.value(0,k),t)
    bad=torch.zeros(2,dtype=torch.bool);bad.view(torch.uint8)[0]=2
    with pytest.raises(ValueError,match='noncanonical'):add(h,1,{**v,'b':bad})
    assert h.last_observed_tick==0


def test_manifest_pins_geometry_and_order_no_cross_source():
    fs=(TensorField('z',torch.float32,(1,)),TensorField('a',torch.int32,(2,)))
    h=history(fs);g=history(tuple(reversed(fs)));assert h.manifest==g.manifest
    v={'z':torch.ones(1),'a':torch.zeros(2,dtype=torch.int32)}
    for kw in ({'source_pin':OTHER},{'geometry_sha256':'0'*64}):
        with pytest.raises(ValueError,match='pin mismatch'):add(h,0,v,**kw)
    assert h.budget().frames==0
    add(h,1,v)
    for tick in (True,-1,1,0,1.5):
        with pytest.raises(ValueError):add(h,tick,v)
    assert h.last_observed_tick==1


@pytest.mark.parametrize('bad_fields',[(),(TensorField('a',torch.float32,(1,)),TensorField('a',torch.float32,(1,)))])
def test_bad_field_inventory(bad_fields):
    with pytest.raises(ValueError):ImmutableResourceHistory(source_pin=PIN,tick_period_ns=1,fields=bad_fields,max_retained_bytes=1000)


def test_bad_geometry_and_budget_scalars():
    for name,dtype,sh in [('bad-name',torch.float32,(1,)),('a',torch.float16,(1,)),('a',torch.float32,(0,)),('a',torch.float32,(True,))]:
        with pytest.raises(ValueError):TensorField(name,dtype,sh)
    f=(TensorField('a',torch.float32,(1,)),)
    for kwargs in ({'tick_period_ns':True},{'source_pin':'bad'},{'max_retained_bytes':1},{'max_frames':0},{'max_capture_bytes':0}):
        params=dict(source_pin=PIN,tick_period_ns=1,fields=f,max_retained_bytes=1000);params.update(kwargs)
        with pytest.raises(ValueError):ImmutableResourceHistory(**params)


def test_randomized_reference_exact_payload_and_budget():
    rng=random.Random(1447);h=history(max_retained_bytes=100000,max_frames=256);reference={};seen=set();tick=0
    options=[vec([i,i+1,-0.,i+3]) for i in range(9)]
    for _ in range(200):
        tick+=rng.randint(1,3)
        values={k:options[rng.randrange(len(options))].clone() for k in ('u','v')};add(h,tick,values)
        reference[tick]={k:raw(v) for k,v in values.items()}
        if rng.random()<.30:
            cutoff=tick-rng.randint(0,20);removed=h.discard_before(max(0,cutoff));before=len(reference)
            reference={t:v for t,v in reference.items() if t>=max(0,cutoff)};assert removed==before-len(reference)
        payloads={v for x in reference.values() for v in x.values()};q=h.budget()
        assert h.observed_ticks()==tuple(reference) and q.frames==len(reference) and q.references==2*len(reference)
        assert q.unique_payloads==len(payloads) and q.payload_bytes==sum(map(len,payloads))
        assert q.frame_index_bytes==(8+2*32)*len(reference) and q.blob_index_bytes==(50+8)*len(payloads)
        assert q.retained_logical_bytes==q.header_bytes+q.payload_bytes+q.frame_index_bytes+q.blob_index_bytes
        for t in rng.sample(list(reference),min(3,len(reference))):
            for k,v in reference[t].items():assert raw(h.value(t,k))==v


def test_content_identity_collision_is_not_accepted(monkeypatch):
    import tools.probes.immutable_resource_history as module
    h=history();v=pair([1,2,3,4],[5,6,7,8]);before=h.budget()
    monkeypatch.setattr(module,'_value_digest',lambda _blob:'f'*64)
    with pytest.raises(ValueError,match='nonidentical'):add(h,0,v)
    assert h.budget()==before and h.last_observed_tick is None
    add(h,0,pair([1,2,3,4],[1,2,3,4]));before=h.budget()
    with pytest.raises(ValueError,match='nonidentical'):add(h,1,pair([9,9,9,9],[9,9,9,9]))
    assert h.budget()==before and h.last_observed_tick==0


def test_observed_torch_version_change_rejects_staged_frame(monkeypatch):
    import tools.probes.immutable_resource_history as module
    h=history();v=pair([1,2,3,4],[5,6,7,8]);before=h.budget();original=module._value_digest;done=False
    def change(blob):
        nonlocal done
        if not done:
            done=True;v['v'].fill_(47) # synthetic caller mutation after preflight
        return original(blob)
    monkeypatch.setattr(module,'_value_digest',change)
    with pytest.raises(RuntimeError,match='changed during capture'):add(h,0,v)
    assert h.budget()==before and h.last_observed_tick is None


def test_incremental_budget_matches_full_inventory_after_every_transition():
    import random
    rng=random.Random(8261)
    h=history()
    def exact():
        st=h._state
        payload=sum(len(b.raw) for b in st.blobs.values())
        index=sum(b.index_bytes for b in st.blobs.values())
        refs=sum(st.refcounts.values())
        q=h.budget()
        assert (q.payload_bytes,q.blob_index_bytes,q.references)==(payload,index,refs)
        assert q.frame_index_bytes==8*len(st.frames)+32*refs
        assert q.retained_logical_bytes==payload+index+q.frame_index_bytes+q.header_bytes
        assert refs==sum(len(f.value_digests) for f in st.frames.values())
    for i in range(1,151):
        a=[rng.randrange(7) for _ in range(4)]
        b=a if i%3==0 else [rng.randrange(7) for _ in range(4)]
        add(h,i,pair(a,b))
        exact()
        if i%5==0:
            h.discard_before(max(0,i-rng.randrange(20)))
            exact()
    h.discard_before(151);exact()
    assert h.budget().unique_payloads==0 and h.last_observed_tick==150
