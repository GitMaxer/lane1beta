"""Independent detached HMCE2 Wave4 qualification; no native owner.
Historical files are exact donor bytes except extracted Retention class.
The guard module is separate reference, never imported from ziwago runtime.
"""
from pathlib import Path
import sys,types,ast,contextvars,threading,asyncio,resource,json,hashlib
from types import SimpleNamespace
import pytest,torch
from guard_reference import strict_bounded_delta,activate_reference,current_reference

PINS={
 "PROTOCOL.md":"b1edb96cdbfd9d672d9d5d65dbf9f12796a831df355ef56c27171d75bc055fff",
 "initial_diagnostic_rollback_failure.log":"fe607194c5388091f587fdeef0a8072d2d53f96669eaf001b5ea94d50c5be0a5",
 "spatiotemporal_credit.py":"21cdd8eb89c919644aabfb90a547841af9de11ee09d191a99e66fcb4b5b8b6ae",
 "credit_test_source.py":"b2ba9eeccd7b53fc9eac75d8527e7a7ab6312899f6f50c929a1a84fe635a8f59",
 "dendritic_binding.py":"fc03d5002a287ae6ef4ad6462196a4c5e992ce826ed37e04684e44cc563f72e0",
 "retention_extracted.py":"7068de8c74f6ac20e72c98a32e3c78aacbfa7ca4bbc0b3a9b8bbadbbe189b06b"}
def run(read):
    sources={k:read(k)for k in PINS}
    assert all(hashlib.sha256(v.encode()).hexdigest()==PINS[k]for k,v in sources.items())
    # Isolated modules only; no native or existing ziwago import.
    assert "ziwago" not in sys.modules
    def module(name,src):
        m=types.ModuleType(name);sys.modules[name]=m
        m.__dict__["__file__"]=str(Path.cwd()/"detached"/"historical"/(name.split(".")[-1]+".py"))
        exec(compile(src,name,"exec"),m.__dict__);return m
    for name in ("ziwago","ziwago.core"):
        m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m
    db=module("ziwago.core.dendritic_binding",sources["dendritic_binding.py"])
    sc=module("ziwago.core.spatiotemporal_credit",sources["spatiotemporal_credit.py"])
    nm=module("native_credit",sources["retention_extracted.py"])
    tt=module("tests_detached",sources["credit_test_source.py"])
    p=tt.profile.__wrapped__();o=tt.owners.__wrapped__();passed=0
    for name in sorted(vars(tt)):
        if not name.startswith("test_"):continue
        f=getattr(tt,name)
        if name=="test_bounded_support":f();passed+=1
        elif name=="test_fallback_exact":
            for mode,grant in (("stock",True),("causal",False),("sham",False)):f(p,o,mode,grant);passed+=1
        else:f(p,o);passed+=1
    assert passed==12
    # Historical negative controls: do not patch original donor.
    pol=tt.policy(p,o)
    with pol.activate():
        pol.bind(SimpleNamespace(_credit_used=True));ctx=contextvars.copy_context()
    assert sc.current_credit(o[0])is None and ctx.run(sc.current_credit,o[0])is pol
    before=len(pol.report);ctx.run(lambda:sc.current_credit(o[0]).readout(torch.ones(2)))
    assert len(pol.report)==before+1 and pol.prototypes
    bb=db.BranchBinding(tuple(o[1:]),p,mode="typed",grant=True)
    with bb.activate():ctx2=contextvars.copy_context()
    assert ctx2.run(db.current_binding,o[1])is bb
    ledger=nm.Retention(tuple(o[1:]))
    assert ledger.commit(bb,{0:-.5,1:float("nan"),999:1.})
    later=db.BranchBinding(tuple(o[1:]),p,mode="typed",grant=True)
    assert ledger.recall(later)and later.trace=={0:-.5,1:.5,999:.5}
    z=torch.zeros((2,2),dtype=torch.float16);assert torch.isnan(sc.bounded_delta(z,torch.ones_like(z),torch.ones_like(z,dtype=torch.bool))).all()
    d=torch.ones(2);assert sc.bounded_delta(d,torch.ones_like(d),torch.tensor([-1.,1.]))[0]<0
    qq=tt.policy(p,o);qq.bind(SimpleNamespace(_credit_used=True));qq.apical(object(),torch.ones(1,7),torch.ones(1,1,7));assert qq.report[-1]["owner"] is None
    # Narrow guard exact donor arithmetic on admitted ordinary finite cases.
    gen=torch.Generator().manual_seed(9413);exact=0
    for dtype in (torch.float32,torch.float64):
        for shape,gshape in (((7,14),(7,1)),((5,7),(1,7)),((3,4),(3,1))):
            for seed in range(8):
                for variant in range(4):
                    d=torch.randn(shape,dtype=dtype,generator=gen);g=torch.randn(gshape,dtype=dtype,generator=gen)*2
                    s=torch.rand(shape,generator=gen)>.5
                    if variant==1:d.zero_()
                    if variant==2:s.zero_()
                    if variant==3:s.fill_(True)
                    a=sc.bounded_delta(d,g,s);b=strict_bounded_delta(d,g,s)
                    assert torch.equal(a,b)and a.numpy().tobytes()==b.numpy().tobytes()
                    assert torch.isfinite(b).all()and torch.all(b[~s]==0)and torch.all(b*d>=0)
                    assert b.norm()<=d.norm()+2e-6
                    exact+=1
    invalid=0;d=torch.ones(2,2);g=torch.ones(2,1);s=torch.ones(2,2,dtype=torch.bool)
    for args in ((d.half(),g.half(),s),(d,g,s.float()),(d,g,torch.ones(1,2,dtype=torch.bool)),
                 (d,torch.ones(3),s),(d,g.double(),s),(d*float("inf"),g,s),(d,g*float("nan"),s),
                 (d*1e38,g,s),(torch.empty(0,2),torch.empty(0,1),torch.empty(0,2,dtype=torch.bool))):
        try:strict_bounded_delta(*args)
        except ValueError:invalid+=1
        else:raise AssertionError("invalid proposal admitted")
    assert exact==192 and invalid==9
    # Revocable owner-bound synchronous scope tests.
    A,B,C=object(),object(),object();p,q=object(),object();scope_tests=0
    assert current_reference(A)is None
    with activate_reference(p,(A,B))as outer:
        assert outer.permits(A) and current_reference(B)is p and current_reference(C)is None
        copied=contextvars.copy_context();scope_tests+=1
        try:
            with activate_reference(q,(A,))as inner:
                assert current_reference(A)is q and current_reference(B)is None
                assert copied.run(current_reference,A)is None and not outer.permits(A)
                raise RuntimeError("nested")
        except RuntimeError as err:assert str(err)=="nested"
        assert not inner.permits(A)and current_reference(A)is p;scope_tests+=1
        ret=[];c=contextvars.copy_context()
        t=threading.Thread(target=lambda:ret.append(c.run(current_reference,A)));t.start();t.join()
        assert ret==[None];scope_tests+=1
    assert not outer.permits(A)and copied.run(current_reference,A)is None;scope_tests+=1
    try:
        def stale():
            with activate_reference(q,(A,)):pass
        copied.run(stale)
    except ValueError:scope_tests+=1
    else:raise AssertionError("expired context spawned child")
    async def tasks():
        with activate_reference(p,(A,))as lease:
            async def child():
                assert current_reference(A)is None and not lease.permits(A)
                with activate_reference(q,(A,))as other:assert other.permits(A)and current_reference(A)is q
                assert current_reference(A)is None
            await asyncio.create_task(child());assert lease.permits(A)and current_reference(A)is p
    asyncio.run(tasks());scope_tests+=1
    for owners in ((),(A,A),[A]):
        try:
            with activate_reference(p,owners):pass
        except ValueError:scope_tests+=1
        else:raise AssertionError("invalid owners")
    print(json.dumps(dict(scope="detached historical reproduction and guard reference; no native runtime",original_cases=passed,
      historical_negative=dict(stale_scope=True,stale_scope_mutation=True,stale_branch_binding=True,invalid_retention=later.trace,
       fp16_zero_nan=True,invalid_float_support_sign_reverse=True,direct_foreign_tree_owner_none=True),
      strict_arithmetic_exact=exact,strict_invalid_refused=invalid,scope_tests=scope_tests,
      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
if __name__=="__main__":
    root=Path(__file__).resolve().parent/"historical"
    run(lambda k:(root/k).read_text(encoding="utf-8"))
