import base64,copy,hashlib,unittest
from dataclasses import replace
import numpy as np
from trajectory import Episode,Plasticity,Bank,digest
from blue_archive import extract,tensor
from trajectory_audit import run_arm

P=(("stamped","filed","sealed"),("filed","sealed","stamped"))
def fixture(reverse_second=False):
    items=[]
    for t in range(3):
        for g in range(2):
            for r,role in enumerate(("giver","receiver")):
                for a,path in enumerate(P):
                    for j in range(2):
                        key=f"{t}:{g}:{r}:{a}:{j}"
                        x=np.zeros((5,12));x[0,2]=.05*(2*j-1);x[0,3]=.1*(2*r-1)
                        for i in range(4):
                            delta=np.zeros(12);delta[0]=(2*a-1)*(.18+.02*i)*( -1 if reverse_second and g else 1)
                            delta[1]=.03*(2*r-1)
                            x[i+1]=x[i]+delta
                        items.append(Episode("synthetic-fixture",digest(["doc",key]),digest(["source",key]),(f"entity{2*g}",f"entity{2*g+1}"),role,path,t,(1,2,3,4,5),x))
    return tuple(items)

def rec(v):
    a=np.asarray(v,dtype="<f4");b=a.tobytes()
    return dict(shape=list(a.shape),dtype="float32",sha256=hashlib.sha256(b).hexdigest(),b64=base64.b64encode(b).decode())

def archive_fixture():
    text="Jack gave to Emma then stamped, filed, sealed."
    raw=text.encode()
    def span(role,literal):
        start=raw.index(literal.encode());return dict(role=role,literal=literal,start=start,end=start+len(literal.encode()))
    steps=[span(f"step-{i}",v) for i,v in enumerate(P[0])]
    occ=[span("giver","Jack"),span("receiver","Emma")]
    case=dict(key="source",prompt=text,prompt_ids=[1,2,3,4,5,6,7,8],split="train",template=0,source_role="giver")
    decl=dict(source_id="source",revision=0,prompt=text,raw_sha256=hashlib.sha256(raw).hexdigest(),split="train",template=0,requested_role="giver",status="witnessed",occurrences=occ)
    path=dict(source_id="source",scope="x|route:"+"/".join(P[0]),steps=steps)
    g=dict(binding="position",role="giver",path_scope=path["scope"],source_ids=case["prompt_ids"],step_ids={f"step-{i}":[4+i] for i in range(3)},span_ids={"giver":[1],"receiver":[3]},operator_sha="b"*64)
    panel=dict(stage="panel",tag="post-A",mode="position",owner_after="owner",key="source",split="train",role="giver",
               scoped=[dict(stage="scoped_cleanup",source="source",geometry=g),dict(stage="scoped_selected_row",source="source",row=1,authority=True),dict(stage="scoped_apical",source="source",row=1,trace_status="unique")],
               actual=dict(physical_ticks=5),events=[dict(stage="physical",tick=961+i,before=960+i,mesh=rec([i,i+1])) for i in range(5)])
    return panel,case,decl,path

class Tests(unittest.TestCase):
    def test_synthetic_source_gain_and_hold(self):
        eps=fixture();r=run_arm(eps)
        for key in ("wrapper","entity_fold0","entity_fold1"):
            h=r[key]["hold"]
            self.assertTrue(h["admitted"],key)
            self.assertEqual(h["coverage"],1 if key=="wrapper" else 0)
            self.assertLess(h["metrics"]["source"]["roll"],.5*h["metrics"]["persistence"]["roll"])
            if key!="wrapper":self.assertEqual(h["effective"]["roll"],h["metrics"]["persistence"]["roll"])
            self.assertTrue(r[key]["replay_exact"])
        self.assertTrue(r["continual"]["transaction"]["promoted"])
        self.assertEqual(r["continual"]["hold"]["coverage"],1)

    def test_negative_update_atomic_and_reserves_rejected_docs(self):
        eps=fixture(True);g=sorted({e.group for e in eps})
        by=lambda t,i:tuple(e for e in eps if e.template==t and e.group==g[i])
        b=Plasticity(by(0,0),by(1,0));before=b.bank
        r=b.update(by(0,1),by(1,1))
        self.assertFalse(r["promoted"]);self.assertIs(b.bank,before);self.assertEqual(b.version,0)
        with self.assertRaises(ValueError):b.hold(by(2,1),disjoint_entities=True)
        # Previously exposed, rejected-group shadow; not unseen-entity hold.
        hold=b.hold(by(2,1))
        self.assertGreater(hold["metrics"]["source"]["roll"],hold["metrics"]["persistence"]["roll"])
        self.assertEqual(hold["coverage"],0)
        self.assertEqual(hold["effective"]["roll"],hold["metrics"]["persistence"]["roll"])
        with self.assertRaises(ValueError):b.hold(by(0,1))
        cp=b.checkpoint();re=Plasticity.replay(cp,cp["sha256"])
        with self.assertRaises(ValueError):re.hold(by(1,1))

    def test_no_hold_fitting_and_checkpoint_tamper(self):
        eps=fixture();fit=tuple(e for e in eps if e.template==0);cal=tuple(e for e in eps if e.template==1);held=tuple(e for e in eps if e.template==2)
        b=Plasticity(fit,cal);cp=b.checkpoint();pin=cp["sha256"]
        b.hold(held);b.hold([replace(e,state=e.state*100) for e in held])
        self.assertEqual(b.checkpoint()["sha256"],pin)
        cp["payload"]["fit"][0]["state"][0][0]=42;cp["sha256"]=digest(cp["payload"])
        with self.assertRaises(ValueError):Plasticity.replay(cp,pin)

    def test_leaks_and_foreign(self):
        eps=fixture();f=tuple(e for e in eps if e.template==0);c=tuple(e for e in eps if e.template==1)
        with self.assertRaises(ValueError):Plasticity(f,[replace(c[0],document=f[0].document),*c[1:]])
        with self.assertRaises(ValueError):Plasticity(f,[replace(c[0],cohort="foreign"),*c[1:]])
        b=Plasticity(f,c)
        with self.assertRaises(ValueError):b.hold(tuple(e for e in eps if e.template==2),disjoint_entities=True)
        with self.assertRaises(ValueError):f[0].state.flags.writeable=True

    def test_persistence_on_static_and_unknown(self):
        eps=[replace(e,state=np.tile(e.state[0],(5,1))) for e in fixture()]
        f=tuple(e for e in eps if e.template==0);c=tuple(e for e in eps if e.template==1)
        b=Plasticity(f,c);self.assertFalse(b.accepted)
        z=f[0].state[0];np.testing.assert_equal(b.bank.hop(z,0,"giver",("foo","bar","baz"),"source"),z)

    def test_closed_loop_uses_only_initial_frame(self):
        eps=fixture();fit=tuple(e for e in eps if e.template==0)
        bank=Bank(fit);e=next(e for e in eps if e.template==2)
        one,roll=bank.predict(e,"source")
        changed=e.state.copy();changed[1:]+=5
        a,b=bank.predict(replace(e,state=changed),"source")
        np.testing.assert_array_equal(roll,b)
        self.assertNotEqual(float(np.linalg.norm(one-a)),0.)
        opposite=replace(e,path=P[1] if e.path==P[0] else P[0])
        self.assertGreater(float(np.linalg.norm(bank.predict(opposite,"source")[1]-roll)),.01)

    def test_archive_fixture_target_fields_not_used(self):
        p,c,d,a=archive_fixture()
        e,shape=extract(p,c,d,a,"position","owner",960,"a"*64)
        self.assertEqual(shape,(2,));self.assertEqual(e.path,P[0]);self.assertEqual(e.ticks,(961,962,963,964,965))
        c["response_ids"]=[999];p["expected"]=[123];p["actual"]["decision_ids"]=[456];p["ranks"]=[{"winner":4}]
        f,_=extract(p,c,d,a,"position","owner",960,"a"*64)
        self.assertEqual(e.source_pin,f.source_pin);np.testing.assert_equal(e.state,f.state)

    def test_archive_tamper_and_missing_frames(self):
        for variant in ("bytes","bpe","ticks","owner","witness","tensor","path"):
            p,c,d,a=archive_fixture()
            if variant=="bytes":c["prompt"]+="!"
            elif variant=="bpe":p["scoped"][0]["geometry"]["step_ids"]["step-1"]=[1]
            elif variant=="ticks":p["events"][2]["tick"]+=1
            elif variant=="owner":p["owner_after"]="foreign"
            elif variant=="witness":p["scoped"][1]["authority"]=False
            elif variant=="tensor":p["events"][0]["mesh"]["sha256"]="0"*64
            else:a["steps"].reverse()
            with self.assertRaises(ValueError,msg=variant):extract(p,c,d,a,"position","owner",960,"a"*64)

if __name__=="__main__":unittest.main()
