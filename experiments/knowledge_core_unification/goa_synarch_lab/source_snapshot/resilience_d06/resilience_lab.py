"""D06: exact finite dependency-loss cut, detached from actual source authority."""
from dataclasses import dataclass,asdict,replace
from itertools import combinations
from pathlib import Path
import hashlib,json,random
from gy37_pinned import ultimate_core as core
from gy37_pinned.hkb_direct import bind_hkb_read
from gy37_pinned.observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from gy37_pinned.observed_distinct_sources import DistinctSourceIntent
from gy37_pinned.observed_source_resilience import qualify_source_resilience
PIN="6b09da99caf559c328cd14344bf2d66096653dee"
MAX_DOMAINS=16
class Cap(Exception):pass
class Meter:
    def __init__(self,cap):self.cap=cap;self.c={"lineage":0,"producer":0,"independent":0}
    @property
    def work(self):return sum(self.c.values())
    def pay(self,k,n=1):
        if self.work+n>self.cap:raise Cap
        self.c[k]+=n

@dataclass(frozen=True)
class Lineage:
    owner:str;generation:str;context:str;scope_version:str
    # row_id -> all required frame/anchor failure domains, immutable caller declaration.
    rows:tuple[tuple[str,tuple[str,...]],...]

def pins():
    root=Path(__file__).parent/"gy37_pinned";a=json.loads((root/"MANIFEST.json").read_text())
    for z in a:
        b=(root/z["file"]).read_bytes();assert z["commit"]==PIN and hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==z["sha"]
    assert hashlib.sha256((root/"ultimate_core.py").read_bytes()).hexdigest()=="68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998"
    return len(a)+1

def fixture(groups,alts=1):
    n=len(groups);nodes=tuple(f"x{i}"for i in range(n));roles=tuple(core.Role(f"r{i}","N","N",True)for i in range(n))
    facts=[]
    for i,labels in enumerate(groups):
        for lab in labels:
            for a in range(alts):facts.append(core.Fact(f"e{i}:{lab}:{a}","scope",nodes[i],f"r{i}",nodes[(i+1)%n],lab))
    w=core.Map({x:"N"for x in nodes},roles,tuple(facts))
    p=PatternIntent("fixture-owner",w.version,"scope",w.scope_versions.get("scope","none"),tuple(PatternVariable(f"v{i}","N",(x,))for i,x in enumerate(nodes)),tuple(PatternAtom(f"v{i}",f"r{i}",f"v{(i+1)%n}")for i in range(n)))
    return w,DistinctSourceIntent(p,nodes)

def make_lineage(w,q,mode,rng=None):
    rows=[]
    for f in w.facts:
        atom,lab,alt=f.key.split(":")
        if mode=="shared":deps=("frame:global","anchor:"+lab+":"+alt)
        elif mode=="disjoint":deps=("frame:"+lab,"anchor:"+lab)
        elif mode=="redundant":deps=("frame:"+lab+":"+alt,"anchor:"+lab+":"+alt)
        elif mode=="overlap":deps=("frame:"+str((int(atom[1:])+int(lab[1:]))%3),"anchor:"+str((int(lab[1:])+int(alt))%4))
        elif mode=="random":deps=("frame:"+str(rng.randrange(4)),"anchor:"+str(rng.randrange(4)))
        else:raise ValueError(mode)
        rows.append((f.key,deps))
    p=q.pattern;return Lineage(p.owner,p.generation,p.context,p.scope_version,tuple(rows))

def raw_groups(w,q,m=None):
    p=q.pattern;v=dict(zip((x.name for x in p.variables),q.subjects));out=[]
    for a in p.atoms:
        if m:m.pay("independent",len(w.facts))
        rows=[f for f in w.facts if f.scope==p.context and f.subject==v[a.left] and f.role==a.role]
        if len({r.obj for r in rows})>1 and (w.schema[a.role].functional or p.strict_singleton):return None
        g={}
        for f in rows:
            if m:m.pay("independent")
            if f.obj==v[a.right] and (a.source_group is None or f.source==a.source_group):g.setdefault(f.source,[]).append(f.key)
        if not g:return None
        out.append({k:tuple(sorted(v))for k,v in sorted(g.items())})
    return tuple(out)

def actual_groups(q,base,m):
    ed={e.id:e for e in base.current_edges};out=[]
    for slot in base.slots:
        g={}
        for x in slot.eligible_edge_ids:
            m.pay("lineage");e=ed[x];g.setdefault(e.source,[]).append(x)
        out.append({k:tuple(sorted(v))for k,v in sorted(g.items())})
    return tuple(out)

def validate_lineage(w,q,lineage,groups,m):
    p=q.pattern
    if not isinstance(lineage,Lineage) or (lineage.owner,lineage.generation,lineage.context,lineage.scope_version)!=(p.owner,p.generation,p.context,p.scope_version):return None,"stale_or_wrong_lineage"
    if type(lineage.rows)is not tuple:return None,"malformed_lineage"
    d={}
    for pair in lineage.rows:
        m.pay("lineage")
        if type(pair)is not tuple or len(pair)!=2:return None,"malformed_lineage"
        key,ds=pair
        if type(key)is not str or key in d or key not in w.records or w.records[key].scope!=p.context or type(ds)is not tuple or not ds or any(type(x)is not str or not (x.startswith("frame:") or x.startswith("anchor:")) or len(x.split(":",1)[1])==0 for x in ds) or len(set(ds))!=len(ds):return None,"malformed_lineage"
        if not any(x.startswith("frame:")for x in ds) or not any(x.startswith("anchor:")for x in ds):return None,"incomplete_lineage"
        m.pay("lineage",len(ds));d[key]=ds
    eligible={x for g in groups for ids in g.values()for x in ids}
    m.pay("lineage",len(eligible))
    if not eligible<=set(d):return None,"incomplete_lineage"
    if set(d)!=eligible:return None,"foreign_lineage_rows"
    d={k:d[k]for k in sorted(eligible)}
    domains=tuple(sorted({x for ds in d.values()for x in ds}))
    if len(domains)>MAX_DOMAINS:return None,"domain_limit"
    return (d,domains),"ok"

def matching_kuhn(adj,m):
    match={}
    def reach(a,seen):
        for lab in adj[a]:
            m.pay("producer")
            if lab in seen:continue
            seen.add(lab)
            if lab not in match or reach(match[lab],seen):
                match[lab]=a;return True
        return False
    return sum(reach(a,set())for a in range(len(adj)))==len(adj)

def producer(groups,d,domains,m):
    di={x:i for i,x in enumerate(domains)}
    masks={key:sum(1<<di[z]for z in ds) for key,ds in d.items()}
    m.pay("producer",sum(len(ds)for ds in d.values()))
    tried=0
    for k in range(len(domains)+1):
        for loss in combinations(domains,k):
            m.pay("producer",1+len(loss));rm=sum(1<<di[x]for x in loss);adj=[]
            for g in groups:
                labs=[]
                for l,ids in g.items():
                    m.pay("producer")
                    for row in ids:
                        m.pay("producer")
                        if not masks[row]&rm:labs.append(l);break
                adj.append(labs)
            tried+=1
            if not matching_kuhn(adj,m):return k,loss,tried
    raise AssertionError("all nonempty dependency masks lost must remove all rows")

def independent(groups,d,domains,m,kind="dependency"):
    # Literal set removal + independent injective assignment recursion.
    tried=0
    for k in range(len(domains)+1):
        for cut in combinations(domains,k):
            loss=set(cut);m.pay("independent",1+len(cut));adj=[]
            for g in groups:
                labels=[]
                for lab,ids in g.items():
                    m.pay("independent")
                    if kind=="label":
                        if lab not in loss:labels.append(lab)
                    else:
                        keep=False
                        for row in ids:
                            m.pay("independent",len(d[row]))
                            if not any(x in loss for x in d[row]):keep=True
                        if keep:labels.append(lab)
                adj.append(labels)
            order=sorted(range(len(adj)),key=lambda a:(len(adj[a]),a))
            def assign(i,used):
                m.pay("independent")
                if i==len(order):return True
                for l in adj[order[i]]:
                    m.pay("independent")
                    if l not in used and assign(i+1,used|{l}):return True
                return False
            tried+=1
            if not assign(0,set()):return k,cut,tried
    raise AssertionError("no exhaustive cut")

def diagnose(binding,w,q,lineage,cap=2000000):
    before=w.version
    r=qualify_source_resilience(binding,w,q,budget=cap,method="subset_bitset")
    assert w.version==before and r.work_units<=cap and not r.deletion_permitted and not r.write_permitted and not r.empirical_independence
    m=Meter(cap-r.work_units)
    out={"label_status":r.status,"label_minimum":r.minimum_removals,"label_work":r.work_units,"label_verified":r.resilience_independently_verified,
         "dependency_status":"undefined","dependency_minimum":None,"dependency_cut":None,"reason":r.reason,"verified":False}
    try:
        if not r.resilience_independently_verified:
            out["dependency_status"]="deferred" if r.status=="deferred"else "undefined";return out
        g=actual_groups(q,r.allocation,m);raw=raw_groups(w,q,m)
        assert g==raw
        # Independently compare actual GY37 source label cut, raw finite brute oracle.
        labels=tuple(sorted({l for z in raw for l in z}))
        label_ref=independent(raw,{},labels,m,"label")
        assert label_ref[0]==r.minimum_removals
        out["label_oracle_subsets"]=label_ref[2]
        check,reason=validate_lineage(w,q,lineage,g,m)
        if check is None:out["reason"]=reason;return out
        d,domains=check
        # Same actual rows, alternative receipts OR; every row's declared dependencies AND.
        found=producer(g,d,domains,m)
        ref=independent(raw,d,domains,m)
        assert found[:2]==ref[:2]
        out.update(dependency_status="exact_declared_dependency_loss",dependency_minimum=found[0],dependency_cut=found[1],reason="conditional_hypothetical_removal_only",
                   domains=len(domains),producer_subsets=found[2],independent_subsets=ref[2],verified=True)
        return out
    except Cap:
        out.update(dependency_status="deferred",dependency_minimum=None,dependency_cut=None,reason="work_cap",verified=False);return out
    finally:
        out["dependency_work"]=m.work;out["total_work"]=r.work_units+m.work;out["local_cost"]=m.c
        assert out["total_work"]<=cap and w.version==before

def run():
    binding=bind_hkb_read(core.read);source_count=pins();rows=[]
    # identical actual map and all source labels/row IDs; only declared dependencies differ.
    w,q=fixture((("g0","g1","g2","g3"),)*3,2)
    for mode in ("shared","disjoint","overlap","redundant"):
        lin=make_lineage(w,q,mode);r=diagnose(binding,w,q,lin);rows.append(dict(panel="paired",mode=mode,version=w.version,**r))
    # random fresh small actual Maps, eligible allocation supports vary.
    rng=random.Random(2027010269)
    for i in range(32):
        n=rng.randint(2,5);labels=[f"g{j}"for j in range(rng.randint(2,5))]
        groups=tuple(tuple(l for l in labels if rng.random()<.65)or (rng.choice(labels),)for _ in range(n))
        ww,qq=fixture(groups,1+rng.randrange(2));lin=make_lineage(ww,qq,"random",rng);r=diagnose(binding,ww,qq,lin)
        rows.append(dict(panel="random",mode=i,version=ww.version,**r))
    # Stale, foreign, incomplete, duplicate, and true cap boundaries.
    lin=make_lineage(w,q,"redundant")
    for mode,ll in (("missing_row",replace(lin,rows=lin.rows[:-1])),("duplicate",replace(lin,rows=lin.rows+(lin.rows[0],))),("wrong_context",replace(lin,context="outside")),("stale_lineage",replace(lin,generation="old")),("missing_anchor",replace(lin,rows=((lin.rows[0][0],("frame:x",)),)+lin.rows[1:]))):
        r=diagnose(binding,w,q,ll);assert r["dependency_minimum"] is None and r["label_minimum"]==2
        rows.append(dict(panel="adversary",mode=mode,**r))
    full=diagnose(binding,w,q,lin);cap=full["total_work"]-1
    r=diagnose(binding,w,q,lin,cap);assert r["dependency_minimum"]is None and r["dependency_status"]=="deferred";rows.append(dict(panel="adversary",mode="one_under_cap",cap=cap,**r))
    r=diagnose(binding,w,q,lin,4);assert r["label_minimum"]is None and r["dependency_minimum"]is None;rows.append(dict(panel="adversary",mode="low_cap",cap=4,**r))
    ww=w.revise(retract=(w.facts[0].key,));r=diagnose(binding,ww,q,lin);assert r["label_minimum"]is None and r["dependency_minimum"]is None;rows.append(dict(panel="adversary",mode="stale_map",**r))
    wm,qm=fixture((("g0",),(),("g1",)),1);r=diagnose(binding,wm,qm,make_lineage(wm,qm,"disjoint"));assert r["label_minimum"]is None and r["dependency_minimum"]is None;rows.append(dict(panel="adversary",mode="missing_observation",**r))
    return dict(pin=PIN,pinned_files=source_count,cases=rows)
if __name__=="__main__":
    r=run();Path("result.json").write_text(json.dumps(r,indent=2));print([(x["mode"],x["label_minimum"],x["dependency_minimum"],x["total_work"])for x in r["cases"]if x["panel"]!="random"])
