"""Generate incomplete typed Maps. Held answers live only in external tuples."""
import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from hkb import Fact, Role, Map
from hkb.semantic import Query, View
from .prepare import DATA, FIELDS


@dataclass(frozen=True)
class Split:
    world: Map
    view: View
    train: tuple
    cal: tuple
    test: tuple
    cal_labels: tuple
    test_labels: tuple
    groups: tuple


def synthetic(size, seed):
    if size not in (1000,5000,10000):
        raise ValueError(size)
    rng = np.random.default_rng(seed)
    vocabulary = rng.permutation(128)
    pools = (vocabulary[:64], vocabulary[64:88], vocabulary[88:])
    # All subjects in a scope have distinct answers, but choice has no occupancy constraint.
    inputs = tuple("x"+str(j) for j in range(10))
    outputs = tuple("y"+str(j) for j in range(7))
    schema = [Role("link","item","object"), Role("sensor","item","sensor"),
              Role("zone","object","zone")]
    schema += [Role(k, "item" if j < 6 else "sensor","bit") for j,k in enumerate(inputs)]
    schema += [Role(k,"object","bit") for k in outputs]
    view = View("link", tuple((x,) if j<6 else ("sensor",x) for j,x in enumerate(inputs)),
                tuple((y,) for y in outputs))
    entities = {"b0":"bit","b1":"bit", **{f"z{i}":"zone" for i in range(4)}}
    obs, qs, ys = [], [[],[],[]], [[],[],[]]
    scopes = [[],[],[]]
    count = size//200
    for i in range(count):
        scope = f"g/{seed}/{i}"
        part = 0 if i<count*2//5 else 1 if i<count*3//5 else 2
        scopes[part].append(scope)
        def new(kind):
            name = rng.bytes(12).hex()
            entities[name] = kind
            return name
        def put(subject, role, value):
            obs.append(Fact(f"{subject}.{role}",scope,subject,role,value,f"{scope}/{role}"))
        objects = tuple(new("object") for _ in range(10))
        ids = rng.choice(pools[part],10,replace=False)
        for obj, code in zip(objects,ids):
            bits = [(int(code)>>j) & 1 for j in range(7)]
            for k,bit in zip(outputs,bits):
                put(obj,k,f"b{bit}")
            put(obj,"zone",f"z{rng.integers(4)}")
        for j in rng.permutation(10):
            item, sensor = new("item"), new("sensor")
            put(item,"sensor",sensor)
            # Invert the triangular forward map so available target profiles are
            # disjoint between splits. The reader never receives this equation.
            bits = [(int(ids[j])>>k) & 1 for k in range(7)]
            values = list(np.bitwise_xor.accumulate(bits)) + list(rng.integers(2,size=3))
            for k,(role,x) in enumerate(zip(inputs,values)):
                put(item if k<6 else sensor,role,f"b{x}")
            if part == 0:
                put(item,"link",objects[j])
            qs[part].append(Query(scope,item,objects))
            ys[part].append(objects[j])
    assert len(obs)+len(qs[1])+len(qs[2]) == size
    return Split(Map(entities,tuple(schema),tuple(obs)),view,*map(tuple,qs),
                 tuple(ys[1]),tuple(ys[2]),tuple(map(tuple,scopes)))


def external(target, fold):
    if sha256(DATA.read_bytes()).hexdigest() != "04395dfaa7a091274604773baa82a0d367e8391150c55aa28026cfb7a3bf1ba8":
        raise ValueError("unexpected WALS subset")
    ranges = {"83A":3,"85A":5,"86A":3,"88A":6,"89A":4,"90A":7}
    if fold not in range(5) or target not in ranges:
        raise ValueError("unknown fold or task")
    with DATA.open(encoding="utf-8",newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r[target] and
                sum(bool(r[k]) for k in FIELDS if k!=target)>=3]
    counts = Counter(r["family"] for r in rows)
    sizes, assignment = [0]*5, {}
    for family in sorted(counts, key=lambda x:(-counts[x],x)):
        k = sizes.index(min(sizes))
        sizes[k] += counts[family]
        assignment[family] = k
    candidates = tuple(f"{target}-{j}" for j in range(1,ranges[target]+1))
    view = View(target,tuple((r,) for r in FIELDS if r!=target),classes=candidates)
    roles = tuple(Role(r,"language",r) for r in FIELDS)
    entities = dict.fromkeys(candidates,target)
    obs, qs, labels, groups = [], [[],[],[]], [[],[],[]], [set(),set(),set()]
    for row in rows:
        layer = assignment[row["family"]]
        part = 2 if layer==fold else 1 if layer==(fold+1)%5 else 0
        groups[part].add(row["family"])
        who = row["language"]
        entities[who] = "language"
        scope = "WALS"
        for k in FIELDS:
            if not row[k] or (k==target and part!=0):
                continue
            obj = k+"-"+row[k]
            entities[obj] = k
            obs.append(Fact(who+"."+k,scope,who,k,obj,"WALS"))
        qs[part].append(Query(scope,who,candidates))
        labels[part].append(target+"-"+row[target])
    return Split(Map(entities,roles,tuple(obs)),view,*map(tuple,qs),
                 tuple(labels[1]),tuple(labels[2]),tuple(tuple(sorted(s)) for s in groups))
