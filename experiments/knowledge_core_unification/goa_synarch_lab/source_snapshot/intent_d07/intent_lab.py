import json,random,hashlib,math
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from intent_qualifier import *
FAMILIES=tuple(dict.fromkeys(s.family for s in SPECS))
SEEDS=(2027010271,2027010272)
def cue(rng):return rng.normal(size=64).astype(np.float32).tobytes()
def base(family):
    # All fields available to every task: absence/presence of tools cannot leak hidden purpose.
    return PartialIntent(family=family,role_arity=1 if family=="typed"else None,
                         symmetric_nonfunctional=True if family in ("group","candidate")else None,available=ALL_REQ)

def process(q,task):
    questions=[];comparisons=0
    for _ in range(12):
        d=qualify(q);comparisons+=d.comparisons
        assert not d.execution_permitted and not d.authority_write_permitted
        if d.status!="clarify":
            return dict(status=d.status,task=d.task,correct=d.status=="qualified" and d.task==task,questions=questions,comparisons=comparisons)
        questions.append(d.field);q=provide(q,d,task)
    raise AssertionError("unresolved clarification loop")

def run(seed,shift):
    rng=np.random.default_rng(seed);py=random.Random(seed);rows=[]
    for family in FAMILIES:
        tasks=[s.task for s in SPECS if s.family==family]
        for world in range(16):
            raw=cue(rng);signature=hashlib.sha256(raw+f"graph:{seed}:{family}:{world}".encode()).hexdigest()
            q=base(family)
            # Exact identical 64D cue and graph, all alternative objectives, balanced.
            # Geometry-only control has no discriminator; choose first FIT-balanced task.
            for task in tasks:
                s=BY_TASK[task]
                alias=process(q,task);assert alias["correct"]
                rows.append(dict(panel="alias",family=family,world=world,cue_graph=signature,task=task,
                                 geometry_control=tasks[0],geometry_correct=task==tasks[0],explicit_tag=process(replace(q,tag=task),task),qualified=alias))
                # Mixed partial requests with explicit tags protected; when fields supplied,
                # they are user-stated, not model-inferred from target/cue.
                mode=py.choices(("explicit","output","structure","missing"),weights=(4,3,2,1) if not shift else (2,2,4,2))[0]
                z=q
                if mode=="explicit":z=replace(z,tag=task)
                elif mode=="output":z=replace(z,output=s.output,restriction=s.restriction if py.random()<.5 else None)
                elif mode=="structure":
                    if task=="path" and py.random()<.5:z=replace(z,role_arity=3)
                    elif task in ("plex2","quasi80") and py.random()<.5:z=replace(z,restriction=s.restriction)
                elif mode=="missing":
                    z=replace(z,tag=task,available=z.available-{py.choice(s.requires)})
                first=qualify(z);after=process(z,task);assert after["correct"]
                rows.append(dict(panel="mix",family=family,world=world,cue_graph=signature,task=task,mode=mode,first_status=first.status,qualified=after))
    return rows

def adversaries():
    cases=[
      ("wrong_tag_output",replace(base("typed"),tag="lookup",output="fixed_path")),
      ("wrong_family",replace(base("pattern"),tag="clique")),
      ("lookup_wrong_arity",replace(base("typed"),tag="lookup",role_arity=2)),
      ("directed_clique",replace(base("group"),tag="clique",symmetric_nonfunctional=False)),
      ("rank_stale_chart",replace(base("candidate"),tag="rank",available=ALL_REQ-{"chart_current"},invalid=frozenset({"chart_current"}))),
      ("observe_stale_sensor",replace(base("candidate"),tag="observe",available=ALL_REQ-{"sensor_current"},invalid=frozenset({"sensor_current"}))),
      ("stale_scope",replace(base("typed"),tag="lookup",available=ALL_REQ-{"scope_current"},invalid=frozenset({"scope_current"}))),
      ("invalid_bool_arity",replace(base("typed"),tag="lookup",role_arity=True)),
      ("unknown_tag",replace(base("typed"),tag="guessed_semantic")),
      ("conflicting_inventory",replace(base("typed"),tag="lookup",invalid=frozenset({"source_current"}))),
      ("wrong_hypothesis_policy",replace(base("group"),tag="plex2",restriction="global_unknown_density"))
    ]
    out=[]
    for name,q in cases:
        d=qualify(q);assert d.status=="refused";out.append(dict(case=name,decision=asdict(d)))
    return out

if __name__=="__main__":
    result={"panels":[{"seed":s,"rows":run(s,i>0)}for i,s in enumerate(SEEDS)],"adversarial":adversaries()}
    Path("result.json").write_text(json.dumps(result,indent=2))
    print([(x["seed"],len(x["rows"]))for x in result["panels"]])
