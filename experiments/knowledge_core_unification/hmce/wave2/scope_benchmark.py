"""Explicit envelope grammar (not broad language generalization).
Train/cal topics disjoint. Held nested envelope combinations not observed."""
import json
from dataclasses import asdict
from span_scope import ScopeRow,ScopeAtlas

# Independently annotated raw envelope patterns. Markers are learned from
# source spans, not built into ScopeAtlas. Some forms are controlled markup,
# others natural quotation/conditional forms; no complete parser claim.
FORMS=(
 ("negated","not that ",";"),
 ("conditional","if "," then"),
 ("quoted","«","»"),
 ("uncertain","perhaps [","]"),
 ("asserted","confirmed: ","."),
 ("mentioned","term ‘","’"),
 ("quoted","「","」"),
 ("conditional","если "," то"),
)
def build():
    rows=[]
    for j,(kind,l,r) in enumerate(FORMS):
        items=("the river flows","a lamp glows","the box is full","a bird sings")
        for i,c in enumerate(items):
            raw=(l+c+r).encode();a=len(l.encode());b=a+len(c.encode())
            rows.append(ScopeRow(f"{j}/{i}",f"{j}/{i}","fit" if i<2 else "cal",raw,0,a,b,len(raw),kind))
    return ScopeAtlas(rows)
def panel():
    positives=[
      ("not that a sensor detected light; confirmed: the lamp is lit.",("negated","asserted")),
      ("if «the patient receives the object» then",("conditional","quoted")),
      ("perhaps [not that a procedure is mandatory;]",("uncertain","negated")),
      ("term ‘if’",("mentioned",)), # literal 'if' without qualified opening whitespace
      ("если 「東京の公園」 то",("conditional","quoted")),
      ("«perhaps [a bridge joins several routes]»",("quoted","uncertain")),
      ("confirmed: the device functions.",("asserted",)),
      ("not that «the archive proves this»;",("negated","quoted")),
    ]
    bad=[
      "if the structure collapses", # no closure
      "perhaps [«a device]", # crossing
      "«a marker is missing",
      "a legend is never true", # unlearned scope form
      "one should not only classify but also measure", # unlearned form
      "not that ;", # empty claim
    ]
    return positives,bad
def run():
    a=build();good,bad=panel();rows=[];correct=refuse=0
    for raw,expected in good+[(x,()) for x in bad]:
        r=a.compile(raw.encode());found=tuple(s.kind for s in r["spans"])
        ok=(found==expected and r["status"]=="candidate") if expected else r["status"]!="candidate"
        correct+=bool(expected and ok);refuse+=bool(not expected and ok)
        rows.append(dict(raw=raw,expected=expected,ok=ok,result={**r,"spans":[asdict(s) for s in r["spans"]]}))
    return dict(scope="bounded independently annotated envelope grammar, not general syntax",correct=correct,positive=len(good),refused=refuse,unsupported=len(bad),rows=rows)
if __name__=="__main__":print(json.dumps(run(),ensure_ascii=False,indent=2,sort_keys=True))
