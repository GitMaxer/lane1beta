from dataclasses import replace
from goa_api import *
# Explicit typed data, same-case observations, no remote access.
names=tuple("abcde")
rows=tuple(Fact(f"{i}{j}","scope",i,"compatible",j,True,"fixture") for i,j in itertools.combinations(names,2) if (i,j) not in (("a","b"),("a","c")))
snap=Snapshot("local",tuple((x,"item") for x in names),(Role("compatible","item","item",symmetric=True),),rows)
r=Request(snap.owner,snap.version,"scope","case",Task.CLIQUE,roles=("compatible",),candidates=names)
for task in (Task.CLIQUE,Task.PLEX,Task.QUASI):
    q=replace(r,task=task);out=dispatch(snap,q)
    assert verify_group_receipt(snap,q,out)
    print(task.value,out.status,out.values,"unknown",out.unknown,"work",dict(out.work))
# Synthetic current sensor supplied by caller: declares positive, but no production proof.
def sensor(source,req,x,y):
    return Observation(source,req.owner,req.version,req.context,req.case_id,req.roles[0],x,y,"epoch",P)
policy=SourcePolicy("epoch",(("src1","root1"),("src2","root2")))
obs=dispatch(snap,replace(r,task=Task.OBSERVE),Budget(measurements=4),policy=policy,measure=sensor,sources=("src1","src2"))
after=dispatch(snap,r,proposal=obs.proposal,policy=policy)
assert verify_group_receipt(snap,r,after,obs.proposal,policy)
print("observe",obs.status,"attempts",[(x.subject,x.object,x.status) for x in obs.attempts],dict(obs.work))
print("proposal group",after.status,after.values,"authority unchanged",dispatch(snap,r).values)
