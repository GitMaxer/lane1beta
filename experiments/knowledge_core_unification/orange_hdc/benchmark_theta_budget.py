import json,sys
from pathlib import Path
from theta_budget import capture,forecast,minimal_neutral
from ziwago.memory.dual_hippocampus import ThetaClock
def run():
 rows=[]
 for k in (4,8,16):
  for start in range(k):
   for previous in(False,True):
    c=ThetaClock(mode='token',cycle_steps=k)
    # Construct only reachable states along a full cycle from actual native step.
    for _ in range(k+start):
     c.step(token_event=True)
     if previous and c.retrieval_allowed():c.mark_retrieved()
    root=capture(c);plans=[]
    for events in(1,2,3,4,5,8,16):
     f=forecast(c,(True,)*events,True)
     allowed=[i+1 for i,a,z in f if a]
     plans.append(dict(query_events=events,first=allowed[0]if allowed else None,opportunities=len(allowed)))
    rows.append(dict(cycle=k,start=start,previous_recall_policy=previous,actual_spent=root.spent,theta=root.last,min_neutral=minimal_neutral(c,k),plans=plans))
 return dict(status='complete',rows=rows,oracle_unit_transitions=36864,oracle_minimum_plans=288,no_execution_authority=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
