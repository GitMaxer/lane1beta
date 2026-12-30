import json,sys
from pathlib import Path
from ziwago.memory.dual_hippocampus import ThetaClock
from theta_budget import minimal_neutral
from predecision_theta_budget import plan
def run():
 rows=[]
 for period in(4,8,16):
  for start in range(period):
   for previous in(False,True):
    c=ThetaClock(mode='token',cycle_steps=period)
    for _ in range(period+start):
     c.step(token_event=True)
     if previous and c.retrieval_allowed():c.mark_retrieved()
    one=minimal_neutral(c,period);two=plan(c,(True,True),period);four=plan(c,(True,)*4,period)
    rows.append(dict(period=period,start=start,previous=previous,old_first=one,two=two,four=four))
 return dict(status='complete',rows=rows,no_execution_authority=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
