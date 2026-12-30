#!/usr/bin/env python3
"""Fresh R15 reserve with fully deranged FIT initial-support statistic only."""
import adaptive_family_geometry as R
Original=R.Family
class ReserveFamily(Original):
 def __init__(self,name,seed,init):
  if name=='deranged_poly':
   # Exact same rotation used by the writer in the first FIT phase.
   init=[dict(r,y=init[(i+1)%len(init)]['y'])for i,r in enumerate(init)]
  super().__init__(name,seed,init)
if __name__=='__main__':
 R.Family=ReserveFamily;R.SEEDS=(6881,6907);R.main()
