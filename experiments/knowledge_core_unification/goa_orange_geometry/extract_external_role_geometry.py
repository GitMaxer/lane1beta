"""Extract only acceleration descriptors from the two pinned official archives."""
import argparse
from pathlib import Path
from .external_role_geometry import load_mhealth,load_pamap2,cohort_hash,write_cohorts

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',required=True,type=Path);p.add_argument('--pamap2',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    c={'mhealth':load_mhealth(a.mhealth),'pamap2':load_pamap2(a.pamap2)}
    write_cohorts(a.output,c);print(cohort_hash(c),{k:len(v.actor)for k,v in c.items()},flush=True)
