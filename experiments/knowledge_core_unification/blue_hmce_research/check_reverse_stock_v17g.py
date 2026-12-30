#!/usr/bin/env python3
"""Exact detached reverse schedule and isolated independent teacher/scoring table."""
import argparse,json,collections
from pathlib import Path
from run_reverse_stock_v17g import RD,ENG,FIXED,build_panel,fixed_B_extended,fixed_A_reverse,require,H
from salience_fixture_v9 import Fixture

def preflight(repo,assets):
 f=Fixture(repo,assets/'data/gpt2',seed=FIXED);p=build_panel(f.tokenize);r=json.loads((ENG/'results_v17/source_registry.json').read_text());require(p.source_registry_sha==r['source_registry_sha'] and dict(p.groups)=={k:tuple(v)for k,v in r['groups'].items()},'exact frozen original literal registry');B=[list(fixed_B_extended(p,w))for w in range(1,7)];A=[list(fixed_A_reverse(p,w))for w in (1,2,3)];require(set(collections.Counter(sum(B,[])).values())=={12}and set(collections.Counter(sum(A,[])).values())=={6} and set(sum(B,[]))==set(p.Btrain)and set(sum(A,[]))==set(p.groups['A_train']),'independent balanced B192 A96 training only');return dict(seed=FIXED,registry=p.source_registry_sha,sources=len(p.sources),B_schedule=B,A_schedule=A,B_eval=list(p.Btrain+p.Bheld),A_eval=list(p.A),teacher_scoring_only={k:dict(tokens=list(t.tokens),text=t.text)for k,t in p.targets.items()},teacher_table_sha=p.teacher_table_sha,conditional_prior_pool=False,active_phase=False,active_factorial=False,native_owner_created=False,scope='same exposed3719 reverse ordinary teacher only; exact current B48 strict prior gate; teacher scoring table disconnected from source geometry')
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=preflight(a.repo,a.assets);withopen=a.out.open('x');withopen.write(json.dumps(z,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n');withopen.close();print('V17g exact detached source registry',z['registry'],len(z['B_schedule']),'B waves',len(z['A_schedule']),'A waves, no owner')
if __name__=='__main__':main()
