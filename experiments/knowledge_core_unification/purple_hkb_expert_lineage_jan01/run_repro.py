"""Original pinned lineage experiment and dependencies in temporary sibling layout."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('test','bench','history','replay'));p.add_argument('--output',type=Path);a=p.parse_args();here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;factor=ukc/'purple_hkb_factor_access_jan01';adaptive=ukc/'purple_hkb_adaptive_theta_jan01';expert=ukc/'purple_hkb_expert_bank_jan01';out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be new')
 with tempfile.TemporaryDirectory(prefix='hkb-lineage-repro-')as name:
  base=Path(name);cwd=base/'lineage';cwd.mkdir()
  x=base/'purple-hkb-factor-access-jan01';x.mkdir();shutil.copy2(factor/'policy.json',x/'policy.json');y=base/'purple-hkb-adaptive-theta-jan01';y.mkdir();shutil.copy2(adaptive/'adaptive.py',y/'adaptive.py');z=base/'purple-hkb-expert-bank-jan01';z.mkdir();shutil.copy2(expert/'locked.json',z/'locked.json')
  for f in expert.glob('*.py'):
   if f.name!='run_repro.py':shutil.copy2(f,z/f.name)
  for f in here.glob('*.py'):
   if f.name!='run_repro.py':shutil.copy2(f,cwd/f.name)
  for f in here.glob('world-*.json'):shutil.copy2(f,cwd/f.name)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(z,factor,root)));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  cmd={'test':['-m','unittest','-v','test_lineage','test_cross_event','test_atomic_aba','test_scope'],'bench':['bench.py'],'history':['history_bench.py'],'replay':['replay.py']}[a.stage];subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
