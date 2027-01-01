"""Frozen-source Wave14 isolated reproduction with original sibling aliases."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('test','held','calibrate','shared'));p.add_argument('--output',type=Path);a=p.parse_args();here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;factor=ukc/'purple_hkb_factor_access_jan01';adaptive=ukc/'purple_hkb_adaptive_theta_jan01';out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be new')
 with tempfile.TemporaryDirectory(prefix='hkb-expert-repro-')as name:
  base=Path(name);cwd=base/'expert';cwd.mkdir();alias=base/'purple-hkb-factor-access-jan01';alias.mkdir();shutil.copy2(factor/'policy.json',alias/'policy.json');alias13=base/'purple-hkb-adaptive-theta-jan01';alias13.mkdir();shutil.copy2(adaptive/'adaptive.py',alias13/'adaptive.py')
  for f in here.glob('*.py'):
   if f.name!='run_repro.py':shutil.copy2(f,cwd/f.name)
  for f in ('locked.json','train-lineage.json','cal-lineage.json','CODE_SHA256'):shutil.copy2(here/f,cwd/f)
  if a.stage=='shared':
   for f in here.glob('held-*.json'):shutil.copy2(f,cwd/f.name)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(root,factor)));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  cmd=['-m','unittest','-v','test_expert','test_live_gate']if a.stage=='test'else['shared.py']if a.stage=='shared'else['expert.py',a.stage];subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
