"""Run frozen Wave15 with the dependencies' original sibling names."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('test','held','calibrate','full'));p.add_argument('--output',type=Path);a=p.parse_args();here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;factor=ukc/'purple_hkb_factor_access_jan01';adaptive=ukc/'purple_hkb_adaptive_theta_jan01';expert=ukc/'purple_hkb_expert_bank_jan01';out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be new')
 with tempfile.TemporaryDirectory(prefix='hkb-stress-repro-')as name:
  base=Path(name);cwd=base/'stress';cwd.mkdir()
  for alias,f in [('purple-hkb-factor-access-jan01',factor/'policy.json'),('purple-hkb-adaptive-theta-jan01',adaptive/'adaptive.py'),('purple-hkb-expert-bank-jan01',expert/'locked.json')]:
   d=base/alias;d.mkdir();shutil.copy2(f,d/f.name)
  for f in here.glob('*.py'):
   if f.name!='run_repro.py':shutil.copy2(f,cwd/f.name)
  for pattern in ('locked.json','train-*-lineage.json','cal-*-lineage.json','CODE_SHA256','compact-*.json','summary.json'):
   for f in here.glob(pattern):shutil.copy2(f,cwd/f.name)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(root,factor)));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  commands={'test':[['-m','unittest','-v','test_stress']],'held':[['stress.py','held']],'calibrate':[['stress.py','calibrate']],'full':[['stress.py','held'],['shared_bench.py'],['compact.py']]}[a.stage]
  for cmd in commands:subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
