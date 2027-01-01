"""Frozen Wave17 original sibling layout, including optimized Python tests."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('test','bench','audit','heap'));p.add_argument('--output',type=Path);a=p.parse_args();here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;factor=ukc/'purple_hkb_factor_access_jan01';adaptive=ukc/'purple_hkb_adaptive_theta_jan01';expert=ukc/'purple_hkb_expert_bank_jan01';lineage=ukc/'purple_hkb_expert_lineage_jan01';out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be new')
 with tempfile.TemporaryDirectory(prefix='hkb-expert-compact-repro-')as name:
  base=Path(name);cwd=base/'compact';cwd.mkdir();x=base/'purple-hkb-factor-access-jan01';x.mkdir();shutil.copy2(factor/'policy.json',x/'policy.json');y=base/'purple-hkb-adaptive-theta-jan01';y.mkdir();shutil.copy2(adaptive/'adaptive.py',y/'adaptive.py');z=base/'purple-hkb-expert-bank-jan01';z.mkdir();shutil.copy2(expert/'locked.json',z/'locked.json');l=base/'purple-hkb-expert-lineage-jan01';l.mkdir()
  for src,dst in ((expert,z),(lineage,l),(here,cwd)):
   for f in src.glob('*.py'):
    if f.name!='run_repro.py':shutil.copy2(f,dst/f.name)
  for f in here.glob('world-*.json'):shutil.copy2(f,cwd/f.name)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(l,z,factor,root)));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  cmd={'test':['-O','-m','unittest','-v','test_safe','test_mutation','test_legacy'],'bench':['bench17.py'],'audit':['audit_accuracy.py'],'heap':['cold_heap.py']}[a.stage];subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
