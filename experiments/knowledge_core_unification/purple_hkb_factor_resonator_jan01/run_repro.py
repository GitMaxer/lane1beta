"""Run the frozen agent scripts under their original relative dependency layout.

No edits to locked files or published evidence. Optional held outputs copied
into an explicitly chosen new directory after successful execution.
"""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('test','held','supplemental'));p.add_argument('--output',type=Path);a=p.parse_args()
 here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;factor=ukc/'purple_hkb_factor_access_jan01';recursive=ukc/'purple_hkb_recursive_jan01';out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be a new directory')
 with tempfile.TemporaryDirectory(prefix='hkb-factor-repro-') as name:
  base=Path(name);cwd=base/'resonator';cwd.mkdir();alias=base/'purple-hkb-factor-access-jan01';alias.mkdir();shutil.copy2(factor/'policy.json',alias/'policy.json')
  for f in here.glob('*.py'):
   if f.name!='run_repro.py':shutil.copy2(f,cwd/f.name)
  for f in ('CODE_SHA256','DEPENDENCIES.sha256'):shutil.copy2(here/f,cwd/f)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,(root,factor,recursive)));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  cmd={'test':['-m','unittest','-v','test_retrieval'],'held':['benchmark.py','held'],'supplemental':['supplemental.py']}[a.stage]
  subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
