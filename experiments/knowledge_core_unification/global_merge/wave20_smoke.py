"""Wave20 detached research test selections; no live owner activation."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]; BASE=ROOT/'experiments/knowledge_core_unification'
CONFIG=BASE/'global_merge/WAVE20_TESTS.json'

def main():
    groups=json.loads(CONFIG.read_text())
    p=argparse.ArgumentParser();p.add_argument('--group',choices=tuple(groups)+('all',),default='all');args=p.parse_args()
    deps=(ROOT,ROOT/'tests',BASE/'vendored_frontier',ROOT/'experiments/relational_fiber',ROOT/'experiments/multidimensional_knowledge/fabric',ROOT/'experiments/multidimensional_knowledge/fabric/integrated',BASE/'core',ROOT/'experiments/hmce/typed_atlas',ROOT/'experiments/hmce/ukc_bridge',BASE/'metabolic_fiber_transfer')
    extra=os.environ.get('PYTHONPATH','')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,deps))+(os.pathsep+extra if extra else ''))
    for group in groups if args.group=='all' else (args.group,):
        data=groups[group]; cmds=[]
        if data.get('test_modules'):cmds.append(['-m','unittest','-v',*data['test_modules']])
        if data.get('pytest_files'):cmds.append(['-m','pytest','-q',*data.get('pytest_args',[]),*data['pytest_files']])
        for files in data.get('pytest_runs',[]):cmds.append(['-m','pytest','-q',*files])
        for path in data.get('discover',[]):cmds.append(['-m','unittest','discover','-s',path,'-p','test_*.py','-v'])
        if not cmds:raise RuntimeError('missing qualification suite: '+group)
        for cmd in cmds:
            print('Wave20 '+group+': '+cmd[1]+' '+str(len(cmd)-3)+' selected',flush=True)
            result=subprocess.run([sys.executable,*cmd],cwd=ROOT,env=env,capture_output=True,text=True,timeout=900)
            print(result.stdout,end='',flush=True);print(result.stderr,end='',flush=True)
            if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()
