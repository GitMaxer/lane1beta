"""Wave17 detached unified-core regressions, no native training or GPU."""
from pathlib import Path
import argparse, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'experiments/knowledge_core_unification'
P='experiments.knowledge_core_unification.'

def modules(path):
    p=BASE/path
    prefix=P+path.replace('/','.')+'.'
    return tuple(prefix+f.stem for f in sorted(p.glob('test_*.py')))

GROUPS={
    'vsa':modules('hmce/vsa2_projector'),
    'hmce':(P+'hmce.input_geometry.test_input_geometry',P+'hmce.synaptic_readout.test_integrated_readout'),
    'hmce2':tuple(n for stage in range(4,8) for n in modules(f'hmce/vsa2_stage{stage}')),
    'hkb':modules('hkb'),
    'zano':(P+'metabolic_fiber_transfer.test_wave17_dose_qualified',),
    'shared':tuple(P+'global_merge.'+n for n in ('test_native_panel','test_wave17_authority','test_wave17_concordance','test_wave16_shared_guards','test_joint_knowledge','test_experience_search','test_experience_refresh')),
}

def main():
    p=argparse.ArgumentParser();p.add_argument('--group',choices=tuple(GROUPS)+('all',),default='all');args=p.parse_args()
    deps=(ROOT,BASE/'vendored_frontier',ROOT/'experiments/relational_fiber',ROOT/'experiments/multidimensional_knowledge/fabric',ROOT/'experiments/multidimensional_knowledge/fabric/integrated',BASE/'core',ROOT/'experiments/hmce/typed_atlas',ROOT/'experiments/hmce/ukc_bridge',BASE/'metabolic_fiber_transfer')
    extra=os.environ.get('PYTHONPATH','')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,deps))+(os.pathsep+extra if extra else ''))
    for group in GROUPS if args.group=='all' else (args.group,):
        tests=GROUPS[group];assert tests,group
        print(f'Wave17 {group}: {len(tests)} modules',flush=True)
        q=subprocess.run([sys.executable,'-m','unittest','-v',*tests],cwd=ROOT,env=env,capture_output=True,text=True,timeout=420)
        print(q.stdout,end='',flush=True);print(q.stderr,end='',flush=True)
        if q.returncode:raise SystemExit(q.returncode)
if __name__=='__main__':main()
