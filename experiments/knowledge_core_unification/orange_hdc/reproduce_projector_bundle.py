"""Reproduce the detached full-history HDC195 projector package from exact source bytes."""
from pathlib import Path
import argparse,hashlib,json,sys,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
# Explicit repo-relative source imports only; third-party packages are from the invoking Python environment.
paths=[HERE,BASE/'orange_context',BASE/'next_native',BASE/'source_role_multiaxis',BASE/'core',BASE/'pole_writer',BASE/'pole_witness',ROOT/'experiments'/'relational_fiber',ROOT/'experiments'/'multidimensional_knowledge'/'fabric'/'integrated',ROOT/'experiments'/'multidimensional_knowledge'/'fabric',BASE/'vendored_frontier',ROOT/'tests',ROOT]
sys.path[:0]=[str(p)for p in paths]
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import torch,numpy
from native_flat_scope import require
from compile_native_source_archive import run as source_compile
from compile_projector_palette import run as palette_compile
from benchmark_native_credit_ledger import run as credit_compile
from benchmark_compact_palette_credit import run as verify_bundle
def read(p):return json.loads(Path(p).read_text())
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(assets,out,palette=None,credit=None):
    torch.set_num_threads(1);require(torch.__version__=='2.6.0+cpu','tested exact CPU arithmetic profile requires Torch 2.6.0+cpu')
    require(out.is_dir()and not (out/'REPRO_RESULT.json').exists(),'fresh output directory, no overwrite')
    src=read(HERE/'HDC166_SOURCE_8921.json');pm=read(HERE/'HDC182_SOURCE_8921.json');lm=read(HERE/'HDC193_RESULTS.json');raw=HERE/'HDC174_NATIVE_8921.json'
    require(hashfile(raw)==lm['source_sha'],'exact checked-in actual historical teacher report')
    for n,h in src['assets'].items():require((assets/n).is_file()and hashfile(assets/n)==h,'exact original GPT2 BPE source asset '+n)
    require((palette is None)==(credit is None),'supply both pinned artifacts or generate both')
    generated=palette is None
    if generated:
      a=out/'orange-hdc166-source8921.tdr';manifest=out/'source.json';pa=out/'orange-hdc182-source8921.palette';cr=out/'orange-hdc193-source8921.credit';cm=out/'credit.json'
      x=source_compile(8921,assets,a);require(x['archive_sha']==src['archive_sha']and x['source_sha']==src['source_sha'],'exact reproduced initial source archive');manifest.write_text(json.dumps(x,indent=2)+'\n')
      y=palette_compile(a,manifest,pa,assets);require(y['archive_sha']==pm['archive_sha']and y['full_W_sha']==pm['full_W_sha']and y['transition_sha']==pm['transition_sha'],'exact reproduced initial compact palette');(out/'palette.json').write_text(json.dumps(y,indent=2)+'\n')
      credit_compile(cm,a,manifest,raw,assets,cr);z=read(cm);require(z['archive_sha']==lm['archive_sha']and z['source_sha']==lm['source_sha']and all(z[k]==lm[k]for k in('initial_sha','A_sha','B1_sha','B3_sha')),'exact reproduced historical credit archive')
      palette,credit=pa,cr
    result=verify_bundle(palette,HERE/'HDC182_SOURCE_8921.json',credit,HERE/'HDC193_RESULTS.json',assets)
    require(result['status']=='complete'and result['scored']==67 and result['combined_bytes']==4499635,'exact full-history detached reconstruction')
    result.update(generated_fresh=generated,python=sys.version,torch=torch.__version__,numpy=numpy.__version__,repo_source_paths=[str(p.relative_to(ROOT))for p in paths],original_report_sha=lm['source_sha'],original_source_archive_sha=src['archive_sha'],not_whole_organism=True)
    (out/'REPRO_RESULT.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--palette',type=Path);p.add_argument('--credit',type=Path);a=p.parse_args();run(a.assets,a.out,a.palette,a.credit)
