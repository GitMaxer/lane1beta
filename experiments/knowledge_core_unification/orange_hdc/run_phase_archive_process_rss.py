from pathlib import Path
import subprocess,sys,json,time
def run(root,work,assets,out):
 rows=[]
 for order in(('dense','compact','snapshots','hybrid'),('hybrid','snapshots','compact','dense')):
    for mode in order:
      t=time.perf_counter();r=subprocess.run([sys.executable,'-u',str(root/'benchmark_phase_archive_process_rss.py'),'--mode',mode,'--work',str(work),'--root',str(root),'--assets',str(assets)],capture_output=True,text=True,check=True)
      z=json.loads(r.stdout.splitlines()[-1]);z['process_wall_s']=time.perf_counter()-t;rows.append(z);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows,independent_processes=True),indent=2)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
