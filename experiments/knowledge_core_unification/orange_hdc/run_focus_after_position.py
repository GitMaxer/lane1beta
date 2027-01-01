"""One isolated native owner slot after HDC165; cutoff-aware no duplicate admission."""
import argparse,fcntl,json,subprocess,sys,time,signal,datetime
from pathlib import Path
def state(p):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return {}
def main(root,assets,work,control,deadline):
    lock=control.with_suffix('.lock')
    with lock.open('w')as f:
      fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
      report=dict(status='waiting_HDC165',deadline_epoch=deadline,jobs=[])
      def save():
        p=control.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(control)
      save()
      while time.time()<deadline:
        x=state(root/'HDC165_NATIVE_16501.json')
        if x.get('root_restored')and (x.get('status')=='complete'or x.get('failure')):break
        time.sleep(10)
      else:
        report['status']='deadline_before_position_terminal';save();return
      report['position_terminal']=x.get('status');report['position_failure']=bool(x.get('failure'));save()
      ref8921=root/'HDC22_NATIVE_8921.json';ref9081=root/'HDC22_NATIVE_9081.json'
      def source(name,path):return ['--cold-archive',str(work/path),'--cold-archive-sha',state(root/name)['archive_sha']]
      a=('HDC185_NATIVE_8921.json','native_acquisition_stop_fork.py',8921,3000,['--reference',str(ref8921)]+source('HDC166_SOURCE_8921.json','orange-hdc166-source8921.tdr')+['--alignment-probe','--alignment-score-probe'])
      b=('HDC205_NATIVE_9081.json','native_signed_onset_fork.py',9081,2700,['--reference',str(ref9081)]+source('HDC205_SOURCE_9081.json','orange-hdc205-source9081.tdr'))
      c=('HDC197_NATIVE_8921.json','native_source_synaptic_bank_fork.py',8921,2700,['--reference',str(ref8921)]+source('HDC166_SOURCE_8921.json','orange-hdc166-source8921.tdr')+['--preassembled-probe','--strict-dependencies'])
      # Deadline and availability determine the order, never held results.
      threshold=datetime.datetime(2026,12,30,9,0,tzinfo=datetime.timezone.utc).timestamp()
      jobs=[a,b,c] if time.time()<threshold else [b,a,c]
      jobs.append(('HDC184_NATIVE_8921.json','native_palette_boot_flat.py',8921,900,['--archive',str(work/'orange-hdc182-source8921.palette'),'--manifest',str(root/'HDC182_SOURCE_8921.json'),'--reference',str(ref8921)]))
      report['predeclared_order']=[z[0]for z in jobs];report['status']='running';save()
      hard_admit=datetime.datetime(2026,12,30,10,30,tzinfo=datetime.timezone.utc).timestamp()
      for name,script,seed,minimum,extra in jobs:
        path=root/name;j=dict(report=name,script=script,seed=seed);report['jobs'].append(j)
        if path.exists():
          x=state(path);j['status']='already_complete'if x.get('status')=='complete'and x.get('root_restored')else'blocked_existing_partial';save();continue
        if time.time()>=hard_admit or deadline-time.time()<minimum:j['status']='deadline_before_start';save();continue
        log=work/('orange-'+name.lower().replace('_native_','-').replace('.json','.log'))
        j.update(status='running',start_epoch=time.time(),log=str(log));save()
        args=[sys.executable,'-u',str(root/script),'--seed',str(seed),'--assets',str(assets),'--out',str(path),*extra]
        with log.open('wb')as lf:
          proc=subprocess.Popen(args,stdout=lf,stderr=subprocess.STDOUT)
          while proc.poll() is None and time.time()<deadline:time.sleep(10)
          if proc.poll() is None:
            j['status']='cutoff_interrupting';save();proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=15)
            j['status']='cutoff_partial';j['returncode']=proc.returncode;j['end_epoch']=time.time();save();break
        x=state(path);j.update(status='complete'if proc.returncode==0 and x.get('status')=='complete'and x.get('root_restored')else'failed',returncode=proc.returncode,end_epoch=time.time());save()
      report['status']='complete'if all(z['status']in('complete','already_complete','deadline_before_start')for z in report['jobs'])else'complete_with_failures';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();main(a.root,a.assets,a.work,a.control,a.deadline)
