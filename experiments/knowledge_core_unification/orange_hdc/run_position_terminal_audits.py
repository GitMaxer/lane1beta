"""Independent archived verification of actual HDC165 after exact terminal root."""
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
def state(p):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return {}
def run(root,assets,work,control,deadline):
    with control.with_suffix('.lock').open('w')as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);report=dict(status='waiting',jobs=[])
      def save():
        p=control.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(control)
      save();actual=root/'HDC165_NATIVE_16501.json'
      while time.time()<deadline:
        x=state(actual)
        if x.get('root_restored')and (x.get('status')=='complete'or x.get('failure')):break
        time.sleep(10)
      else:report['status']='deadline_before_terminal';save();return
      if x.get('status')!='complete'or x.get('failure'):report['status']='actual_failed_no_qualified_audit';save();return
      jobs=[('verify_native_position_teaching.py','HDC165_NATIVE_16501_VERIFIED.json',[str(actual),str(root/'HDC165_NATIVE_16501_VERIFIED.json'),str(assets)]),('audit_position_teacher_free.py','HDC170_RESULTS_16501.json',[str(actual),str(root/'HDC170_RESULTS_16501.json')]),('audit_independent_sparse_credit.py','HDC198_RESULTS.json',[str(root/'HDC198_RESULTS.json'),str(actual),str(work/'orange-hdc198-source16501.palette'),str(root/'HDC198_SOURCE_16501_PALETTE.json'),str(assets)]),('audit_independent_onset_alternatives.py','HDC203_RESULTS.json',[str(root/'HDC203_RESULTS.json'),str(actual),str(work/'orange-hdc198-source16501.palette'),str(root/'HDC198_SOURCE_16501_PALETTE.json'),str(assets),str(work/'v629-tmp')])]
      for script,out,args in jobs:
        path=root/out;j=dict(script=script,report=out);report['jobs'].append(j)
        if path.exists():j['status']='already_present';save();continue
        if deadline-time.time()<600:j['status']='deadline_before_start';save();continue
        log=work/('orange-'+out.lower().replace('.json','.log'));j.update(status='running',log=str(log));report['status']='running';save()
        with log.open('wb')as f:
          z=subprocess.run([sys.executable,'-u',str(root/script),*args],stdout=f,stderr=subprocess.STDOUT,timeout=max(1,int(deadline-time.time())-10))
        j.update(status='complete'if z.returncode==0 and path.exists()else'failed',returncode=z.returncode);save()
      report['status']='complete'if all(z['status']in('complete','already_present')for z in report['jobs'])else'complete_with_failures';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();run(a.root,a.assets,a.work,a.control,a.deadline)
