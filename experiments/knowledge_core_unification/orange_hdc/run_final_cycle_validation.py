"""One final full Orange regression suite, cutoff-aware."""
import argparse,datetime,json,subprocess,sys,time,signal
from pathlib import Path
def state(p):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return {}
def run(root,focus,control,deadline):
    report=dict(status='waiting',deadline_epoch=deadline)
    def save():
      p=control.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(control)
    save();latest=datetime.datetime(2026,12,30,10,15,tzinfo=datetime.timezone.utc).timestamp()
    while time.time()<latest:
      f=state(focus)
      if any(j.get('report')=='HDC205_NATIVE_9081.json'and j.get('status')in('complete','failed','already_complete','deadline_before_start')for j in f.get('jobs',[])):break
      time.sleep(20)
    if deadline-time.time()<1200:report['status']='deadline_before_start';save();return
    log=root/'HDC_FINAL_SUITE_20261230.txt';report.update(status='running',start_epoch=time.time(),log=log.name);save()
    with log.open('wb')as out:
      p=subprocess.Popen([sys.executable,'-m','unittest','discover','-s',str(root),'-p','test_*.py','-v'],stdout=out,stderr=subprocess.STDOUT)
      while p.poll() is None and time.time()<deadline-60:time.sleep(10)
      if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:p.wait(timeout=20)
        except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=10)
        report.update(status='cutoff_partial',returncode=p.returncode,end_epoch=time.time());save();return
    report.update(status='complete'if p.returncode==0 else'failed',returncode=p.returncode,end_epoch=time.time());save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--focus',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();run(a.root,a.focus,a.control,a.deadline)
