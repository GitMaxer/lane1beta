"""Isolated subprocess deadline; stop only the child admitted by this queue."""
import subprocess,time,signal
def run_until_deadline(args,deadline,env=None):
    if deadline<=time.time():return None,True
    child=subprocess.Popen(args,env=env)
    try:return child.wait(timeout=max(0.,deadline-time.time())),False
    except subprocess.TimeoutExpired:
        for sig,wait in ((signal.SIGINT,30),(signal.SIGTERM,10),(signal.SIGKILL,5)):
            if child.poll() is not None:break
            child.send_signal(sig)
            try:child.wait(timeout=wait);break
            except subprocess.TimeoutExpired:continue
        return child.poll(),True
