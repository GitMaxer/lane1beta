import subprocess,sys,time,psutil,os
p=subprocess.Popen(sys.argv[1:]); start=time.monotonic(); peak=0
while p.poll() is None:
 try:
  q=psutil.Process(p.pid); mem=sum(x.memory_info().rss for x in [q]+q.children(recursive=True) if x.is_running());peak=max(peak,mem)
  if mem>4.35*1024**3 or time.monotonic()-start>min(1680,int(os.environ.get("BLUE05_LIMIT_S","1680"))):
   p.terminate();print('GUARD stopped: RSS or wall limit',file=sys.stderr);break
 except psutil.NoSuchProcess:break
 time.sleep(.15)
rc=p.wait(); print('GUARD peak RSS MiB',round(peak/2**20,1),'exit',rc,file=sys.stderr);sys.exit(rc)
