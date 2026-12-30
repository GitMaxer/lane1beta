import json,sys,hashlib,base64,os,torch,numpy as np
torch.set_num_threads(1);last=None;seen=0;ok=0
for l in open(sys.argv[1]):
 r=json.loads(l)
 if r['stage']=='relation_token_result':last=r
 elif r['stage']=='margin_guard':
  raw=base64.b64decode(last['score_f32_b64']);x=torch.from_numpy(np.frombuffer(raw,np.float32).copy());e=-torch.softmax(x,dim=0);e[r['target']]+=1.;h=hashlib.sha256(e.numpy().tobytes()).hexdigest()
  ok+=h==r['native_error_sha'];seen+=1
  if seen<=2:print(r['lesson_id'],r['role'],r['native_error_sha'],h)
  if seen>=16:break
print(torch.__version__,torch.backends.cpu.get_cpu_capability(),os.getenv('ATEN_CPU_CAPABILITY'),ok,seen)
