import json,os,sys,time,subprocess as sp,urllib.request as http,urllib.error,socket,webbrowser,traceback,msvcrt,ctypes as c
from pathlib import Path
from monitor import Monitor,mem,gpu
root=Path(__file__).resolve().parent;os.chdir(root)
logs=root/'logs';logs.mkdir(exist_ok=True)
spill=root/'kv';spill.mkdir(exist_ok=True)
exe=root/'engine/inferssd-261229.900-windows-x64-cuda/bin/inferssd-server.exe'
state=logs/'active.json'
opener=http.build_opener(http.ProxyHandler({}))
def cfg(name):
 return json.loads(Path(name).read_text(encoding='utf-8-sig'))
def save(p,data):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def files(config):
 if config.get('engine')=='Basalt-Ampere':return [root/'models/Qwen4-IQ3.basalt']
 if config['model']=='Qwen4-35B-A3B':return [root/a['file'] for a in cfg('download.json')[1:]]
 return [root/'models'/({'Qwen3.5-0.8B':'afb707','Qwen3.5-4B':'81fb60','Qwen3.5-2B':'b709d'}[config['model']]+'-compat.gguf')]
def command(config,telemetry=None):
 if config.get('engine')=='Basalt-Ampere':
  from basalt_local import launch
  return launch(config)
 f=files(config);o=config
 args=[exe,'--host','127.0.0.1','--port',o['port'],'-a',o['model'],'-m',f[0],'--mmap','--no-repack','--fit','off','--no-warmup','-np',1,'-c',o['ctx'],'-b',o['batch'],'-ub',o['ubatch'],'-ngl',o['ngl'],'-t',o['threads'],'-tb',o['batch_threads'],'--cache-ram',0,'--ctx-checkpoints',0,'--no-mmproj','--webui','--no-webui-mcp-proxy','--metrics','--jinja','--reasoning','off','-fa','on','-ctk',o['kv'],'-ctv',o['kv'],'--spec-type',o['spec'],'--log-timestamps','--log-prefix']
 if o['spec']!='none':args+=['--spec-draft-n-max',o['draft']]
 if o['spec']=='draft-dflash2':
  import hashlib
  d=cfg('dflash.json');p=root/d['file']
  with p.open('rb') as draft_file:
   if hashlib.file_digest(draft_file,'sha256').hexdigest()!=d['sha']:raise ValueError('draft SHA256 mismatch')
  args+=['--spec-draft-model',p,'--spec-draft-ngl',o.get('draft_ngl',99)]
 if len(f)>1:
  args+=['--defer-experts','--ssd-expert-source',json.dumps([x.as_posix() for x in f],separators=(',',':')),'--ssd-host-headroom-mib',o['headroom'],'--ssd-host-budget-mib',o['host_budget'],'--ssd-vram-reserve-mib',o['reserve'],'--ssd-vram-max-slots',o['slots'],'--ssd-prefetch-depth',o['prefetch'],'--ssd-prefill-lookahead',o['lookahead'],'--ssd-vram-budget','auto','--ssd-kv-spill-directory',json.dumps([spill.as_posix()])]
 if telemetry:args+=['--ssd-telemetry',telemetry]
 if o.get('thermal_rate'):args+=['--poll',0,'--poll-batch',0]
 return [str(x) for x in args]
def job_for(proc):
 from ctypes import wintypes as w
 k=c.windll.kernel32;k.CreateJobObjectW.restype=c.c_void_p
 j=c.c_void_p(k.CreateJobObjectW(None,None))
 buf=c.create_string_buffer(144);c.c_uint.from_buffer(buf,16).value=0x2000
 if not j or not k.SetInformationJobObject(j,9,buf,len(buf)) or not k.AssignProcessToJobObject(j,c.c_void_p(int(proc._handle))):
  if j:k.CloseHandle(j)
  raise OSError('cannot supervise server job')
 return j
class Server:
 def __init__(self,config,tag='serve',bench=False):
  self.o=config;self.url='http://127.0.0.1:'+str(config['port']);self.run=time.strftime('%Y%m%d-%H%M%S')+'-'+tag+'-'+str(time.time_ns()%100000)
  self.base=logs/self.run;self.base.mkdir();self.event=self.base/'layers.jsonl';self.bench=bench
  self.proc=self.mon=self.job=self.log=None
 def get(self,path,body=None,timeout=5):
  return opener.open(http.Request(self.url+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=timeout)
 def read(self,path,body=None,timeout=5):
  with self.get(path,body,timeout) as response:return json.load(response)
 def start(self):
  if self.bench and (logs/'cancel-auto').exists():raise InterruptedError('canceled')
  f=files(self.o)
  for x in f:
   if not x.is_file():raise FileNotFoundError('Wait for verified download: '+str(x))
  if len(f)>1:
   for x,a in zip(f,cfg('download.json')[1:]):
    if x.stat().st_size!=a['size']:raise ValueError('incomplete '+str(x))
  a=mem()|gpu();print(self.run,a,flush=True)
  big=self.o['model']=='Qwen4-35B-A3B'
  if big and len(f)==1 and f[0].stat().st_size!=cfg('evidence/pack.json')['size']:raise ValueError('Incomplete .basalt pack')
  if a['free']<(3500 if big else 2400) or a['commit']<(7600 if big else 4900) or a['vfree']<(4300 if big else 3600) or a['temp']>=(86 if big and not self.o.get('thermal_rate') else 84):raise RuntimeError('Not enough headroom, close unused apps / cool down first')
  with socket.socket() as sock:sock.bind(('127.0.0.1',self.o['port']))
  args=command(self.o,self.event if self.bench else None)
  save(self.base/'command.json',dict(config=self.o,argv=args,before=a))
  self.log=(self.base/'server.log').open('wb')
  self.proc=sp.Popen(args,stdout=self.log,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW,stdin=sp.DEVNULL,env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1'))
  self.job=job_for(self.proc)
  self.mon=Monitor(self.proc,self.base/'resources.jsonl',self.job,self.o.get('thermal_rate',0))
  deadline=time.monotonic()+240
  while time.monotonic()<deadline:
   if self.proc.poll()!=None:raise RuntimeError('server exit '+str(self.proc.returncode)+'; see '+str(self.base/'server.log'))
   if not self.bench and (self.base/'stop').exists():raise InterruptedError()
   try:
    health=self.read('/health',timeout=2)
    if (health.get('loaded') if self.o.get('engine')=='Basalt-Ampere' else health.get('status')=='ok'):
     proof=self.read('/v1/models')
     if not any(d['id']==self.o['model'] for d in proof['data']):raise ValueError('Unexpected model id')
     with self.get('/') as r:
      head=r.read(1024);ui=dict(code=r.status,content_type=r.headers.get('Content-Type'),bytes_sample=len(head))
     save(self.base/'verified.json',dict(models=proof,ui=ui))
     print('Ready',self.url,'/v1',ui,flush=True);return self
   except (OSError,urllib.error.URLError):pass
   time.sleep(.5)
  raise TimeoutError('health check timeout')
 def close(self):
  if self.mon:self.mon.finish()
  if self.proc:
   requested=self.proc.poll() is None
   if requested:self.proc.terminate()
   self.proc.wait(timeout=12)
   save(self.base/'exit.json',dict(code=self.proc.returncode,stop_requested=requested,warning=self.mon.warning if self.mon else '',stats=self.mon.stats(1) if self.mon else {}))
  if self.job:c.windll.kernel32.CloseHandle(self.job)
  if self.log:self.log.close()
 def __enter__(self):
  try:return self.start()
  except BaseException:self.close();raise
 def __exit__(self,*args):self.close()
def main():
 if 'stop' in sys.argv:
  if not state.exists():print('No managed server');return
  d=cfg(state);directory=logs/d['run']
  if directory.resolve().parent!=logs or not directory.is_dir():raise RuntimeError('Invalid state')
  (directory/'stop').touch()
  for _ in range(60):
   if not state.exists():print('Stopped');return
   time.sleep(.25)
  raise TimeoutError('No response; check logs')
 name=next((s for s in sys.argv[1:] if s.endswith('.json')),'best.json' if Path('best.json').exists() else 'qwen4.json')
 with (logs/'serve.lock').open('a+b') as lock:
  lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
  s=Server(cfg(name));save(state,dict(pid=os.getpid(),url=s.url,run=s.run))
  try:
   with s:
    if '--browser' in sys.argv and not os.getenv('QWEN_NO_BROWSER'):webbrowser.open(s.url)
    while not (s.base/'stop').exists():
     if s.proc.poll() is not None:raise RuntimeError(s.mon.warning or 'Server stopped unexpectedly')
     time.sleep(.5)
  finally:state.unlink(missing_ok=True)
if __name__=='__main__':main()

