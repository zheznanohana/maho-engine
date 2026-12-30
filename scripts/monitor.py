"""Windows only. Read-only sampling, no privileged driver calls."""
import ctypes as c,time,os,threading,json,statistics
from pathlib import Path
k=c.windll.kernel32;nv=c.WinDLL(os.path.join(os.environ['SystemRoot'],'System32','nvml.dll'))
u=c.c_ulong;ll=c.c_ulonglong;p=c.c_void_p;ref=c.byref
Mi=2**20
class Mem(c.Structure):
 _fields_=[('len',u),('load',u)]+[(i,ll) for i in 'total avail limit left v vleft ext'.split()]
class PM(c.Structure):
 _fields_=[('len',u),('faults',u)]+[(i,ll) for i in 'peak ws p1 p2 p3 p4 pf ppf private'.split()]
def mem():
 m=Mem();m.len=c.sizeof(m)
 if not k.GlobalMemoryStatusEx(ref(m)):raise c.WinError()
 return dict(free=m.avail//Mi,commit=m.left//Mi,ram=(m.total-m.avail)//Mi)
def cpu():
 x,y,z=ll(),ll(),ll()
 k.GetSystemTimes(ref(x),ref(y),ref(z))
 return x.value,y.value+z.value
def check(code):
 if code:raise RuntimeError(hex(code & 0xffffffff))
dev=p();check(nv.nvmlInit_v2());check(nv.nvmlDeviceGetHandleByIndex_v2(0,ref(dev)))
def gpu():
 m=(ll*3)();util=(u*2)();t=u()
 check(nv.nvmlDeviceGetMemoryInfo(dev,ref(m)))
 check(nv.nvmlDeviceGetTemperature(dev,0,ref(t)))
 check(nv.nvmlDeviceGetUtilizationRates(dev,ref(util)))
 return dict(vram=m[2]//Mi,vfree=m[1]//Mi,temp=t.value,gpu=util[0])
class PDHRaw(c.Structure):
 _fields_=[('status',u),('low',u),('high',u),('first',ll),('second',ll),('count',u)]
class Drive:
 def __init__(self):
  self.q=p();self.d=p();self.lib=c.windll.pdh
  check(self.lib.PdhOpenQueryW(None,0,ref(self.q)))
  check(self.lib.PdhAddEnglishCounterW(self.q,r'\PhysicalDisk(1 E:)\Disk Read Bytes/sec',0,ref(self.d)))
 def read(self):
  check(self.lib.PdhCollectQueryData(self.q));v=PDHRaw()
  check(self.lib.PdhGetRawCounterValue(self.d,None,ref(v)))
  check(v.status if v.status>1 else 0);return v.first
 def close(self):self.lib.PdhCloseQuery(self.q)
class Monitor:
 def __init__(self,proc,path,job=None,rate=0):
  self.job=job;self.rate=rate;self.limit=0
  self.proc=proc;self.path=Path(path);self.stop=threading.Event();self.warning='';self.rows=[]
  self.th=threading.Thread(target=self.watch,daemon=True);self.th.start()
 def watch(self):
  d=None
  try:
   d=Drive();last=cpu();bad=0
   with self.path.open('a',encoding='utf8') as f:
    while self.proc.poll() is None:
     if '-serve-' not in self.path.parent.name and Path('logs/cancel-auto').exists():
      self.warning='Canceled by user';self.proc.terminate();break
     a=mem()|gpu();now=cpu();load=100*(1-(now[0]-last[0])/max(1,now[1]-last[1]));last=now
     if self.job and self.rate:
      if a['temp']>=86:limit=max(20,self.rate*2//5)
      elif a['temp']>=84 and 0<self.limit<self.rate:limit=self.limit
      else:limit=self.rate if a['temp']>=83 else (0 if a['temp']<=80 else self.limit)
      if limit!=self.limit:
       # Hard-cap just the inference job during thermal excursions, never change power policy.
       cfg=(u*2)(5,limit or 10000)
       if not k.SetInformationJobObject(self.job,15,ref(cfg),c.sizeof(cfg)):raise c.WinError()
       self.limit=limit
      a['job_cpu_pct_cap']=self.limit/100 or 100
     m=PM();m.len=c.sizeof(m)
     k.K32GetProcessMemoryInfo(p(int(self.proc._handle)),ref(m),m.len)
     if self.job:
      ids=(ll*129)()
      if k.QueryInformationJobObject(self.job,3,ref(ids),c.sizeof(ids),None):
       for pid in ids[1:]:
        if not pid or pid==self.proc.pid:continue
        k.OpenProcess.restype=p
        h=p(k.OpenProcess(0x1010,False,int(pid)))
        if h:
         part=PM();part.len=c.sizeof(part)
         if k.K32GetProcessMemoryInfo(h,ref(part),part.len):
          m.ws+=part.ws;m.private+=part.private
         k.CloseHandle(h)
     a.update(sec=round(time.perf_counter(),4),time=time.strftime('%H:%M:%S'),cpu=round(load,2),ws=m.ws//Mi,peak_ws=max(m.peak,m.ws)//Mi,private=m.private//Mi,drive=d.read())
     self.rows.append(a);print(json.dumps(a),file=f,flush=True)
     bad=bad+1 if a['free']<1100 or a['commit']<1250 or a['temp']>=88 or a['vfree']<170 else 0
     if bad>=5 or a['free']<620 or a['commit']<768 or a['temp']>=89:
      self.warning='Safety stop: '+str(a);self.proc.terminate();break
     if self.stop.wait(.45):break
  except Exception as e:
   self.warning='monitor failed '+repr(e)
   if self.proc.poll() is None:self.proc.terminate()
  finally:
   if d:d.close()
   if self.warning:print(self.warning,flush=True)
 def finish(self):self.stop.set();self.th.join(3)
 def stats(self,start):
  r=self.rows[max(0,start-1):]
  if len(r)<2:return {}
  return {**{x:max(i[x] for i in r) for x in ('vram','ram','ws','peak_ws','private','temp')},
   **{x:min(i[x] for i in r) for x in ('free','commit','vfree')},
   **{x:round(statistics.mean(i[x] for i in r[1:]),1) for x in ('gpu','cpu')},
   'E_read_MB_s':round((r[-1]['drive']-r[0]['drive'])/1e6/(r[-1]['sec']-r[0]['sec']),2)}
if __name__=='__main__':
 d=Drive();print(mem(),gpu(),cpu(),d.read());d.close()

