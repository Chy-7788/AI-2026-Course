"""Shared resource limits, hashes and immutable split for the direction reset."""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,os,random,subprocess,time
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
SEED=20261023
SPLIT_RUN='outputs/course/restart_native/condition_refine128_balance4_80_001'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(m):
 h=hashlib.sha256()
 for n,v in m.state_dict().items():h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def png(rgb):return Image.fromarray((rgb.detach().cpu().clamp(0,1)*255).round().byte().permute(1,2,0).numpy())
def read(p):
 with Image.open(p) as im:x=np.asarray(im.convert('RGB')).copy()
 return torch.from_numpy(x).permute(2,0,1).float()[None].cuda()/255
def initialize():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Only GPU0 is authorized'
 torch.set_num_threads(4);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available(),'GPU required; no CPU fallback'
 torch.cuda.set_per_process_memory_fraction(.4,0)
 stable=0
 for _ in range(360):
  free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
  stable=stable+1 if free>=16000 else 0
  if stable==3:return
  time.sleep(5)
 raise RuntimeError('GPU0 free memory resource gate expired')
class Duty:
 def __init__(self,dest):self.dest=Path(dest)
 @contextmanager
 def work(self,label):
  start=time.perf_counter()
  try:yield
  finally:
   torch.cuda.synchronize();active=time.perf_counter()-start
   with (self.dest/'resource_yields.jsonl').open('a') as f:f.write(json.dumps(dict(label=label,work=active,sleep=3*active))+'\n')
   time.sleep(3*active)
def fixed_split():
 d=ROOT/SPLIT_RUN
 rows=json.loads((d/'manifest.json').read_text())
 conditions=torch.load(d/'actual_conditions.pt',map_location='cpu',weights_only=True)
 assert len([r for r in rows if r['split']=='train'])==128
 assert len([r for r in rows if r['split']=='val'])==36
 return rows,conditions
