"""Check/restore required pretrained assets. Downloads occur only with --download."""
from pathlib import Path
import argparse,hashlib,json,shutil,urllib.request
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--source-dir',type=Path);p.add_argument('--download',action='store_true');a=p.parse_args()
 spec=json.loads((ROOT/'configs/pretrained_assets.json').read_text(encoding='utf-8'));bad=[]
 for r in spec:
  out=ROOT/r['path']
  if out.exists():
   ok=out.stat().st_size==r['bytes'] and digest(out)==r['sha256']
   print('OK' if ok else 'MISMATCH',r['path'])
   if not ok:bad.append(r['path'])
   continue
  if not a.source_dir and not a.download:print('MISSING',r['path']);bad.append(r['path']);continue
  out.parent.mkdir(parents=True,exist_ok=True);temp=out.with_suffix(out.suffix+'.partial')
  if temp.exists():raise SystemExit('Existing partial file retained: '+str(temp))
  if a.source_dir:shutil.copyfile(a.source_dir/r['path'],temp)
  else:
   if not r.get('url'):raise SystemExit('Obtain this asset from its documented source: '+r['path'])
   req=urllib.request.Request(r['url'],headers={'User-Agent':'course071-asset-restore'})
   with urllib.request.urlopen(req,timeout=90) as src,temp.open('xb') as dst:
    while b:=src.read(8*1024*1024):dst.write(b)
  if temp.stat().st_size!=r['bytes'] or digest(temp)!=r['sha256']:raise SystemExit('Asset hash mismatch; partial retained: '+str(temp))
  temp.replace(out);print('RESTORED',r['path'])
 print(json.dumps({'missing_or_invalid':bad,'model_execution':False}))
 return 1 if bad else 0
if __name__=='__main__':raise SystemExit(main())
