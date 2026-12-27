"""Restore only the locked upstream files. Default prints a plan, no network."""
from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,io,json,subprocess,urllib.request
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--archive-dir',type=Path);a=p.parse_args()
 spec=json.loads((ROOT/'configs/upstream_sources.json').read_text(encoding='utf-8'))
 if not a.execute:
  print(json.dumps({'repositories':[{k:r[k] for k in ('name','repository','commit','archive_url')} for r in spec],'network':0,'files_written':0},indent=2));return
 for repo in spec:
  dest=ROOT/'third_party'/repo['name']
  if dest.exists():raise SystemExit('Use a fresh third_party directory; existing files are never overwritten: '+str(dest))
  archive_name=repo['name']+'-'+repo['commit']+'.zip'
  if a.archive_dir:
   raw=(a.archive_dir/archive_name).read_bytes()
  else:
   req=urllib.request.Request(repo['archive_url'],headers={'User-Agent':'course071-source-restore'})
   with urllib.request.urlopen(req,timeout=60) as response:raw=response.read()
  with ZipFile(io.BytesIO(raw)) as z:
   names=z.namelist();prefix=names[0].split('/')[0]+'/'
   for row in repo['files']:
    rel=Path(row['relative'])
    if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe source path')
    out=dest/rel;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(z.read(prefix+row['relative']))
   for name in names:
    short=name[len(prefix):]
    if '/' not in short and short.lower().startswith(('license','notice','copying')) and not name.endswith('/'):
     (dest/short).write_bytes(z.read(name))
  if repo.get('patch'):
   subprocess.run(['git','apply','--check',str(ROOT/repo['patch'])],cwd=dest,check=True)
   subprocess.run(['git','apply',str(ROOT/repo['patch'])],cwd=dest,check=True)
  for row in repo['files']:
   out=dest/row['relative'];b=out.read_bytes()
   if hashlib.sha256(b).hexdigest()!=row['sha256']:raise ValueError('Upstream source mismatch: '+str(out))
  print(repo['name'],repo['commit'],'locked files restored and SHA256 verified')
if __name__=='__main__':main()
