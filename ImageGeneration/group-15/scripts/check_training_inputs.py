"""List the historical training references; does not start training."""
from pathlib import Path
import argparse,json
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--data-root',type=Path);a=p.parse_args()
 spec=json.loads((ROOT/'configs/training_replay_inputs.json').read_text(encoding='utf-8'))
 if not a.data_root:print(json.dumps({'references':len(spec['references']),'note':'Use --data-root with the privately restored original artifact tree. No models loaded.'}));return
 missing=[r for r in spec['references'] if not (a.data_root/r['path']).is_file()]
 print(json.dumps({'required':len(spec['references']),'missing':missing,'training_started':False},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
