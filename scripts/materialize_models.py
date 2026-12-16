from pathlib import Path
import json,shutil
from huggingface_hub import snapshot_download
from src.utils.runtime import ROOT
KEYS={'openai/clip-vit-base-patch16':'clip','google/siglip-base-patch16-224':'siglip','Salesforce/blip-itm-base-coco':'blip','Marqo/marqo-fashionCLIP':'fashion_clip'}
def materialize():
 records=json.loads((ROOT/'reports/metrics/model_provenance.json').read_text())
 for record in records:
  source=Path(snapshot_download(record['repo'],revision=record['revision'],local_files_only=True))
  target=ROOT/'checkpoints/pretrained'/KEYS[record['repo']];target.mkdir(parents=True,exist_ok=True)
  for filename in record['files']:
   src=source/filename;dst=target/filename
   if src.is_file() and (not dst.exists() or dst.stat().st_size!=src.stat().st_size):shutil.copy2(src,dst)
  (target/'provenance.json').write_text(json.dumps(record,indent=2));print(target,flush=True)
if __name__=='__main__':materialize()
