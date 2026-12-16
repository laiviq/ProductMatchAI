from pathlib import Path
import json,shutil
from huggingface_hub import HfApi,snapshot_download
from src.utils.runtime import ROOT
if __name__=='__main__':
 repo='Helsinki-NLP/opus-mt-ru-en';info=HfApi().model_info(repo)
 files=['config.json','pytorch_model.bin','source.spm','target.spm','tokenizer_config.json','vocab.json','generation_config.json']
 source=Path(snapshot_download(repo,revision=info.sha,allow_patterns=files,max_workers=3));target=ROOT/'checkpoints/pretrained/translation';target.mkdir(parents=True,exist_ok=True)
 for name in files:
  if (source/name).is_file():shutil.copy2(source/name,target/name)
 (target/'provenance.json').write_text(json.dumps({'repo':repo,'revision':info.sha,'license':getattr(info.card_data,'license',None),'use':'optional Russian→English input translation, not benchmark'},indent=2))
 print(target)
