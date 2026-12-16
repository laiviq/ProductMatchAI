from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi,snapshot_download
MODELS=['openai/clip-vit-base-patch16','google/siglip-base-patch16-224','Salesforce/blip-itm-base-coco','Marqo/marqo-fashionCLIP']
def fetch(repo):
    info=HfApi().model_info(repo); names=[f.rfilename for f in info.siblings]
    if repo=='Marqo/marqo-fashionCLIP': weights=['open_clip_pytorch_model.bin']
    elif 'model.safetensors' in names: weights=['model.safetensors']
    else: weights=['pytorch_model.bin']
    assets=[n for n in names if '/' not in n and (n.endswith('.json') or n.endswith('.txt') or n.endswith('.model') or n in weights)]
    print(repo,info.sha,assets,flush=True)
    snapshot_download(repo,revision="main",allow_patterns=assets,max_workers=3)
    return {'repo':repo,'revision':info.sha,'files':assets,'license':getattr(info.card_data,'license',None)}
if __name__=='__main__':
    import json
    from pathlib import Path
    with ThreadPoolExecutor(max_workers=2) as pool: records=list(pool.map(fetch,MODELS))
    p=Path('reports/metrics/model_provenance.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(records,indent=2))
