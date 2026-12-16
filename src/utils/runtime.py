from pathlib import Path
import gc, random, json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
def device_name(value='auto'):
    if value!='auto': return value
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
def sync(device=None):
    device=device_name(device or 'auto')
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    elif str(device).startswith('mps'): torch.mps.synchronize()
def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def release():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
def read_image(path):
    from PIL import Image,ImageOps
    with Image.open(path) as im: return ImageOps.exif_transpose(im).convert('RGB')
def save_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
