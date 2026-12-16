from pathlib import Path
import json,sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.download_data import fetch

def prepare_external(n_per_category=16):
 import pandas as pd
 from PIL import Image
 url='https://datasets-server.huggingface.co/first-rows?dataset=srpone%2Fzooclaw-fashion-eval&config=default&split=corpus'
 payload=json.loads(fetch(url));pool=[x['row'] for x in payload['rows']];selected=[]
 for category in ['bag','bottom']:
  selected.extend([r for r in pool if r['category']==category][:n_per_category])
 out=ROOT/'data/raw/zooclaw';out.mkdir(parents=True,exist_ok=True)
 def one(row):
  target=out/f'{row["corpus_id"]}.jpg'
  if not target.exists():target.write_bytes(fetch(row['image']['src']))
  with Image.open(target) as im:im.verify()
  return row
 with ThreadPoolExecutor(max_workers=6) as executor:rows=list(executor.map(one,selected))
 manifest=[];texts={'bag':'A product photo of a bag, purse or pouch.','bottom':'A product photo of a lower-body garment.'}
 for row in rows:
  cid=f'zooclaw_{row["corpus_id"]}';category=row['category'];other='bottom' if category=='bag' else 'bag'
  for label,description in [(1,texts[category]),(0,texts[other])]:
   manifest.append(dict(pair_id=f'{cid}_{label}',product_id=cid,source_product_id=cid,image_path=f'data/raw/zooclaw/{row["corpus_id"]}.jpg',text=description,label=label,negative_type='positive' if label else 'easy',changed_attribute='' if label else 'category',original_attribute='' if label else category,modified_attribute='' if label else other,category=category,split='external',duplicate_group=cid,template_id=0))
 frame=pd.DataFrame(manifest)
 from src.data.prepare import group_duplicates
 import imagehash
 external_products=group_duplicates(frame.drop_duplicates('product_id')[['product_id','image_path']],4)
 primary=pd.read_csv(ROOT/'data/processed/products.csv')
 overlap=[]
 for r in external_products.itertuples():
  if any(imagehash.hex_to_hash(r.phash)-imagehash.hex_to_hash(h)<=4 for h in primary.phash):overlap.append(r.product_id)
 frame=frame[~frame.product_id.isin(overlap)].copy()
 groups=external_products.set_index('product_id').duplicate_group.to_dict()
 frame['duplicate_group']=frame.product_id.map(lambda x:'external_'+groups[x])
 frame.to_csv(ROOT/'data/processed/external.csv',index=False)
 (out/'audit.json').write_text(json.dumps({'products':frame.product_id.nunique(),'pairs':len(frame),'primary_phash_overlap_excluded':overlap,'duplicate_groups':frame.duplicate_group.nunique(),'design':'Convenience sample from first100 public corpus rows, balanced16 bag16 bottom; not representative full corpus.'},indent=2))
 (out/'provenance.json').write_text(json.dumps({'dataset':'srpone/zooclaw-fashion-eval','revision':'610b2f5b5135db5f6cc261c3a004546759d2fa8d','license':'CC-BY-NC-4.0','source':url,'design':'Category-only bag/bottom probe, conservative cross-category negatives; not original retrieval benchmark. No calibration or selection on external.','products':len(rows),'pairs':len(manifest),'records':[{k:v for k,v in row.items() if k!='image'} for row in rows]},indent=2))
 print(f'External products={len(rows)}, pairs={len(manifest)}')
 return manifest
if __name__=='__main__':prepare_external()
