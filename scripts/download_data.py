from __future__ import annotations
import argparse,csv,hashlib,io,json,random,time,urllib.request,zipfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='https://www.kaggle.com/api/v1/datasets/download/paramaggarwal/fashion-product-images-dataset/'
COLORS={'Black','White','Blue','Red','Green','Yellow','Pink','Brown','Grey','Navy Blue','Purple','Orange','Beige'}
ARTICLES={'Shirts','Tshirts','Jeans','Shorts','Sweatshirts','Dresses','Kurtas','Skirts','Jackets','Handbags','Backpacks','Flats','Sandals','Sports Shoes','Casual Shoes','Watches'}
def fetch(url):
 request=urllib.request.Request(url,headers={'User-Agent':'ProductMatchAI academic research/1.0'})
 for attempt in range(3):
  try:
   with urllib.request.urlopen(request,timeout=45) as r:return r.read()
  except Exception:
   if attempt==2:raise
   time.sleep(attempt+1)
def metadata(raw):
 raw.mkdir(parents=True,exist_ok=True)
 for name in ['styles.csv','images.csv']:
  if not (raw/name).exists():
   blob=fetch(BASE+'fashion-dataset%2F'+name)
   if blob.startswith(b'PK'):blob=zipfile.ZipFile(io.BytesIO(blob)).read(name)
   (raw/name).write_bytes(blob)
 view=json.loads(fetch('https://www.kaggle.com/api/v1/datasets/view/paramaggarwal/fashion-product-images-dataset'))
 (raw/'source.json').write_text(json.dumps({k:view.get(k) for k in ['ref','title','licenseName','currentVersionNumber','totalBytes','lastUpdated']},indent=2))
def candidates(raw,n,seed):
 rng=random.Random(seed)
 with (raw/'styles.csv').open() as f:
  reader=csv.reader(f);header=next(reader);rows=[];bad=0
  for values in reader:
   if len(values)!=len(header):bad+=1;continue
   row=dict(zip(header,values))
   if row['baseColour'] in COLORS and row['articleType'] in ARTICLES:rows.append(row)
 groups={}
 for row in rows:groups.setdefault(row['articleType'],[]).append(row)
 for group in groups.values():rng.shuffle(group)
 
 selected=[]
 while len(selected)<n and groups:
  for key in sorted(list(groups)):
   if groups[key]:selected.append(groups[key].pop())
   else:del groups[key]
   if len(selected)>=n:break
 return selected,bad
def download(products=480,seed=42,raw_dir='data/raw',workers=8):
 raw=ROOT/raw_dir;metadata(raw);selected,bad=candidates(raw,products,seed)
 with (raw/'images.csv').open() as f:urls={r['filename']:r['link'].replace('http:','https:',1) for r in csv.DictReader(f)}
 images=raw/'images';images.mkdir(exist_ok=True)
 def one(row):
  name=row['id']+'.jpg';target=images/name
  if not target.exists():
   try:target.write_bytes(fetch(urls[name]))
   except Exception as exc:return {'id':row['id'],'error':str(exc)}
  return None
 failures=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,future in enumerate(as_completed([pool.submit(one,r) for r in selected]),1):
   error=future.result()
   if error:failures.append(error)
   if i%50==0:print(f'Images {i}/{len(selected)}; failures {len(failures)}',flush=True)
 (raw/'selection.json').write_text(json.dumps({'requested':products,'seed':seed,'products':[r['id'] for r in selected],'malformed_metadata_rows_skipped':bad,'failures':failures},indent=2))
 print(json.dumps({'selected':len(selected),'downloaded':len(selected)-len(failures),'malformed_rows':bad}),flush=True)
 return selected
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--products',type=int,default=480);p.add_argument('--seed',type=int,default=42);p.add_argument('--raw-dir',default='data/raw');a=p.parse_args();download(a.products,a.seed,a.raw_dir)
