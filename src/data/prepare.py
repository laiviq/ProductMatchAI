from __future__ import annotations
import hashlib,json,random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageOps,ImageDraw
import imagehash
ROOT=Path(__file__).resolve().parents[2]
TEMPLATES=['A product photo of {color} {article}.','The pictured item is {color} {article}.']


TYPE_FAMILIES=[{'Jeans','Shorts','Skirts'},{'Shirts','Tshirts'},{'Handbags','Backpacks'}]
COLOR_FAMILIES={'Blue':'blue','Navy Blue':'blue','Red':'red','Pink':'red','Brown':'earth','Beige':'earth','Yellow':'yellow','Orange':'yellow'}
NEAR_COLORS=[{'Black','Grey'},{'White','Grey'},{'White','Beige'},{'Blue','Purple'},{'Navy Blue','Black'},{'Red','Purple'},{'Red','Orange'},{'Green','Yellow'}]

def conflicting_colors(a,b):
 
 if a==b or COLOR_FAMILIES.get(a,a)==COLOR_FAMILIES.get(b,b):return False
 return not any({a,b}.issubset(pair) for pair in NEAR_COLORS)
REQUIRED=['pair_id','product_id','source_product_id','image_path','text','label','negative_type','changed_attribute','original_attribute','modified_attribute','category','split','duplicate_group','template_id']

def group_duplicates(products:pd.DataFrame,distance:int=4)->pd.DataFrame:
 
 rows=products.copy().reset_index(drop=True);parent=list(range(len(rows)));hashes=[];sha=[];widths=[];heights=[]
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 def union(i,j):
  a,b=find(i),find(j)
  if a!=b:parent[max(a,b)]=min(a,b)
 for i,path in enumerate(rows.image_path):
  full=ROOT/path
  with Image.open(full) as im:
   im=ImageOps.exif_transpose(im).convert('RGB');widths.append(im.width);heights.append(im.height);hashes.append(imagehash.phash(im))
  sha.append(hashlib.sha256(full.read_bytes()).hexdigest())
  for j in range(i):
   if sha[i]==sha[j] or hashes[i]-hashes[j]<=distance:union(i,j)
 rows['duplicate_group']=[f'dup_{find(i):05d}' for i in range(len(rows))]
 rows['sha256']=sha;rows['phash']=[str(h) for h in hashes];rows['width']=widths;rows['height']=heights
 return rows

def split_products(products:pd.DataFrame,seed:int=42)->pd.DataFrame:
 rng=random.Random(seed);groups=list(products.duplicate_group.unique());rng.shuffle(groups)
 
 targets={'train':.70*len(products),'validation':.15*len(products),'test':.15*len(products)}
 counts={k:0 for k in targets};assign={};sizes=products.groupby('duplicate_group').size().to_dict()
 for group in groups:
  split=max(targets,key=lambda k:(targets[k]-counts[k])/max(targets[k],1))
  assign[group]=split;counts[split]+=sizes[group]
 result=products.copy();result['split']=result.duplicate_group.map(assign);return result

def describe(row,template_id):
 return TEMPLATES[int(template_id)].format(color=str(row['baseColour']).lower(),article=str(row['articleType']).lower())

def generate_pairs(products:pd.DataFrame,seed:int=42)->pd.DataFrame:
 rng=random.Random(seed);pairs=[]
 for split,frame in products.groupby('split',sort=False):
  records=frame.to_dict('records')
  for index,p in enumerate(records):
   base={k:p[k] for k in ['product_id','image_path','duplicate_group']};base.update(category=p['articleType'],split=split)
   def add(text,label,kind,source,template,changed='',original='',modified=''):
    pairs.append(dict(base,pair_id=f'{split}_{p["product_id"]}_{kind}_{template}',source_product_id=source['product_id'],text=text,label=label,negative_type=kind,changed_attribute=changed,original_attribute=original,modified_attribute=modified,template_id=template))
   for template in range(2):add(describe(p,template),1,'positive',p,template)
   easy=[q for q in records if q['masterCategory']!=p['masterCategory'] and q['duplicate_group']!=p['duplicate_group']]
   if easy:
    q=rng.choice(easy);template=index%2
    add(describe(q,template),0,'easy',q,template,'category',p['masterCategory'],q['masterCategory'])
   
   color_donors=[q for q in records if q['articleType']==p['articleType'] and conflicting_colors(q['baseColour'],p['baseColour']) and q['duplicate_group']!=p['duplicate_group']]
   family=next((f for f in TYPE_FAMILIES if p['articleType'] in f),set())
   type_donors=[q for q in records if q['articleType'] in family and q['articleType']!=p['articleType'] and q['duplicate_group']!=p['duplicate_group']]
   template=1-index%2
   if type_donors and index%4==0:
    q=rng.choice(type_donors);counter=dict(p,articleType=q['articleType'])
    add(describe(counter,template),0,'hard',q,template,'articleType',p['articleType'],q['articleType'])
   elif color_donors and p['articleType']!='Watches':
    q=rng.choice(color_donors);counter=dict(p,baseColour=q['baseColour'])
    add(describe(counter,template),0,'hard',q,template,'baseColour',p['baseColour'],q['baseColour'])
   elif type_donors:
    q=rng.choice(type_donors);counter=dict(p,articleType=q['articleType'])
    add(describe(counter,template),0,'hard',q,template,'articleType',p['articleType'],q['articleType'])
 return pd.DataFrame(pairs,columns=REQUIRED)

def validate_pairs(products:pd.DataFrame,pairs:pd.DataFrame)->dict:
 errors=[];byid=products.set_index('product_id').to_dict('index')
 for group_col in ['product_id','duplicate_group']:
  overlap=products.groupby(group_col).split.nunique().gt(1)
  if overlap.any():errors.append(f'{group_col} crosses splits')
 if pairs.pair_id.duplicated().any():errors.append('duplicate pair ids')
 for row in pairs.to_dict('records'):
  p=byid[row['product_id']];q=byid[row['source_product_id']]
  if p['split']!=row['split'] or q['split']!=row['split']:errors.append('cross-split donor')
  expected=1 if row['negative_type']=='positive' else 0
  if row['label']!=expected:errors.append('incorrect binary label')
  if row['negative_type']=='hard':
   attr=row['changed_attribute']
   if attr not in ['baseColour','articleType']:errors.append('unsupported visual attribute')
   elif row['original_attribute']==row['modified_attribute']:errors.append('unchanged hard attribute')
   elif row['original_attribute']!=p[attr] or row['modified_attribute']!=q[attr]:errors.append('hard attribute does not match product/donor metadata')
   elif attr=='baseColour' and not conflicting_colors(p[attr],q[attr]):errors.append('near-shade color negative')
   elif attr=='articleType' and not any({p[attr],q[attr]}.issubset(f) for f in TYPE_FAMILIES):errors.append('ambiguous article-type negative')
   else:
    counter=dict(p);counter[attr]=row['modified_attribute']
    if row['text']!=describe(counter,row['template_id']):errors.append('hard changes more than one field')
  if row['negative_type']=='easy' and p['masterCategory']==q['masterCategory']:errors.append('easy category unchanged')
 if errors:raise ValueError(sorted(set(errors)))
 return {'passed':True,'errors':[], 'product_split_disjoint':True,'duplicate_group_split_disjoint':True,'donors_within_split':True,'labels_valid':True,'hard_single_visual_attribute':True,'pairs':len(pairs)}

def review_sheet(products,pairs,path,n=24):
 
 selected=pairs[pairs.negative_type=='hard'].sample(min(n,len(pairs[pairs.negative_type=='hard'])),random_state=42)
 selected.to_csv(path.with_suffix('.csv'),index=False)
 canvas=Image.new('RGB',(960,((len(selected)+5)//6)*240),'#f1f5f9');draw=ImageDraw.Draw(canvas)
 for i,row in enumerate(selected.to_dict('records')):
  with Image.open(ROOT/row['image_path']) as im:
   im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((150,175));x=(i%6)*160;y=(i//6)*240;canvas.paste(im,(x+(150-im.width)//2,y))
  label=f'{row["product_id"]}: {row["original_attribute"]}\n-> {row["modified_attribute"]}'
  draw.text((x+3,y+178),label,fill='black')
 canvas.save(path)

def prepare(config:dict)->dict:
 dc=config.get('data',{});n=int(dc.get('products',480));seed=int(dc.get('seed',config.get('seed',42)));raw=ROOT/dc.get('raw_dir','data/raw')
 from scripts.download_data import candidates
 if not (raw/'styles.csv').exists():raise FileNotFoundError('Run python -m scripts.download_data --products '+str(n))
 selected,bad=candidates(raw,n,seed);rows=[];invalid=[]
 exclusions=json.loads((raw/'manual_exclusions.json').read_text()) if (raw/'manual_exclusions.json').exists() else {}
 for p in selected:
  if p['id'] in exclusions:
   invalid.append({'product_id':p['id'],'reason':exclusions[p['id']],'quarantine':'visual_audit'});continue
  path=raw/'images'/f'{p["id"]}.jpg'
  if not path.exists():invalid.append({'product_id':p['id'],'reason':'image_missing'});continue
  try:
   with Image.open(path) as im:im.verify()
  except Exception as exc:invalid.append({'product_id':p['id'],'reason':str(exc)});continue
  p=dict(p,product_id=str(p['id']),image_path=str(path.relative_to(ROOT)));rows.append(p)
 if len(rows)<20:raise ValueError('Insufficient downloaded real images; run scripts.download_data first')
 products=split_products(group_duplicates(pd.DataFrame(rows),int(dc.get('phash_distance',4))),seed)
 pairs=generate_pairs(products,seed);audit=validate_pairs(products,pairs)
 out=ROOT/'data/processed';out.mkdir(parents=True,exist_ok=True)
 products.to_csv(out/'products.csv',index=False)
 for split in ['train','validation','test']:pairs[pairs.split==split].to_csv(out/f'{split}.csv',index=False)
 audit.update(color_negative_policy='Exclude same hue families and explicitly adjacent shades; see conflicting_colors()',type_negative_policy='Only jeans/shorts/skirts, shirts/tshirts, handbags/backpacks.',requested_products=n,unique_products=len(products),duplicate_groups=products.duplicate_group.nunique(),duplicate_group_sizes=products.groupby('duplicate_group').size().value_counts().sort_index().to_dict(),product_splits=products.split.value_counts().to_dict(),pair_splits=pairs.split.value_counts().to_dict(),categories=products.articleType.value_counts().to_dict(),colors=products.baseColour.value_counts().to_dict(),negative_types=pairs.negative_type.value_counts().to_dict(),hard_attributes=pairs[pairs.negative_type=='hard'].changed_attribute.value_counts().to_dict(),templates_by_label=pd.crosstab(pairs.template_id,pairs.label).to_dict(),malformed_metadata_rows_skipped=bad,invalid_images=invalid,seed=seed,phash_hamming_distance=int(dc.get('phash_distance',4)),manual_review='Sample sheet generated; human visual verification is separate from automatic pair validation.',pair_limitations=['Catalog color can be ambiguous for multicolored products.','Near duplicate grouping uses pHash64 distance; no method guarantees all visual duplicates.','Watch colors are not used as hard negatives: dial/strap ambiguity.'])
 review_path=ROOT/'data/examples/visual_audit.json'
 if review_path.exists():
  audit['visual_audit']=json.loads(review_path.read_text())
  audit['manual_review']='24 images reviewed with AI assistance; two excluded before training. Full manual review is incomplete.'
 (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
 examples=ROOT/'data/examples';examples.mkdir(exist_ok=True)
 review_sheet(products,pairs,examples/'manual_review.png')
 test=pairs[pairs.split=='test'];chosen=[]
 for kind,attr in [('positive',None),('easy',None),('hard','baseColour'),('hard','articleType')]:
  subset=test[test.negative_type==kind]
  if attr:subset=subset[subset.changed_attribute==attr]
  if len(subset):chosen.append(subset.iloc[0].to_dict())
 (examples/'examples.json').write_text(json.dumps(chosen,ensure_ascii=False,indent=2))
 _eda(products,pairs)
 return audit

def _eda(products,pairs):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=ROOT/'reports/figures';out.mkdir(parents=True,exist_ok=True)
 fig,axes=plt.subplots(2,2,figsize=(14,9))
 for series,ax,title in [(products.articleType.value_counts(),axes[0,0],'Article types'),(products.baseColour.value_counts(),axes[0,1],'Catalog colors'),(pairs.negative_type.value_counts(),axes[1,0],'Pair types'),(products.split.value_counts(),axes[1,1],'Products by split')]:
  series.plot.bar(ax=ax,color='#2563eb');ax.set_title(title);ax.tick_params(axis='x',rotation=65)
 fig.tight_layout();fig.savefig(out/'dataset_eda.png',dpi=150);plt.close(fig)
