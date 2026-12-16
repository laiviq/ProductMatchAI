from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils.runtime import ROOT,read_image,save_json,release
from src.models.registry import create_matcher
from src.explainability.blip_gradcam import explain_blip
from src.explainability.occlusion import explain

def run():
 import yaml
 config=yaml.safe_load((ROOT/'configs/quick.yaml').read_text());product_id=config.get('explainability',{}).get('example_product_id',12004)
 frame=pd.read_csv(ROOT/'data/processed/test.csv');hard=frame[(frame.negative_type=='hard')&(frame.changed_attribute=='baseColour')&(frame.product_id==product_id)].iloc[0];positive=frame[(frame.product_id==hard.product_id)&(frame.label==1)&(frame.template_id==hard.template_id)].iloc[0];image=read_image(ROOT/hard.image_path);records=[]
 image.save(ROOT/'reports/figures/xai_original.jpg')
 for name in ('clip','siglip','clip_lora','blip'):
  matcher=create_matcher(name,device='auto');matcher.load();maps=[]
  for case,row in [('positive',positive),('counterfactual',hard)]:
   result=explain_blip(matcher,image,row.text) if name=='blip' else explain(matcher,image,row.text,grid=6)
   output=ROOT/f'reports/figures/{name}_xai_{case}';result['overlay'].save(str(output)+'.png');np.save(str(output)+'.npy',result['heatmap'])
   record={k:result[k] for k in ('base_score','method','target','gradient_l1','all_zero_map','tokens') if k in result};record.update(model=name,case=case,text=row.text,pair_id=row.pair_id,image_path=hard.image_path,heatmap_shape=list(result['heatmap'].shape));save_json(str(output)+'.json',record);records.append(record);maps.append(result)
  fig,ax=plt.subplots(1,4,figsize=(15,4));ax[0].imshow(image);ax[0].set_title('Original');ax[1].imshow(maps[0]['overlay']);ax[1].set_title('Correct description');ax[2].imshow(maps[1]['overlay']);ax[2].set_title('Counterfactual color');delta=maps[1]['heatmap']-maps[0]['heatmap'];v=max(abs(delta).max(),1e-10);ax[3].imshow(delta,cmap='RdBu',vmin=-v,vmax=v);ax[3].set_title('Difference of raw maps')
  for a in ax:a.axis('off')
  fig.suptitle(name+' | '+positive.text+' → '+hard.text,fontsize=10);fig.tight_layout();fig.savefig(ROOT/f'reports/figures/{name}_xai_comparison.png',dpi=150);plt.close(fig)
  if name=='blip':
   word=explain_blip(matcher,image,positive.text,word=str(positive.text).split()[4]);word['overlay'].save(ROOT/'reports/figures/blip_word_xai.png');records.append({'model':'blip','case':'word','word':word['word'],'tokens':word['tokens'],'gradient_l1':word['gradient_l1'],'method':word['method']})
  matcher.unload();del matcher;release();print('XAI',name,flush=True)
 save_json(ROOT/'reports/metrics/explainability.json',records)
if __name__=='__main__':run()
