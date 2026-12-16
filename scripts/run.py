import argparse, json, os, time
from pathlib import Path
import yaml
from src.utils.runtime import ROOT,save_json,read_image,release,sync

def main():
    p=argparse.ArgumentParser(description='ProductMatch AI reproducible experiments')
    p.add_argument('--profile',choices=['smoke','quick','full'],default='quick'); p.add_argument('--config',type=Path);p.add_argument('--models',nargs='+');p.add_argument('--resume')
    p.add_argument('command',choices=['prepare','baselines','train','calibrate','benchmark','report','all','smoke-models','head','explain','ui']);args=p.parse_args()
    os.chdir(ROOT); config=yaml.safe_load((args.config or ROOT/f'configs/{args.profile}.yaml').read_text());command=args.command
    if command in ('prepare','all'):
        from src.data.prepare import prepare
        from scripts.download_data import download,candidates
        data=config.get('data',{}); raw=ROOT/data.get('raw_dir','data/raw'); count=int(data.get('products',480)); seed=int(data.get('seed',42))
        needs_download=not (raw/'styles.csv').exists() or not (raw/'images.csv').exists()
        if not needs_download:
            selected,_=candidates(raw,count,seed);needs_download=any(not (raw/'images'/f"{r['id']}.jpg").exists() for r in selected)
        if needs_download: download(count,seed,data.get('raw_dir','data/raw'))
        print(json.dumps(prepare(config),ensure_ascii=False,indent=2),flush=True)
    if command in ('baselines','all'):
        from src.evaluation.pipeline import baselines
        baselines(config)
    if command in ('train','all'):
        from src.training.lora import train
        train(config,resume=args.resume)
    if command in ('benchmark','calibrate','all'):
        from src.evaluation.pipeline import run
        run(config,args.models)
        from src.models.cascade import fit_and_evaluate
        fit_and_evaluate(config)
    if command in ('report','all','benchmark','baselines','calibrate'):
        from src.evaluation.pipeline import summarize
        print(summarize().to_string(index=False),flush=True)
        from src.evaluation.report import generate_report
        generate_report()
    if command=='head':
        from src.training.frozen_head import train_frozen_head
        train_frozen_head(config)
        from src.evaluation.pipeline import summarize
        from src.evaluation.report import generate_report
        summarize();generate_report()
    if command=='smoke-models': smoke_models(config,args.models)
    if command=='explain': explanation_examples(config)
    if command=='ui':
        import subprocess,sys
        subprocess.run([sys.executable,'-m','streamlit','run','app/Home.py','--server.address','127.0.0.1'],check=True)

def smoke_models(config,models=None):
    import numpy as np,pandas as pd
    from src.models.registry import create_matcher
    frame=pd.read_csv(ROOT/'data/processed/test.csv').head(4);images=[read_image(ROOT/p) for p in frame.image_path]; results={}
    for name in models or config['models']:
        print(f'SMOKE {name}',flush=True); m=create_matcher(name,device=config.get('device','auto'),cache_dir=None); t=time.perf_counter();m.load();load=time.perf_counter()-t
        singles=np.array([m.predict_score(i,t) for i,t in zip(images,frame.text)]);batch=m.predict_batch(images,frame.text.tolist())
        np.testing.assert_allclose(singles,batch,rtol=2e-4,atol=2e-4)
        if batch.shape!=(len(frame),) or not np.isfinite(batch).all(): raise AssertionError('Invalid output')
        results[name]={'scores':batch.tolist(),'single_batch_max_difference':float(abs(singles-batch).max()),'load_seconds':load,'device':str(m.device),'passed':True};m.unload();del m;release();save_json(ROOT/'reports/metrics/smoke_models.json',results)
        print(results[name],flush=True)

def explanation_examples(config):
    import numpy as np,pandas as pd
    from PIL import Image
    from src.models.registry import create_matcher
    from src.explainability.occlusion import explain,word_importance
    frame=pd.read_csv(ROOT/'data/processed/test.csv'); hard=frame[frame.negative_type=='hard'].iloc[0] if (frame.negative_type=='hard').any() else frame[frame.label==0].iloc[-1]
    pos=frame[(frame.product_id==hard.product_id)&(frame.label==1)].iloc[0];image=read_image(ROOT/hard.image_path)
    model=create_matcher('clip_lora',device=config.get('device','auto'));model.load()
    for label,row in [('positive',pos),('counterfactual',hard)]:
        result=explain(model,image,row.text,grid=6);result['overlay'].save(ROOT/f'reports/figures/xai_{label}.png');np.save(ROOT/f'reports/figures/xai_{label}.npy',result['heatmap'])
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,3,figsize=(12,4));ax[0].imshow(image);ax[0].set_title('Original');ax[1].imshow(result['heatmap'],cmap='coolwarm');ax[1].set_title('Raw score drop');ax[2].imshow(result['overlay']);ax[2].set_title(label)
        for a in ax:a.axis('off')
        fig.suptitle(row.text);fig.tight_layout();fig.savefig(ROOT/f'reports/figures/xai_{label}_panel.png',dpi=150);plt.close(fig)
        save_json(ROOT/f'reports/figures/xai_{label}.json',{'text':row.text,'pair_id':row.pair_id,'base_score':result['base_score'],'method':result['method'],'target':result['target'],'word_importance':word_importance(model,image,row.text)})
    image.save(ROOT/'reports/figures/xai_original.jpg');model.unload()

if __name__=='__main__':main()
