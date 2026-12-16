import numpy as np
from PIL import Image
from matplotlib import colormaps
def explain(matcher,image,text,grid=6):
    
    if not text.strip(): raise ValueError('Empty description')
    if not 2<=grid<=16: raise ValueError('grid must be between 2 and 16')
    image=image.convert('RGB'); w,h=image.size
    base=float(matcher.predict_score(image,text)); blurred=tuple(np.array(image).mean(axis=(0,1)).astype(int))
    cells=[]
    for row in range(grid):
        for col in range(grid):
            im=image.copy(); box=(col*w//grid,row*h//grid,(col+1)*w//grid,(row+1)*h//grid); im.paste(blurred,box); cells.append(im)
    scores=[]
    for start in range(0,len(cells),4): scores.extend(matcher.predict_batch(cells[start:start+4],[text]*len(cells[start:start+4])))
    signed=(base-np.asarray(scores)).reshape(grid,grid); heat=np.maximum(signed,0)
    normalized=heat/max(float(heat.max()),1e-9)
    high=np.array(Image.fromarray(np.uint8(normalized*255)).resize((w,h),Image.Resampling.BILINEAR))/255
    color=np.uint8(colormaps['turbo'](high)[:,:,:3]*255)
    overlay=Image.blend(image,Image.fromarray(color),.42)
    return {'heatmap':signed,'overlay':overlay,'base_score':base,'method':'Occlusion sensitivity (drop in raw matching score)','target':'matching raw score','grid':grid}
def word_importance(matcher,image,text):
    
    words=text.split(); base=matcher.predict_score(image,text)
    if len(words)<2: return []
    scores=matcher.predict_batch([image]*len(words),[' '.join(words[:i]+words[i+1:]) for i in range(len(words))])
    return [{'word':w,'score_drop':float(base-s)} for w,s in zip(words,scores)]
