from pathlib import Path
import time,json
import nbformat
from nbclient import NotebookClient
from src.utils.runtime import ROOT
if __name__=='__main__':
 results=[]
 for path in sorted((ROOT/'notebooks').glob('0[1-8]_*.ipynb')):
  print('EXECUTE',path.name,flush=True);started=time.perf_counter();nb=nbformat.read(path,as_version=4)
  client=NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}},record_timing=True)
  client.execute();nbformat.write(nb,path)
  results.append({'notebook':path.name,'executed':True,'seconds':time.perf_counter()-started,'code_cells':sum(c.cell_type=='code' for c in nb.cells)})
  (ROOT/'reports/metrics/notebooks.json').write_text(json.dumps(results,indent=2));print('DONE',results[-1],flush=True)
