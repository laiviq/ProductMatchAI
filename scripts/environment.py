import json,platform,shutil,psutil,torch
from src.utils.runtime import ROOT
if __name__=='__main__':
 info={'platform':platform.platform(),'python':platform.python_version(),'memory_total_gib':psutil.virtual_memory().total/2**30,'memory_available_gib':psutil.virtual_memory().available/2**30,'disk_free_gib':shutil.disk_usage(ROOT).free/2**30,'torch':torch.__version__,'mps_available':torch.backends.mps.is_available(),'cuda_available':torch.cuda.is_available(),'cpu_threads':torch.get_num_threads()}
 print(json.dumps(info,indent=2));(ROOT/'reports/metrics/environment.json').write_text(json.dumps(info,indent=2))
