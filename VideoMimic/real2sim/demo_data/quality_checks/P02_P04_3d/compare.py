from pathlib import Path
import sys
import json
import pickle
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from stage0_preprocessing import vimo_3d_mesh
from vimo.models import get_hmr_vimo

root = Path('demo_data')
qa = Path(__file__).parent
model = get_hmr_vimo('assets/checkpoints/vimo_checkpoint.pth.tar', 'assets/configs/config_vimo.yaml')
from features import use_cache
imgs=sorted(Path('demo_data/input_images/P02_hello/cam01').glob('*.jpg'))[:35]
boxes=[]
for img in imgs:
    obj=json.loads(Path('demo_data/input_masks/P02_hello/cam01/json_data/mask_'+img.stem+'.json').read_text())['labels']['1']
    boxes.append([obj[k] for k in ('x1','y1','x2','y2')])
args=([str(i) for i in imgs],np.array(boxes,np.float32))
a=model.inference(*args)
use_cache(model)
b=model.inference(*args)
for k in a:
    print(k,(a[k]-b[k]).abs().max().item())
