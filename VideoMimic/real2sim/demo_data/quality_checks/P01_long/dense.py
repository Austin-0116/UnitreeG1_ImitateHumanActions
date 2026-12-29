# Copyright (c) Berkeley VideoMimic team.
# All rights reserved.
# 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# 
# For questions or issues, please contact Hongsuk Choi (redstonepo@gmail.com)

# CUDA_VISIBLE_DEVICES=1 python run_all.py --img_path DAVIS --iterate --delta

import os
import sys
import glob
import argparse
import torch
import pickle
import torch.nn.functional as F
import numpy as np
import cv2
import imageio
import os.path as osp
from PIL import Image
from timeit import default_timer as timer
from tqdm import tqdm
from torchvision.transforms import Compose
import PIL

# Append necessary directories to sys.path
current_dir = os.path.dirname(os.path.abspath('stage1_reconstruction/megasam_reconstruction.py'))
project_root = os.path.dirname(current_dir)
megasam_package_path = os.path.join(project_root, "third_party/megasam-package")

sys.path.append(megasam_package_path)
sys.path.append(os.path.join(megasam_package_path, 'Depth-Anything'))
sys.path.append(os.path.join(megasam_package_path, 'UniDepth'))
sys.path.append(os.path.join(megasam_package_path, "base/droid_slam"))
sys.path.append(os.path.join(megasam_package_path, 'cvd_opt/core'))
sys.path.append(os.path.join(megasam_package_path, 'cvd_opt'))
sys.path.append(os.path.join(megasam_package_path, "base/droid_slam"))

from raft import RAFT
from droid import Droid
from core.utils.utils import InputPadder
from pathlib import Path  # pylint: disable=g-importing-member
from lietorch import SE3
from depth_anything.dpt import DPT_DINOv2
from depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize
from unidepth.models import UniDepthV2
from unidepth.utils import colorize, image_grid
from camera_tracking_scripts.test_demo import droid_slam_optimize, return_full_reconstruction
from preprocess_flow import prepare_img_data, process_flow
from cvd_opt import cvd_optimize
from run_all import demo_unidepth, demo_depthanything



print("imports ready")
cv2.setNumThreads(1)
model=UniDepthV2.from_pretrained('lpiccinelli/unidepth-v2old-vitl14').cuda().eval()
for name in ['hello','zhuanti']:
    q=Path(__file__).parent/name/'raw'
    q.mkdir(parents=True,exist_ok=True)
    files=sorted(Path('demo_data/input_images/P01_'+name+'/cam01').glob('*.jpg'))
    for i in range(0,len(files),4):
        batch=files[i:i+4]
        if all((q/(p.stem+'.npy')).exists() for p in batch): continue
        images=np.stack([cv2.resize(cv2.imread(str(p)),(360,640),interpolation=cv2.INTER_AREA)[:,:,::-1] for p in batch])
        with torch.no_grad():
            depths=model.infer(torch.from_numpy(images).permute(0,3,1,2))['depth'][:,0].cpu().numpy()
        assert len(depths)==len(batch) and np.isfinite(depths).all() and depths.min()>0
        for p,z in zip(batch,depths):
            a=cv2.resize(z,(288,512),interpolation=cv2.INTER_AREA)
            tmp=q/(p.stem+'.tmp.npy')
            np.save(tmp,a)
            tmp.replace(q/(p.stem+'.npy'))
        if i%80==0: print(name,i,len(files))
    print(name,'complete')
