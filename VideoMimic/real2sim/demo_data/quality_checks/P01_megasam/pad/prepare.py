from pathlib import Path
import cv2,numpy as np
root=Path(__file__).parent
seq=Path('P01_xiadun/cam01')
imgs=Path('input_images')/seq
masks=Path('input_masks')/seq/'mask_data'
for d in (imgs,masks):
    (root/d).mkdir(exist_ok=True,parents=True)
for i in range(61,85):
    jpg=imgs/f'{i:05d}.jpg'
    npz=masks/f'mask_{i:05d}.npz'
    rgb=cv2.imread(str('demo_data'/jpg))
    mask=np.load('demo_data'/npz)['mask']
    assert rgb.shape[:2]==mask.shape==(1920,1080)
    assert cv2.imwrite(str(root/jpg),cv2.copyMakeBorder(rgb,0,0,120,120,cv2.BORDER_REPLICATE),[cv2.IMWRITE_JPEG_QUALITY,98])
    np.savez_compressed(root/npz,mask=np.pad(mask,((0,0),(120,120))))
