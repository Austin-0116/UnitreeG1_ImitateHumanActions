import sys,json,cv2,numpy as np
from pathlib import Path
from collections import Counter
name=sys.argv[1]
n=dict(xiadun=329,hello=1906,zhuanti=1310)[name]
data=Path('demo_data')
src=data/'input_images'/('P01_'+name)/'cam01'
out=data/'input_masks'/('P01_'+name)/'cam01'
meta=json.loads((out/'meta_data.json').read_text())
ids=Counter()
expected={f'mask_{i:05d}' for i in range(1,n+1)}
assert {f.stem for f in (out/'mask_data').glob('*.npz')}==expected
assert {f.stem for f in (out/'json_data').glob('*.json')}==expected
samples={'xiadun':[9,40,73,145,209,273,320,329],'hello':[1,225,510,900,1144,1450,1700,1906],'zhuanti':[1,235,411,635,843,1048,1195,1310]}[name]
thumbs=[]
areas=[]
overlaps=[]
bad=[]
prev=None
for i in range(1,n+1):
    stem=f'mask_{i:05d}'
    rec=json.loads((out/'json_data'/(stem+'.json')).read_text())
    with np.load(out/'mask_data'/(stem+'.npz')) as f:
        a=f['mask']
    assert a.shape==(1920,1080)
    fg=a!=0
    count=np.count_nonzero(fg)
    areas.append(int(count))
    labels=rec['labels']
    ids.update(labels.keys())
    if not count or len(labels)!=1:
        bad.append(i)
    for k,b in labels.items():
        if not (0<=b['x1']<b['x2']<1080 and 0<=b['y1']<b['y2']<1920 and np.any(a==int(k))):
            bad.append(i)
    if prev is not None:
        overlaps.append(np.count_nonzero(prev&fg)/max(1,np.count_nonzero(prev|fg)))
    prev=fg
    if i in samples:
        img=cv2.imread(str(src/f'{i:05d}.jpg'))
        img[fg]=img[fg]*.55+np.array([100,240,25])*.45
        thumb=cv2.resize(img,(144,256),interpolation=cv2.INTER_AREA)
        cv2.putText(thumb,str(i),(4,18),0,.5,(0,255,255),1)
        thumbs.append(thumb)
q=data/'quality_checks/P01_full'
cv2.imwrite(str(q/(name+'.jpg')),cv2.hconcat(thumbs))
summary=dict(name=name,frames=n,ids=ids,meta_counts=meta['frame_counts'],bad=bad,minimum_pixels=min(areas),max_pixels=max(areas),min_iou=min(overlaps),min_iou_frame=int(np.argmin(overlaps))+2)
print(summary)
(q/(name+'.json')).write_text(json.dumps(summary,indent=2))
