import cv2,numpy as np,json
from pathlib import Path
q=Path(__file__).parent
rows=[]
for path in sorted(q.glob('P0*.csv')):
    a=np.loadtxt(path,delimiter=',',skiprows=1)
    misses=np.where(a[:,1:3].sum(1)==0)[0]+1
    if not len(misses): continue
    name=path.stem
    imgs=[]
    for i in misses[np.linspace(0,len(misses)-1,5,dtype=int)]:
        p=q.parent.parent/'input_images'/name/'cam01'/f'{i:05d}.jpg'
        img=cv2.imread(str(p))
        thumb=cv2.resize(img,(144,256),interpolation=cv2.INTER_AREA)
        cv2.putText(thumb,str(i),(4,20),0,.5,(0,255,255),1)
        imgs.append(thumb)
    row=cv2.hconcat(imgs)
    cv2.putText(row,name,(10,248),0,.6,(0,255,255),2)
    rows.append(row)
cv2.imwrite(str(q/'P02-P04-contact-review.jpg'),cv2.vconcat(rows))
