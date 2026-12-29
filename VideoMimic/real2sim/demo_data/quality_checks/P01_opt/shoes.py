from pathlib import Path
import cv2,numpy as np
q=Path(__file__).parent
cv2.setNumThreads(2)
def crop(i):
    return cv2.imread(f'demo_data/input_images/P01_xiadun/cam01/{i:05d}.jpg',0)[1550:1780,235:845]
ref=crop(195)
rows=[]
for i in range(1,330):
    img=crop(i)
    row=[i]
    for x in [160,315]:
        tpl=ref[117:194,x:x+128]
        _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(img,tpl,cv2.TM_CCOEFF_NORMED))
        row.extend([u-x,v-117,score])
    rows.append(row)
a=np.array(rows)
np.savetxt(q/'shoes.csv',a,delimiter=',',header='frame,right_dx,right_dy,right_corr,left_dx,left_dy,left_corr')
print(a[196:204].round(2))
print(np.percentile(a[:,1:],[0,50,100],axis=0))
