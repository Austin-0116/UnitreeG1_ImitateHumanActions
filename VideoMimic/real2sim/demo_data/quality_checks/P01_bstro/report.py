from pathlib import Path
import numpy as np
import cv2

qa = Path(__file__).parent
panels = []
for key in ('xiadun','hello','zhuanti'):
    path = qa/(key+'.csv')
    if not path.exists():
        continue
    data = np.loadtxt(path,delimiter=',',skiprows=1)
    left,right = data[:,1:3].astype(bool).T
    print(key, len(data),left.sum(), right.sum(),(left & right).sum(), (~left & ~right).sum())
    for name,mask in [('left',left),('right',right),('both off',left | right)]:
        edges = np.diff(np.r_[0,~mask,0].astype(int))
        runs = [(int(b-a),int(a+1),int(b)) for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1))]
        print(name,len(runs),sorted(runs,reverse=True)[:5])
    low = np.argmin(data[:,3:].min(axis=1))+1
    selection = [73,105,low] if key=='xiadun' else ([331,694,1206] if key=="zhuanti" else [1,953,low])
    row=[]
    for i in selection:
        image = cv2.imread(f'demo_data/input_images/P01_{key}/cam01/{i:05d}.jpg')
        thumb = cv2.resize(image,(225,400),interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(thumb,27,30,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
        cv2.putText(panel,f'{key}  #{i}',(7,19),0,.52,(255,255,255),1,cv2.LINE_AA)
        for j,side in enumerate('LR'):
            color = (126,235,145) if data[i-1,j+1] else (110,130,255)
            cv2.putText(panel,f'{side} {data[i-1,j+3]:.1%}',(8+112*j,448),0,.5,color,1,cv2.LINE_AA)
        row.append(panel)
    panels.append(np.hstack(row))
cv2.imwrite(str(qa/'contacts.jpg'),np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,82])
