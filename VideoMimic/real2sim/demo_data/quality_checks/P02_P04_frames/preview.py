from pathlib import Path
import numpy as np
import cv2
qa=Path(__file__).parent
for person in ['P02','P03','P04']:
    rows=[]
    for action in ['handsup','hello','kiss','tabu','xiadun','zhuanti']:
        files=sorted((Path('demo_data/input_images')/(person+'_'+action)/'cam01').glob('*.jpg'))
        assert files
        thumbs=[]
        for i in np.linspace(0,len(files)-1,5,dtype=int):
            image=cv2.imread(str(files[i]))
            thumb=cv2.resize(image,(144,256),interpolation=cv2.INTER_AREA)
            panel=cv2.copyMakeBorder(thumb,20,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
            cv2.putText(panel,f'{person} {action} {i+1}',(4,14),0,.37,(255,255,255),1,cv2.LINE_AA)
            thumbs.append(panel)
        rows.append(np.hstack(thumbs))
    cv2.imwrite(str(qa/(person+'.jpg')),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,86])
    print(person)
