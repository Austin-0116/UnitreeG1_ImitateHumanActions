from pathlib import Path
import cv2
import numpy as np

qa = Path(__file__).parent
links = [(0,1),(0,2),(2,4),(1,3),(3,5),(0,6),(1,7),(6,7),(6,8),(8,10),(7,9),(9,11)]
rows = []
for action, frames in [('xiadun',[73,105,145]),('hello',[1131,1140,1150]),('zhuanti',[957,958,959])]:
    if not (qa/action/"projection.npz").exists(): continue
    data = np.load(qa/action/'projection.npz')
    row = []
    for frame in frames:
        image = cv2.imread(f'demo_data/input_images/P01_{action}/cam01/{frame:05d}.jpg')
        for x,y,score in data['vitpose'][frame-1]:
            if score>=0.5:
                cv2.circle(image,(round(x),round(y)),16,(0,215,255),-1)
        points = data['uv'][frame-1].round().astype(int)
        for a,b in links:
            cv2.line(image,points[a],points[b],(255,235,0),9,cv2.LINE_AA)
        for point in points:
            cv2.circle(image,point,10,(255,235,0),-1)
        image = cv2.resize(image,(270,480),interpolation=cv2.INTER_AREA)
        cv2.rectangle(image,(0,0),(269,30),(25,25,25),-1)
        cv2.putText(image,f'{action}  #{frame}',(9,21),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
        row.append(image)
    rows.append(np.hstack(row))
    cv2.imwrite(str(qa/(action+'.jpg')),rows[-1])
