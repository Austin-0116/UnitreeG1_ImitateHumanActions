import cv2,sys,json,numpy as np
from pathlib import Path
q=Path(__file__).parent
for person in sys.argv[1:]:
    files=sorted(q.glob(person+'_*.json'))
    assert len(files)==6
    rows=[]
    totals=np.zeros(6,dtype=int)
    for f in files:
        s=json.loads(f.read_text())
        totals+=[s[k] for k in ['n','valid','wrists','knees','ankles','outside']]
        img=cv2.imread(str(f.with_suffix('.jpg')))
        cv2.putText(img,s['name'],(6,248),0,.55,(0,255,255),2)
        rows.append(cv2.resize(img,(540,192),interpolation=cv2.INTER_AREA))
    print(person,totals)
    cv2.imwrite(str(q/(person+'-vitpose.jpg')),cv2.vconcat(rows))
