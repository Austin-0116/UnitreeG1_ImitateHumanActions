from pathlib import Path
import numpy as np,json,csv
q=Path(__file__).parent
joints=['L_shoulder','R_shoulder','L_elbow','R_elbow','L_wrist','R_wrist','L_hip','R_hip','L_knee','R_knee','L_ankle','R_ankle']
with (q/'low-confidence.csv').open('w') as out:
    writer=csv.writer(out)
    writer.writerow(['sequence','frame','joint','score','x','y'])
    for path in sorted(q.glob('P0*.json')):
        src=q.parent.parent/'input_2d_poses'/path.stem/'cam01'
        a=np.array([json.loads(f.read_text())['1']['keypoints'][5:17] for f in sorted(src.glob('pose*.json'))])
        misses=np.argwhere(a[:,:,2]<.5)
        assert len(misses)==len(a)*12-json.loads(path.read_text())['valid']
        for i,j in misses:
            x,y,score=a[i,j]
            writer.writerow([path.stem,i+1,joints[j],score,x,y])
        if len(misses):
            print(path.stem,len(misses),len(np.unique(misses[:,0])),np.bincount(misses[:,1],minlength=12))
