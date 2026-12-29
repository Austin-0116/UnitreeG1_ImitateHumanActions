from pathlib import Path
import cv2,numpy as np,json,csv
base=Path(__file__).parent
cv2.setNumThreads(1)
with (base/'foot_review.csv').open('w') as output:
    writer=csv.writer(output)
    writer.writerow(['sequence','frame','side','reference','confidence','toe_shift_px','ankle_shift_px','patch_correlation','patch_shift_px','stationary_candidate'])
    for path in sorted((base.parent/'P02_P04_3d').glob('P0?_*.csv')):
        seq=path.stem
        rows=np.loadtxt(path,delimiter=',',skiprows=1)
        hits=rows[:,1:3].astype(bool)
        missing=np.where(~hits.any(1))[0]
        if not len(missing):continue
        src=Path('demo_data/input_2d_poses')/seq/'cam01'
        points=np.array([json.loads(p.read_text())['1']['keypoints'][15:23] for p in sorted(src.glob('pose_*.json'))])
        assert len(points)==len(rows)
        def image(i):
            return cv2.imread(f'demo_data/input_images/{seq}/cam01/{i+1:05d}.jpg',0)
        candidates=np.zeros_like(hits)
        for side,indices in enumerate([[0,2,3],[1,5,6]]):
            foot=points[:,indices]
            reliable=foot[:,:,2].min(1)>=.5
            anchors=np.where(hits[:,side]&reliable)[0]
            for i in missing:
                ref=anchors[np.argmin(abs(anchors-i))]
                x,y=np.rint(foot[ref,1:,:2].mean(0)).astype(int)
                patch=image(ref)[y-35:y+25,x-35:x+35]
                crop=image(i)[y-75:y+65,x-75:x+75]
                _,score,_,pos=cv2.minMaxLoc(cv2.matchTemplate(crop,patch,cv2.TM_CCOEFF_NORMED))
                shift=np.linalg.norm(np.array(pos)-40)
                ankle,toe1,toe2=np.linalg.norm(foot[i,:,:2]-foot[ref,:,:2],axis=1)
                toe=max(toe1,toe2)
                candidates[i,side]=abs(ref-i)<=30 and reliable[i] and score>=.8 and shift<=8 and toe<=30 and ankle<=45
                writer.writerow([seq,i+1,['left','right'][side],ref+1,foot[i,:,2].min(),toe,ankle,score,shift,int(candidates[i,side])])
        np.savez(base/(seq+'_contact.npz'),original=hits,stationary_candidate=candidates,frames=rows[:,0])
        print(seq,len(missing),candidates.sum(0),candidates.any(1).sum())
