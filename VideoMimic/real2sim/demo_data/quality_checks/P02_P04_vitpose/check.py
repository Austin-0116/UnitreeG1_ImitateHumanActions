from pathlib import Path
import json,numpy as np,cv2,sys
q=Path(__file__).parent
data=q.parent.parent
for name in sys.argv[1:]:
    seq=Path(name)/'cam01'
    src=data/'input_images'/seq
    out=data/'input_2d_poses'/seq
    n=len(list(src.glob('*.jpg')))
    files=[f'pose_{i:05d}' for i in range(1,n+1)]
    assert sorted(p.stem for p in out.glob('*.json'))==files
    assert sorted(p.stem for p in (out/'vis').glob('*.jpg'))==files
    poses=[]
    thumbs=[]
    for i,key in enumerate(files):
        obj=json.loads((out/(key+'.json')).read_text())
        assert set(obj)=={'1'}
        poses.append(obj['1']['keypoints'])
    a=np.asarray(poses)
    assert a.shape==(n,133,3) and np.isfinite(a).all()
    body=a[:,5:17]
    good=body[:,:,2]>=.5
    xy=body[good][:,:2]
    counts=good.sum(0)
    stats=dict(name=name,n=n,valid=int(good.sum()),wrists=int(counts[4:6].sum()),knees=int(counts[8:10].sum()),ankles=int(counts[10:12].sum()),outside=int(np.any((xy<0)|(xy>=[1080,1920]),axis=1).sum()),min_frame=int(good.sum(1).min()))
    for i in [0,np.argmin(body[:,4:6,1].mean(1)),np.argmin(good.sum(1)),n//2,n-1]:
        img=cv2.imread(str(out/'vis'/(files[i]+'.jpg')))
        assert img.shape[:2]==(1920,1080)
        thumb=cv2.resize(img,(144,256),interpolation=cv2.INTER_AREA)
        cv2.putText(thumb,str(i+1),(5,20),0,.55,(0,255,255),1)
        thumbs.append(thumb)
    cv2.imwrite(str(q/(name+'.jpg')),cv2.hconcat(thumbs))
    (q/(name+'.json')).write_text(json.dumps(stats))
    print(stats)
