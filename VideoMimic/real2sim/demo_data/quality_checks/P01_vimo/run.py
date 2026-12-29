from pathlib import Path
import sys
import json
import pickle
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from stage0_preprocessing import vimo_3d_mesh
from vimo.models import get_hmr_vimo

root = Path('demo_data')
qa = Path(__file__).parent
model = get_hmr_vimo('assets/checkpoints/vimo_checkpoint.pth.tar', 'assets/configs/config_vimo.yaml')
vimo_3d_mesh.get_hmr_vimo = lambda **kwargs: model
infer = model.inference

def record_camera(*args, **kwargs):
    result = infer(*args, **kwargs)
    frames = [int(Path(f).stem) for f in args[0]]
    assert np.array_equal(result['frame'].numpy(), np.arange(len(frames)))
    np.savez(folder/'camera.npz', frames=frames, trans=result['pred_trans'].numpy(),
             cam=result['pred_cam'].numpy())
    return result

model.inference = record_camera

def verify():
    camera = np.load(folder/'camera.npz')
    frames = camera['frames']
    assert np.array_equal(frames, expected)
    assert len(list(output.glob('smpl_params_*.pkl'))) == len(frames)
    params = []
    points = []
    for frame in frames:
        with (output/f'smpl_params_{frame:05d}.pkl').open('rb') as f:
            data = pickle.load(f)
        assert set(data) == {1}
        item = data[1]['smpl_params']
        assert item['global_orient'].shape == (1,3,3)
        assert item['body_pose'].shape == (23,3,3)
        assert item['betas'].shape == (10,)
        params.append(item)
        pose = root/'input_2d_poses'/name/'cam01'/f'pose_{frame:05d}.json'
        points.append(json.loads(pose.read_text())['1']['keypoints'][5:17])
    rotations = np.stack([np.concatenate([x['global_orient'], x['body_pose']]) for x in params])
    shapes = np.stack([x['betas'] for x in params])
    trans = camera['trans'].reshape(len(frames),1,3)
    assert all(np.isfinite(x).all() for x in [rotations, shapes, trans, camera['cam']])
    orth = np.max(np.abs(rotations @ rotations.swapaxes(-1,-2) - np.eye(3)))
    det = np.max(np.abs(np.linalg.det(rotations)-1))
    assert max(orth,det) < 1e-3, (orth,det)
    joints = []
    with torch.no_grad():
        for i in range(0,len(frames),64):
            result = model.smpl.query(dict(pred_rotmat=torch.tensor(rotations[i:i+64],device='cuda'),
                                           pred_shape=torch.tensor(shapes[i:i+64],device='cuda')))
            joints.append(result.joints.cpu().numpy())
    xyz = np.concatenate(joints)[:,[5,2,6,3,7,4,12,9,13,10,14,11]] + trans
    assert np.isfinite(xyz).all() and (xyz[:,:,2] > 0).all()
    image = vimo_3d_mesh.cv2.imread(str(images/f'{frames[0]:05d}.jpg'))
    h,w = image.shape[:2]
    uv = xyz[:,:,:2]/xyz[:,:,2:] * np.hypot(w,h) + [w/2,h/2]
    points = np.asarray(points)
    errors = np.linalg.norm(uv - points[:,:,:2], axis=-1)
    valid = points[:,:,2] >= 0.5
    accepted = errors[valid]
    np.savez(folder/'projection.npz', frames=frames, xyz=xyz, uv=uv, vitpose=points, errors=errors, valid=valid)
    stats = dict(frames=len(frames), orth=float(orth), det=float(det), count=int(valid.sum()),
                 mean=accepted.mean(), median=np.median(accepted), p95=np.percentile(accepted,95),
                 max_frame=int(frames[np.where(valid,errors,-1).max(axis=1).argmax()]), maximum=accepted.max())
    (folder/'stats.json').write_text(json.dumps(stats, indent=2))
    print('PASS', folder, stats, flush=True)

for key, count in [('test',20), ('xiadun',329), ('hello',1906), ('zhuanti',1310)]:
    name = 'P01_' + ('xiadun' if key=='test' else key)
    folder = qa/key
    folder.mkdir(exist_ok=True)
    images = root/'input_images'/name/'cam01'
    masks = root/'input_masks'/name/'cam01'
    output = root/'input_3d_meshes'/name/'cam01'
    expected = np.arange(1,count+1)
    if key=='test':
        expected = np.arange(65,85)
        sample = folder/'masks'
        (sample/'json_data').mkdir(parents=True, exist_ok=True)
        for file in ['meta_data.json'] + [f'json_data/mask_{i:05d}.json' for i in expected]:
            if not (sample/file).exists():
                (sample/file).symlink_to((masks/file).resolve())
        masks = sample
        output = folder/'smpl'
    if not (folder/'stats.json').exists():
        vimo_3d_mesh.main(img_dir=str(images), mask_dir=str(masks), out_dir=str(output))
    verify()
