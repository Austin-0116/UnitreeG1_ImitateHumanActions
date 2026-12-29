from pathlib import Path
import pickle
import json
import os
import sys
import csv
import numpy as np
import bstro_checked as model

root = Path('demo_data')
qa = Path(__file__).parent
seg = json.loads(Path('assets/body_models/smpl/smpl_vert_segmentation.json').read_text())
feet = [seg[foot+'Foot'] for foot in ('left','right')]
model.cv2.setNumThreads(2)
infer = model.run_inference

def check(path):
    with path.open('rb') as f:
        data = pickle.load(f)
    assert set(data) == {1}
    item = data[1]
    p = item['frame_contact_vertices'].reshape(-1)
    assert p.shape == (6890,) and np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
    ratios = [float((p[indices] > 0.98).mean()) for indices in feet]
    flags = [int(item[side+'_foot_contact']) for side in ('left','right')]
    assert flags == [int(x > 0.25) for x in ratios]
    return [int(path.stem), *flags, *ratios]

def process(args, network, smpl, sampler):
    for directory in sorted((root/'input_images').glob('P0[234]_*')):
        name=key=directory.name
        count=len(list((directory/'cam01').glob('*.jpg')))
        assert count>0
        images = root/'input_images'/name/'cam01'
        boxes = root/'input_masks'/name/'cam01'/'json_data'
        output = root/'input_contacts'/name/'cam01' if count else qa/'test'
        frames = list(range(1,count+1)) if count else [9,40,73,105,145,175,209,237,273,310]
        assert all((images/f'{i:05d}.jpg').is_file() and (boxes/f'mask_{i:05d}.json').is_file() for i in frames)
        output.mkdir(parents=True, exist_ok=True)
        pending = [i for i in frames if not (output/f'{i:05d}.pkl').exists()]
        from tempfile import TemporaryDirectory
        for start in range(0,len(pending),64):
            batch = pending[start:start+64]
            with TemporaryDirectory(dir=qa) as tmp:
                args.video_dir = args.bbox_dir = tmp
                for i in batch:
                    for file in [images/f'{i:05d}.jpg', boxes/f'mask_{i:05d}.json']:
                        (Path(tmp)/file.name).symlink_to(file.resolve())
                results = infer(args,network,smpl,sampler)
                assert set(results) == {f'{i:05d}' for i in batch}
                for stem,data in results.items():
                    file = Path(tmp)/(stem+'.pkl')
                    file.write_bytes(pickle.dumps(data))
                    check(file)
                    file.rename(output/file.name)
            print(key,batch[-1],flush=True)
        assert len(list(output.glob('*.pkl'))) == len(frames)
        rows = [check(output/f'{i:05d}.pkl') for i in frames]
        with (qa/(key+'.csv')).open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['frame','left','right','left_ratio','right_ratio'])
            writer.writerows(rows)
        flags = np.array(rows)[:,1:3].astype(int)
        print('PASS',key,len(rows),'left/right',flags.sum(0),'both',flags.all(1).sum(),'neither',(~flags.any(1)).sum(),flush=True)
        if key == 'test' and 'sample' in sys.argv:
            break
    return {}

model.run_inference = process
model.main(model.Args(output_dir=str(qa),config_name='third_party/bstro/metro/modeling/bert/bert-base-uncased/config.json'))
