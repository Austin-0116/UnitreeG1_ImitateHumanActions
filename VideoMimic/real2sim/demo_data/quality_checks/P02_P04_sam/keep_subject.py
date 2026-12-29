import sys,json,shutil
from pathlib import Path
import numpy as np
name=sys.argv[1]
seq=Path('../../input_masks')/name/'cam01'
backup=Path('original')/name
report=Path(name+'.json')
backup.mkdir(parents=True,exist_ok=True)
def preserve(src):
    dst=backup/src.parent.name/src.name
    dst.parent.mkdir(exist_ok=True)
    if not dst.exists():
        shutil.copy2(src,dst)
    return dst
def save_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
stats=json.loads(preserve(report).read_text())
assert stats['ids']['1']==stats['frames']
meta=seq/'meta_data.json'
summary=json.loads(preserve(meta).read_text())
assert summary['most_persistent_id']==1
for i in sorted(set(stats['bad'])):
    mask=seq/'mask_data'/f'mask_{i:05d}.npz'
    label=seq/'json_data'/f'mask_{i:05d}.json'
    data=json.loads(preserve(label).read_text())
    assert '1' in data['labels']
    with np.load(preserve(mask)) as src:
        assert src.files==['mask']
        a=src['mask']
    assert (a==1).any()
    a[a!=1]=0
    tmp=mask.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,mask=a)
    tmp.replace(mask)
    for field in ('labels','areas'):
        data[field]={'1':data[field]['1']}
    data['area_ranking']=[1]
    save_json(label,data)
for field in ('avg_areas','frame_counts','total_areas'):
    summary[field]={'1':summary[field]['1']}
for field in ('all_instance_ids','sorted_by_avg_area'):
    summary[field]=[1]
for field in ('most_persistent_id','largest_area_id','highest_confidence_id'):
    summary[field]=1
save_json(meta,summary)
