from pathlib import Path
import time,sys,subprocess,h5py,os,fcntl
base=Path(__file__).parent
lock=(base/'cpu.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def run(script,*args):
    print(time.ctime(),name,script,*args)
    with (folder/(script+('_'+str(args[0]) if args else '')+'.log')).open('w') as log:
        subprocess.run([sys.executable,'-u',base/(script+'.py'),name,*map(str,args)],stdout=log,stderr=log,check=True)
for action in ['xiadun','handsup','hello','kiss','tabu','zhuanti']:
    for person in ['P02','P03','P04']:
        name=person+'_'+action
        folder=base/name
        if (folder/'verified').exists():continue
        while not (folder/'ready').exists():time.sleep(10)
        n=len(list((Path('demo_data/input_images')/name/'cam01').glob('*.jpg')))
        (folder/'input').mkdir(exist_ok=True)
        if not list((folder/'input').glob('*.h5')):run('build')
        for start in range(0,n-32,320):
            if not (folder/f'part_{start}.npz').exists():run('opt',start,min(n,start+352))
        run('merge')
        src=next((folder/'input').glob('*.h5'))
        out=Path('demo_data/output_megahunter_human_and_points')/('megahunter_'+src.name)
        with h5py.File(out) as f:
            assert len(f['our_pred_world_cameras_and_structure'])==n
            assert f['our_pred_humans_smplx_params/1/body_pose'].shape==(n,23,3,3)
        (folder/'verified').touch()
        (folder/'ready').unlink()
        src.unlink()
        for path in (folder/'raw').glob('[0-9]'*5+'.npy'):path.unlink()
        (folder/'cache.npz').unlink(missing_ok=True)
        print(time.ctime(),name,'verified')
