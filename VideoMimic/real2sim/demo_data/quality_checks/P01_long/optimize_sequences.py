from pathlib import Path
import sys,subprocess,time
q=Path(__file__).parent
for name,n in [('hello',1906),('zhuanti',1310)]:
    folder=q/name
    while not (folder/'raw'/f'{n:05d}.npy').exists():
        time.sleep(10)
    if not list(Path('demo_data/input_megasam').glob(f'*P01_{name}_*subsample_1.h5')):
        subprocess.run([sys.executable,'-u',q/'build.py',name],check=True)
    for start in range(0,n,320):
        end=min(n,start+352)
        if end-start<=32: break
        if (folder/f'part_{start}.npz').exists(): continue
        print(name,start,end)
        with (folder/f'part_{start}.log').open('w') as log:
            subprocess.run([sys.executable,'-u',q/'opt.py',name,str(start),str(end)],stdout=log,stderr=log,check=True)
    subprocess.run([sys.executable,'-u',q/'merge.py',name],check=True)
