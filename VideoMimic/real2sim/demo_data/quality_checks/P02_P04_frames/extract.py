from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,sys
sys.path.insert(0,str(Path.cwd()))
from utilities.extract_frames_from_video import main
root=Path('demo_data')
counts={"P02_handsup":1036,"P02_hello":1122,"P02_kiss":848,"P02_tabu":605,"P02_xiadun":1431,"P02_zhuanti":1280,"P03_handsup":828,"P03_hello":758,"P03_kiss":753,"P03_tabu":620,"P03_xiadun":1203,"P03_zhuanti":1752,"P04_handsup":441,"P04_hello":726,"P04_kiss":499,"P04_tabu":560,"P04_xiadun":449,"P04_zhuanti":1243}
assert len(counts)==18
def extract(name):
    count=counts[name]
    source=root/'videos'/name[:3]/(name+'.mp4')
    out=root/'input_images'/name/'cam01'
    temp=Path(__file__).parent/name
    assert source.is_file()
    if not out.exists():
        temp.mkdir(exist_ok=True)
        main(str(source),str(temp),0,count-1)
    directory=out if out.exists() else temp
    files=sorted(directory.glob('*.jpg'))
    assert len(files)==count
    for i,file in enumerate(files,1):
        assert file.name==f'{i:05d}.jpg'
        img=cv2.imread(str(file))
        assert img.shape==(1920,1080,3),file
    if directory==temp:
        out.parent.mkdir(exist_ok=True)
        temp.rename(out)
    print('PASS',name,count,flush=True)
cv2.setNumThreads(1)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(extract,counts))
print('DONE',sum(counts.values()))
