from pathlib import Path
from functools import lru_cache
import sys
import runpy
import torch

root = Path.cwd()
sys.path.insert(0, str(root / "third_party/Grounded-SAM-2"))
sys.path.insert(0, str(root / "stage0_preprocessing"))
from sam2.utils import misc

def load_jpegs(video_path, image_size, offload_video_to_cpu,
               img_mean, img_std, **kwargs):
    assert offload_video_to_cpu
    files = sorted(Path(video_path).glob("*.jpg"), key=lambda f: int(f.stem))
    mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    class Frames:
        def __len__(self):
            return len(files)

        @lru_cache(maxsize=4)
        def __getitem__(self, index):
            raw, height, width = misc._load_img_as_tensor(str(files[index]), image_size)
            image = raw.to(dtype=torch.float32, memory_format=torch.contiguous_format)
            return image.sub_(mean).div_(std)

    frames = Frames()
    with misc.Image.open(files[0]) as first:
        width, height = first.size
    return frames, height, width

misc.load_video_frames_from_jpg_images = load_jpegs
runpy.run_path(str(root / "stage0_preprocessing/sam2_segmentation.py"), run_name="__main__")
