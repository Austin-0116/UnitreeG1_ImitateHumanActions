from pathlib import Path
import h5py,csv,numpy as np
base=Path(__file__).parent
with h5py.File(base/'P01-xiadun-G1.h5') as f,(base/'P01-G1-mapping.csv').open('w',encoding='utf-8-sig') as stream:
    writer=csv.writer(stream)
    writer.writerow(['列号(从0起)','Stage 4关节','人体输入(SMPL从0起)','拟合依据','模型下限rad','模型上限rad','模型速度rad/s','本次限速rad/s','原始越界帧','原始峰速rad/s','约束后峰速rad/s','EDU候选处理'])
    for i,name in enumerate(f.attrs['joint_names']):
        side=int(name.startswith('right'))
        source=[f'髋{1+side}→膝{4+side}、膝{4+side}→踝{7+side}',f'踝{7+side}→足{10+side}、地面法向', '骨盆0→颈12、右肩17→左肩16',f'肩{16+side}→肘{18+side}、肘{18+side}→腕{20+side}']
        group=(0 if i%6<4 else 1) if i<12 else (2 if i<15 else 3)
        rule=['大腿与小腿方向、双足间距','足部水平朝向、足底朝上法线','躯干倾角、肩线朝向','上臂及前臂方向，舍弃手掌与手指姿态'][group]
        lo,hi,vel=f['limits'][i]
        raw=f['raw_joints'][:,i]
        peaks=[round(float(abs(np.diff(f[key][:,i])).max()*f.attrs['fps']),5) for key in ['raw_joints','joints']]
        writer.writerow([i,name,source[group],rule,lo,hi,vel,f['speed_cap'][i],int(((raw<lo)|(raw>hi)).sum()),*peaks,'缺此轴，需重新求解' if i in [13,14] else '按名称核对方向及零位'])
