"""Run beside the captured data with Python 3, NumPy, SciPy and Pillow."""
import csv,json,os,math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
os.chdir(Path(__file__).resolve().parent)
def read(f): return json.loads(Path(f).read_text())
def dump(f,obj): Path(f).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def table(f,rows):
    with open(f,'w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
labels=dict(hip_pitch='髋俯仰',hip_roll='髋侧摆',hip_yaw='髋旋转',knee='膝屈伸',ankle_pitch='踝俯仰',ankle_roll='踝侧倾',torso='腰偏航',waist_pitch='腰俯仰',waist_roll='腰侧倾',waist_yaw='腰偏航',shoulder_pitch='肩俯仰',shoulder_roll='肩侧举',shoulder_yaw='肩旋转',elbow_pitch='肘俯仰',elbow_roll='肘滚转',elbow='肘屈伸',wrist_pitch='腕俯仰',wrist_yaw='腕偏航',wrist_roll='腕滚转')
for k,v in enumerate('zero one two three four five six'.split()): labels[v]='手指轴 '+str(k)
for k,v in [('thumb','拇指'),('index','食指'),('middle','中指')]:
    for i in range(3):labels[f'hand_{k}_{i}']=v+'轴 '+str(i)
def cn(n):
    side='左' if n.startswith('left_') else '右' if n.startswith('right_') else ''
    return side+labels[n.removeprefix('left_').removeprefix('right_').removesuffix('_joint')]
def group(n):
    s=cn(n)
    return s[0]+'手' if '指' in s else s[0]+'腿' if s[1] in '髋膝踝' else '躯干' if s[0]=='腰' else s[0]+'臂'
def vec(a):return ' '.join(f'{v:.6f}' for v in a)
def fmt(v):return round(float(v),6)
def load(k):
    raw=read('lab'+k+'.json')
    J=raw['joints']
    assert raw['fixed_base'] and len(J)==(37 if k=='37' else 43)
    data=[]
    for i,x in enumerate(J):
        n=x['name']
        assert x['id']==i and abs(np.linalg.norm(x['world_axis'])-1)<1e-4
        lo,hi=x['joint_pos_limits']
        a,b=x['soft_joint_pos_limits']
        assert lo<=a<b<=hi and lo-1e-4<=x['default_joint_pos']<=hi+1e-4
        row=dict(ID=i,部位=group(n),中文名=cn(n),name=n,父连杆=x['parent'],子连杆=x['child'],关节局部轴=x['axis'],父系轴XYZ=vec(x['parent_axis']),世界轴XYZ=vec(x['world_axis']),世界坐标m=vec(x['xyz']))
        for key,val in zip(['默认','第120步','硬下限','硬上限','软下限','软上限'],[x['default_joint_pos'],x['joint_pos'],lo,hi,a,b]):
            row[key+'_rad']=fmt(val)
            row[key+'_deg']=fmt(math.degrees(val))
        row.update(当前速度_rad_s=fmt(x['joint_vel']),仿真速度限值_rad_s=fmt(x['joint_vel_limits']),软速度限值_rad_s=fmt(x['soft_joint_vel_limits']),仿真力矩限值_Nm=fmt(x['joint_effort_limits']))
        row.update(驱动组=x['actuator'][0],驱动配置力矩_Nm=fmt(x['actuator'][1]),驱动配置速度_rad_s=fmt(x['actuator'][2]))
        data.append(row)
    path='g1_joint_info' if k=='37' else 'g1_29dof_joint_info'
    table(path+'.csv',data)
    dump(path+'.json',dict(metadata={a:b for a,b in raw.items() if a!='joints'},joints=data))
    return {x['name']:x for x in J}
old,new=load('37'),load('29')
vm=read('vm_order.json')
xml=ET.parse(next(Path('.').glob('*foot.urdf')))
ur={j.get('name'):j for j in xml.findall('joint')}
assert set(vm)=={n for n,j in ur.items() if j.get('type')=='revolute'} and len(vm)==23
motors=list(range(19))+[22,23,24,25]
mapping=[]
for i,n in enumerate(vm):
    j=ur[n]
    axis=Rotation.from_euler('xyz',np.fromstring(j.find('origin').get('rpy','0 0 0'),sep=' ')).apply(np.fromstring(j.find('axis').get('xyz'),sep=' '))
    lim=[float(j.find('limit').get(k)) for k in ('lower','upper')]
    y=new[n]
    m=n.replace('waist_yaw_joint','torso_joint').replace('_elbow_joint','_elbow_pitch_joint')
    x=old.get(m)
    def compare(z):
        if not z:return ('','')
        return fmt(np.dot(axis,z['parent_axis'])),fmt(max(abs(np.array(lim)-z['joint_pos_limits'])))
    da,dl=compare(y)
    oa,ol=compare(x)
    note='缺少该轴' if x is None else '同名' if m==n else '需校准零位' if 'elbow' in n else '腰偏航候选'
    mapping.append(dict(VM序号=i,中文名=cn(n),VM及Lab29名称=n,VM父系轴=vec(axis),VM下限rad=lim[0],VM上限rad=lim[1],Lab29_ID=y['id'],Lab29父轴点积=da,Lab29最大限位差rad=dl,当前37_ID=x['id'] if x else '',当前37名称=m if x else '',当前37父轴点积=oa,当前37最大限位差rad=ol,当前37备注=note,示例电机槽未核实=motors[i],课程19候选='省略' if i in [5,11,13,14] else '保留'))
table('g1_joint_mapping.csv',mapping)
candidate=[j for j in mapping if j['课程19候选']=='保留']
assert len(candidate)==19 and all(j['当前37_ID']!='' for j in candidate)
assert all(j['Lab29父轴点积']>0.9999 and j['Lab29最大限位差rad']<1e-4 for j in mapping)
arms = {f'{side}_{axis}_joint' for side in ('left','right')
        for axis in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow')}
names = [j['VM及Lab29名称'] for j in candidate]
assert len(set(names)) == 19 and arms <= set(names)
assert not any('wrist' in n or 'hand' in n or 'finger' in n for n in names)
assert {n for n in names if 'shoulder' in n or 'elbow' in n} == arms
table('course19_candidate.csv',[dict(候选序号=i,中文名=j['中文名'],VM序号=j['VM序号'],名称=j['VM及Lab29名称'],Lab29_ID=j['Lab29_ID'],当前37_ID=j['当前37_ID'],实机编号='未核实',结构依据='旧方案假设肩3肘1' if j['VM及Lab29名称'] in arms else '第19轴暂定' if 'waist' in j['VM及Lab29名称'] else '旧方案假设每腿5轴，具体轴待核实') for i,j in enumerate(candidate)])
assert len({j['Lab29_ID'] for j in mapping})==23
print('Lab29 IDs', [j['Lab29_ID'] for j in mapping])
print('axis / range exceptions',[(j['中文名'],j['Lab29父轴点积'],j['Lab29最大限位差rad']) for j in mapping if j['Lab29父轴点积']<0.9999 or j['Lab29最大限位差rad']>0.0001])
print('old exact',len(set(vm)&old.keys()), 'max delta',max(j['Lab29最大限位差rad'] for j in mapping))
for k in old,new:
    print([(x['id'],cn(x['name']),fmt(x['joint_vel_limits']),fmt(x['joint_effort_limits'])) for x in list(k.values())[::5]])
    print('overshoots', [j['id'] for j in k.values() if not j['joint_pos_limits'][0]<=j['joint_pos']<=j['joint_pos_limits'][1]])
