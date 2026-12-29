from build_report import *
font=os.environ.get('CJK_FONT','C:/Windows/Fonts/msyh.ttc')
ink='#15314A'; gray='#46617A'; bg='#F4F7FB'; teal='#00796D'; blue='#205C9F'; orange='#B64A22'
def start(w,h,title,sub):
    global im,d
    im=Image.new('RGB',(w,h),bg);d=ImageDraw.Draw(im)
    d.rectangle((0,0,w,158),fill=ink)
    t(54,52,title,44,'white'); t(56,116,sub,24,'#D1E8EE')
def t(x,y,s,size=22,col=ink,a='lm'):
    d.text((x,y),s,font=ImageFont.truetype(font,size),fill=col,anchor=a)
def dot(x,y,r,c):d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def line(points,c,w):d.line(points,fill=c,width=w,joint='curve')
J=list(old.values())
start(1500,1360,'G1   /   当前模型的 37 个关节','正面示意   •   数字为 G1_CFG 的仿真 ID，从 0 开始。手指轴沿用模型编号。')
t(750,207,'躯干    02  腰偏航',26,orange,'mm')
for s in [-1,1]:
    left=s==1
    def point(x,y):return (750+s*x,y)
    x0=1030 if left else 52
    c=teal if left else blue
    t(x0,240,'机器人左侧' if left else '机器人右侧',31,c)
    for i,idx in enumerate(([5,9,13,17,21,25,31,35,24,30,23,29,0,3,7,11,15,19] if left else [6,10,14,18,22,28,34,36,27,33,26,32,1,4,8,12,16,20])):
        yy=309+51*i+(18 if i>=5 else 0)+(22 if i>=12 else 0)
        if i in [0,5,12]:line([(x0,yy-31),(x0+408,yy-31)],'#BACDD8',2)
        t(x0,yy,f'{idx:02d}',25,c);t(x0+68,yy,cn(J[idx]['name']),23)
        t(x0+400,yy,J[idx]['name'].split('_',1)[1][:-6],19,gray,'rm')
    for path in [[(0,405),(129,405),(177,574),(219,740)],[(0,700),(92,740),(100,944),(105,1131),(148,1150)]]:
        line([point(*p) for p in path],c,29)
    for x,y,txt in [(150,421,'05 / 09 / 13' if left else '06 / 10 / 14'),(176,574,'17 / 21' if left else '18 / 22'),(198,780,'手指'),(108,734,'00 / 03 / 07' if left else '01 / 04 / 08'),(100,944,'11' if left else '12'),(104,1131,'15 / 19' if left else '16 / 20')]:
        xx=point(x,y)[0];w=max(44,len(txt)*6+11)
        d.rounded_rectangle((xx-w,y-25,xx+w,y+25),14,fill=c,outline='white',width=3)
        t(xx,y,txt,19,'white','mm')
d.rounded_rectangle((699,260,801,373),37,fill=ink)
d.rounded_rectangle((710,292,790,319),11,fill='#92CEC9')
d.polygon([(681,388),(819,388),(799,680),(701,680)],fill=ink)
t(750,495,'G1',41,'white','mm')
dot(750,687,32,orange);t(750,687,'02',23,'white','mm')
t(750,1294,'每侧 6 个腿轴、5 个臂轴和 7 个手指轴，另有 1 个腰轴。图中位置按部位分组，不按实际尺寸绘制。',22,gray,'mm')
im.save('g1_joint_structure.png')
start(1500,2170,'G1   /   关节角度范围','G1_CFG   •   单位为度    |    浅蓝为硬限位，深绿为软限位，橙点为默认角度。右侧列出硬限位。')
def x(v):return 383+(v+180)*2.13
for v in range(-180,211,60):
    t(x(v),214,str(v)+'°',21,gray,'mm')
    line([(x(v),249),(x(v),2069)],'#B7C7D6' if v else '#71879A',1 if v else 3)
t(60,214,'ID     部位',23,gray);t(1324,214,'下限    /    上限',22,gray,'mm')
for i,j in enumerate(sorted(J,key=lambda a:('躯干 左腿 右腿 左臂 右臂 左手 右手'.split().index(group(a['name'])),a['id']))):
    y=275+49*i
    lo,hi=map(math.degrees,j['joint_pos_limits']);a,b=map(math.degrees,j['soft_joint_pos_limits'])
    t(60,y,f"{j['id']:02d}",21,blue);t(126,y,cn(j['name']),23)
    line([(x(lo),y),(x(hi),y)],'#8EB8D9',19)
    line([(x(a),y),(x(b),y)],teal,9)
    dot(x(math.degrees(j['default_joint_pos'])),y,8,orange)
    t(1305,y,f'{lo:.1f}°',21,ink,'rm');t(1440,y,f'{hi:.1f}°',21,ink,'rm')
t(56,2120,'软限位取硬限位区间中间的 90%。图中数值仅适用于当前仿真模型。',22,gray)
im.save('g1_joint_limits.png')

