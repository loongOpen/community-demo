"""Render the recorded trajectory. No second simulation in this step."""
import csv,json,os
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg as ff
from replay import np,rot,elbow,poses,fk
from functools import lru_cache

with open("trace.csv") as f:
    rows = list(csv.reader(f))[1:]
score = json.load(open('score.json'))['trials']
def read(p):
    return np.array([[float(t) for t in x[2:]] for x in rows if x[:2]==['1.05',p]])
pd,fit = read('PD'),read('Fit')
assert len(pd)==len(fit)==1000
bg,fg,dim,teal,orange,grid = '#0B1929','#F2F6FB','#9FB5C8','#52E0C0','#FFAA74','#24394F'
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(os.getenv("CJK_FONT", "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),size)
def label(x,y,txt,n=21,col=fg,b=False):
    d.text((x,y),txt,font=font(n,b),fill=col,anchor='lt')
def dot(p,r,col,fill=None,w=2):
    x,y=p
    d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=col,width=w)
def point(vec):
    x,z=vec
    return (int(110+580*x),int(247-580*z))
def frame(k):
    global d
    im=Image.new('RGB',(1280,720),bg)
    d=ImageDraw.Draw(im)
    label(50,35,'落点  /  OpenLoong 右臂定位',36,fg,True)
    label(50,96,'固定肩座     ·     2 自由度     ·     仿真回放     /     0.5×',19,dim)
    label(940,44,'01    /    跨引擎验证' if k<500 else '02    /    结果复核',23,teal,True)
    if k<500:
        i=2*k+1
        r=fit[i]
        j=i//200+1
        for y in range(189,660,58):
            d.line((52,y,632,y),grid,1)
        for x in range(52,640,58):
            d.line((x,165,x,653),grid,1)
        for a,q in enumerate(poses[1:],1):
            x,y=point(fk(q))
            dot((x,y),13,fg if a==j else dim)
            label(x+16,y-24,str(a),16)
        for path,col,thick in [(pd,orange,5),(fit,teal,12)]:
            s=path[i]
            orig=point((0,0))
            joint=point(rot(s[2])@elbow)
            end=point(s[4:6])
            d.line([point(x[4:6]) for x in path[max(0,i-126):i+1]],col,2)
            d.line([orig,joint,end],col,thick)
            for p in (orig,joint,end):dot(p,thick+2,col,bg,4)
        dot(point(r[6:8]),5,fg,fg)
        label(690,155,'目标  %02d / 05'%j,34,fg,True)
        label(1050,163,'%.2f  s'%r[1],24,dim)
        label(690,223,'Pymunk   /   质量和惯量增加 5%',22,dim)
        label(690,295,'指针到目标点的实时距离',22)
        for a,col,title,y in [(pd,orange,'基线  PD',350),(fit,teal,'PD + 重力补偿',435)]:
            label(690,y,title,22,col,True)
            label(960,y-8,'%6.1f  mm'%a[i,-1],33,col,True)
        label(690,530,'每段前 1.25 秒平滑移动，随后保持。',21)
        label(690,572,'每段最后 0.25 秒计分，每 10 毫秒采样。',20,dim)
        label(690,626,'保持评分中' if i%200>=175 else '移动或等待稳定',20,teal)
        d.rectangle((50,688,50+1180*(k+1)/500,692),fill=teal)
    else:
        label(50,164,'各工况下 5 个目标中的最大保持误差  /  mm',25,fg,True)
        for n,(key,title) in enumerate([('MuJoCo','MuJoCo    原始模型'),('0.95','Pymunk   −5%'),('1.00','Pymunk   原质量'),('1.05','Pymunk   +5%')]):
            y=240+n*86
            label(56,y+7,title,23)
            for m,(p,col) in enumerate([('PD',orange),('Fit',teal)]):
                v=max(score[key+' '+p])
                h=y+28*m
                d.rectangle((360,h,360+max(v*4.35,2),h+12),fill=col)
                label(1040,h-4,f'{v:.2f}',21,col,True)
        label(55,615,'橙色为 PD 基线',21,orange)
        label(270,615,'绿色为增加重力补偿后',21,teal)
        label(55,666,'结果仅适用于本次平面仿真。未测试实机、碰撞或抓取。',19,dim)
    return im
stream=ff.write_frames("reach.mp4",(1280,720),fps=25,codec="libx264",quality=8,macro_block_size=1,output_params=["-movflags","+faststart"])
stream.send(None)
for k in range(650):
    im=frame(k)
    if k in (94,550): im.save('check%d.png'%k)
    stream.send(im.tobytes())
stream.close()

