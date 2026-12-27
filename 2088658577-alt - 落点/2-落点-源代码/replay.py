"""AzureLoong, arm in the frontal plane. All length units are metres."""
from pathlib import Path
import hashlib, urllib.request, xml.etree.ElementTree as ET
import json, csv
import numpy as np
import mujoco as mj
import pymunk as pm

rev = '4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e'
url = f'https://raw.githubusercontent.com/loongOpen/OpenLoong-Dyn-Control/{rev}/models/AzureLoong.xml'
src = Path('AzureLoong.xml')
data = src.read_bytes() if src.exists() else urllib.request.urlopen(url, timeout=60).read()
if hashlib.sha256(data).hexdigest() != '6bdfef45affea906f84f87ed1f4ecfa8b970c2c28521c85f1dba70b1511e8da7':
    raise ValueError('Expected the pinned original XML with LF line endings')
if not src.exists():
    src.write_bytes(data)
root = ET.fromstring(data)
arm = root.find(".//body[@name='Link_arm_r_02']")
arm.set('pos', '0 0 0')
links = list(arm.iter('body'))
for link in links:
    for child in list(link):
        if child.tag not in ('body','joint','inertial') or (child.tag=='joint' and link not in (links[0],links[2])):
            link.remove(child)
# Horizontal coordinate is -y, vertical is z. Tool is a virtual pointer.
def yz(v):
    return np.array([-v[1],v[2]])
def xyz(v):
    return np.array([0.,-v[0],v[1]])
def numbers(s):
    return np.fromstring(s,sep=' ')
def rot(t):
    c,s = np.cos(t),np.sin(t)
    return np.array([[c,-s],[s,c]])
offsets = np.cumsum([yz(numbers(b.get('pos'))) for b in links],axis=0)
elbow = offsets[2]
tip = offsets[-1]-elbow + [0.182,-0.032]
ET.SubElement(links[-1],'site',name='probe',pos='0 -0.182 -0.032')
xml = '<mujoco><compiler angle="radian"/><option timestep="0.001" integrator="RK4"/><worldbody>'+ET.tostring(arm,encoding='unicode')+'</worldbody></mujoco>'
model = mj.MjModel.from_xml_string(xml)
assert model.nv == 2

# Express the true projected inertia of each rigid link about the plane normal.
def composite(start,end):
    parts = []
    for j in range(start,end):
        i = links[j].find('inertial')
        r = offsets[j]-offsets[start]+yz(numbers(i.get('pos')))
        mat = np.zeros(9)
        mj.mju_quat2Mat(mat,numbers(i.get('quat')))
        ix = np.dot(mat[:3]**2,numbers(i.get('diaginertia')))
        parts.append((float(i.get('mass')), r, ix))
    mass = sum(p[0] for p in parts)
    com = sum(m*r for m,r,_ in parts)/mass
    inertia = sum(ix+m*np.sum((r-com)**2) for m,r,ix in parts)
    return mass,com,inertia
upper, lower = composite(0,2),composite(2,len(links))

def features(q):
    a,b = q[0], q[0]+q[1]
    return np.array([np.cos(a),np.sin(a),np.cos(b),np.sin(b)])
def train():
    rng = np.random.default_rng(2088)
    d = mj.MjData(model)
    x,y = [],[]
    for q in rng.uniform([-1.5,0.05],[0.45,2.3],size=(96,2)):
        d.qpos[:] = q
        mj.mj_forward(model,d)
        x.append(features(q))
        y.append(d.qfrc_bias.copy())
    return np.linalg.lstsq(x,y,rcond=None)[0]
def make_space(q,scale):
    space = pm.Space()
    space.gravity = (0,-9.81)
    space.iterations = 30
    bodies = []
    origin = np.zeros(2)
    for (m,com,ix),angle in zip((upper,lower),np.cumsum(q)):
        body = pm.Body(m*scale,ix*scale)
        body.angle = angle
        body.position = tuple(origin+rot(angle)@com)
        anchor = pm.PivotJoint(bodies[-1] if bodies else space.static_body,body,tuple(origin))
        space.add(body,anchor)
        bodies.append(body)
        origin = rot(angle)@elbow
    a,b = bodies
    def tick(t):
        a.torque, b.torque = t[0]-t[1],t[1]
        space.step(.001)
        return (np.array([a.angle,b.angle-a.angle]),
                np.array([a.angular_velocity,b.angular_velocity-a.angular_velocity]),
                np.array(b.local_to_world(tuple(tip-lower[1]))))
    return tick
def native(q):
    d = mj.MjData(model)
    d.qpos[:] = q
    def tick(t):
        d.qfrc_applied[:] = t
        mj.mj_step(model,d)
        mj.mj_forward(model,d)
        return d.qpos.copy(), d.qvel.copy(), yz(d.site_xpos[0])
    return tick

poses = np.array([[-1.29,.91],[-.65,1.12],[-.24,.65],[-1.06,1.92],[-1.35,.45],[-.84,1.53]])
def fk(q):
    return rot(q[0])@elbow+rot(q.sum())@tip
def run(engine,weights):
    q = poses[0].copy()
    v = np.zeros(2)
    tick = native(q) if engine=='MuJoCo' else make_space(q,float(engine))
    rows = []
    for j,(start,end) in enumerate(zip(poses,poses[1:])):
        for i in range(2000):
            u = min(i/1250,1.)
            ref = start+(end-start)*(u**3*(10-15*u+6*u*u))
            vel = (end-start)*(30*u*u*(1-u)**2/1.25)
            t = np.clip([120,50]*(ref-q)+[20,6]*(vel-v)+features(q)@weights, [-33,-15],[33,15])
            q,v,xy = tick(t)
            if not np.all((model.jnt_range[:,0]<q)&(q<model.jnt_range[:,1])):
                raise ValueError('joint outside range')
            if i%10==9:
                rows.append([j+1,(2000*j+i+1)/1000,*q,*xy,*fk(ref),*t,1000*np.linalg.norm(xy-fk(end))])
    return np.array(rows)
if __name__=='__main__':
    w = train()
    out = {'weights':w.tolist(),'trials':{}}
    with open('trace.csv','w',newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow('engine policy target time q2 q4 x z ref_x ref_z torque2 torque4 hold_error_mm'.split())
        for engine in ['MuJoCo','0.95','1.00','1.05']:
            for policy in ['PD','Fit']:
                rows = run(engine,w if policy=='Fit' else 0*w)
                for row in rows:
                    writer.writerow([engine,policy,*np.round(row,7)])
                # Conservative score: worst sampled endpoint error in the last 250 ms per hold.
                errors = rows[:,-1].reshape(5,-1)[:,-25:].max(axis=1)
                result = np.round(errors,2).tolist()
                out['trials'][engine+' '+policy] = result
                print(engine,policy,result)
    Path('score.json').write_text(json.dumps(out,indent=2)+'\n')
