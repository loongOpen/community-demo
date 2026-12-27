"""Recompute every reported score from time and position only."""
import csv,json
from replay import poses,fk,np
with open('trace.csv') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==8000
trials=json.load(open('score.json'))['trials']
assert len(trials)==8
for key,reported in trials.items():
    block=[r for r in rows if r['engine']+' '+r['policy']==key]
    assert len(block)==1000
    for j,pose in enumerate(poses[1:],1):
        end=2*j
        section=[r for r in block if end-.25<float(r['time'])<=end]
        assert len(section)==25
        dist=max(np.linalg.norm([float(r['x']),float(r['z'])]-fk(pose))*1000 for r in section)
        assert abs(dist-reported[j-1])<.0052, (key,j,dist)
        if key.endswith('Fit'):
            assert dist<7.1
print('Verified 40 hold windows / 1000 samples')
