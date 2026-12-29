from pathlib import Path
import csv,json,numpy as np
d=Path(__file__).parent
rows=[]
for path in sorted(d.glob('P0*/stats.json')):
    s=json.loads(path.read_text())
    name=path.parent.name
    fields=[name,s['frames'],s['count'],s['mean'],s['p95']]
    contacts=d/(name+'.csv')
    if contacts.exists():
        a=np.loadtxt(contacts,delimiter=',',skiprows=1)
        assert np.array_equal(a[:,0],np.arange(1,s['frames']+1))
        c=a[:,1:3].astype(bool)
        fields.extend([int(c.all(1).sum()),int((c.sum(1)==1).sum()),int((~c.any(1)).sum())])
    rows.append(fields)
for person in ['P02','P03','P04','P0']:
    group=np.array([r[1:5] for r in rows if r[0].startswith(person)])
    print(person,group[:,:2].sum(0),np.average(group[:,2],weights=group[:,1]))
if len(rows)==18 and all(len(row)==8 for row in rows):
    print('contacts',np.sum([row[5:] for row in rows],0))
    with (d/'summary.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['sequence','frames','valid_points','mean_px','p95_px','both_feet','one_foot','neither_foot'])
        writer.writerows(rows)
