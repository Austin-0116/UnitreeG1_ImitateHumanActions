from pathlib import Path
base=Path(__file__).parent
src=base.parent/'P01_g1/support'
s=(src/'solve.py').read_text()
s=s.replace('base=Path(__file__).parent',"""import sys
seq=sys.argv[1]
action=seq.split('_')[1]
base=Path(__file__).parent/seq""")
s=s.replace("fps=14805000/494099\nground=base.parent.parent/'P01_opt/ground'","ground=base").replace("    xyz=torch.tensor","    fps=f.attrs['fps']\n    xyz=torch.tensor")
s=s.replace('def unit(v):',"""stepping=action=='tabu'
scale=.62/np.median(np.linalg.norm((xyz[:,1:3]-xyz[:,4:6]).numpy(),axis=2)+np.linalg.norm((xyz[:,4:6]-xyz[:,7:9]).numpy(),axis=2))
stance=np.array([.215,0.,0.])
difference=(xyz[:,7]-xyz[:,8]).numpy()
if stepping:
    swing=gaussian_filter1d(difference*scale,1.1,axis=0)
    swing[:,0]=np.clip(.215+swing[:,0]-np.median(swing[:,0]),.16,.28)
    swing[:,2]=np.sign(swing[:,2])*np.maximum(abs(swing[:,2])-.025,0)
    swing[contacts.all(1),2]=0
    stance=swing
foot_goal=torch.tensor(stance)
support=torch.tensor(contacts.astype(float)) if stepping else torch.ones((n,2))
def unit(v):""")
s=s.replace('loss+=match(r[leg+5][:,:,2],torch.tensor([0.,0.,1.]),24 if constrained else 1)',"""normal_error=(r[leg+5][:,:,2]-torch.tensor([0.,0.,1.])).square().sum(1)
            weight=.25+support[:,side]*23.75 if constrained else 1
            loss+=(normal_error*weight).sum()""")
s=s.replace('p[5]-p[11]-torch.tensor([.215,0.,0.])','p[5]-p[11]-foot_goal')
s=s.replace('            loss+=120*(com',"""            if stepping:
                shift=.5*(support[:,0]-support[:,1])
                loss+=25*(com[:,0]-.215*shift).square().sum()
            loss+=120*(com""")
s=s.replace('    initial[:,18+side*4]=1.1',"""    upper=xyz[:,18+side]-xyz[:,16+side]
    fore=xyz[:,20+side]-xyz[:,18+side]
    bend=torch.acos((unit(upper)*unit(fore)).sum(1).clamp(-1,1))
    initial[:,18+side*4]=np.pi/2-bend.numpy()
    local=np.einsum('nji,nj->ni',root,unit(upper).numpy())
    initial[:,15+side*4]=-np.arccos(np.clip(-local[:,2],-1,1))
    initial[:,16+side*4]=np.arcsin(np.clip(local[:,1],-.95,.95))""")
s=s.replace('translation=-feet.mean(1)+[0.,0.,.035]',"""desired=np.broadcast_to(stance,(n,3)).copy()
anchors=np.stack([desired/2,-desired/2],1)
anchors[:,:,2]-=anchors[:,:,2].min(1,keepdims=True)
anchors[:,:,2]+=.035
weights=gaussian_filter1d(support.numpy(),.8,axis=0)
weights[weights.sum(1)<.1]=1
translation=((anchors-feet)*weights[:,:,None]).sum(1)/weights.sum(1,keepdims=True)
translation[:,2]=.035-feet[:,:,2].min(1)""")
s=s.replace("'P01-xiadun-G1.h5'","'retarget_poses_g1.h5'").replace("'P01_xiadun offline","f'{seq} offline").replace('P01-G1-','').replace("'P01   /   Squat     •","f'{seq}     •")
s=s.replace("peaks=find_peaks(target[:,[3,9]].mean(1),distance=45,height=1.3)[0]","""peaks=find_peaks(target[:,[3,9]].mean(1),distance=45,height=1.3)[0] if action=='xiadun' else np.array([],dtype=int)
standing=(contacts[1:]&contacts[:-1])
motion=np.linalg.norm(np.diff(feet,axis=0),axis=2)[standing]""")
s=s.replace('np.linalg.norm(np.diff(feet,axis=0),axis=2)*1000','motion*1000').replace('np.linalg.norm(feet[:,0]-[.1075,0,.035],axis=1)','np.linalg.norm(feet-anchors,axis=2)[contacts]')
s=s.replace('print(stats)',"""stats['lift']=np.ptp(feet[:,:,2],axis=0).tolist()
stats['clipped_speed']=int((np.abs(np.diff(smoothed,axis=0))*fps>cap).sum())
stats['limits_active']=int(((target<=low+1e-5)|(target>=high-1e-5)).sum())
print(stats)""")
(base/'solve.py').write_text(s)
