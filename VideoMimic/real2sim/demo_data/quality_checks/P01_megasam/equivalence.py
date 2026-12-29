import sys,torch
from pathlib import Path
root=Path('third_party/megasam-package')
sys.path.extend(str(root/i) for i in ['','base/droid_slam','cvd_opt/core','cvd_opt'])
import cvd_opt,batch_cvd
torch.manual_seed(8)
n,h,w=8,32,32
k=torch.tensor([[40.,0,16.],[0,40.,16.],[0,0,1.]],device='cuda')
pose=torch.eye(4,device='cuda').repeat(n,1,1)
pose[:,0,3]=torch.arange(n,device='cuda')*.001
depth=torch.rand(n,h,w,device='cuda')+.6
uncert=torch.full((n,1,h,w),.4,device='cuda',requires_grad=True)
flows=torch.rand(181,2,h,w,device='cuda')*.1
mask=torch.ones(181,1,h,w,device='cuda')
ii=torch.arange(181,device='cuda')%n
normals=[cvd_opt.NormalGenerator(h,w)]
v=depth.clone().requires_grad_()
def run(m):
    loss=m.consistency_loss(pose,k,k.inverse(),v,depth,uncert,flows,mask,ii,(ii+1)%n,normals,torch.ones_like(v))
    return loss,*torch.autograd.grad(loss,(v,uncert))
for a,b in zip(run(cvd_opt),run(batch_cvd)):
    print(a.shape,(a-b).abs().max().item())
    torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)
