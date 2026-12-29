from pathlib import Path
p=Path(__file__).parent
src=Path('third_party/megasam-package/cvd_opt/cvd_opt.py').read_text()
start=src.index('  ALPHA_MOTION = 0.25')
end=src.index('  # prior mono-depth reg loss',start)
block=src[start:end].replace(' / (torch.sum(flow_masks_step_) + 1e-8)','').replace(' / (torch.sum(flow_masks_step_) * 2.0 + 1e-8)','')
helper="""from torch.utils.checkpoint import checkpoint

def pair_terms(cam_c2w,K,K_inv,disp_data,uncertainty,flows,flow_masks,ii,jj):
  _, H, W = disp_data.shape
"""+block+"""  return loss_flow, loss_d_ratio, torch.sum(flow_masks_step_)

"""
loop="""  sums = []
  for offset in range(0, len(ii), 160):
    batch = slice(offset,offset+160)
    sums.append(checkpoint(pair_terms,cam_c2w,K,K_inv,disp_data,uncertainty,
                           flows[batch],flow_masks[batch],ii[batch],jj[batch],use_reentrant=False))
  flow_sum, ratio_sum, count = [sum(values) for values in zip(*sums)]
  loss_flow = flow_sum / (count*2.0+1e-8)
  loss_d_ratio = ratio_sum / (count+1e-8)

"""
src=src[:start]+loop+src[end:]
src=src.replace('def consistency_loss(',helper+'def consistency_loss(')
src=src.replace('    # print("step ", i, loss.item())','    if i%25==0: print("step",i,loss.item())').replace('losses.append(loss)','losses.append(loss.detach())')
(p/'batch_cvd.py').write_text(src)
s=(p/'cache_run.py').read_text()
s=s[:s.index('    # step 1: prepare unidepth')]+s[s.index('    # run the pipeline'):]
s=s[:s.index('        depth_list_uni, fovs =')]+'''        with np.load('demo_data/quality_checks/P01_megasam/before_cvd.npz') as cache:
            images,disps,poses,intrinsics,motion_prob,flows_high,flow_masks_high,iijj = [cache[k] for k in ('images','disps','poses','intrinsics','motion_prob','flows_high','flow_masks_high','iijj')]
        assert len(images)==len(img_path_list)==329
'''+s[s.index('        # step 5:'):]
s=s.replace('from cvd_opt import cvd_optimize','from batch_cvd import cvd_optimize')
(p/'resume.py').write_text(s)
