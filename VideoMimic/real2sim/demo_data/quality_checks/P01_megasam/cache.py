from pathlib import Path
src=Path('stage1_reconstruction/megasam_reconstruction.py')
s=src.read_text().replace('os.path.abspath(__file__)',"os.path.abspath('stage1_reconstruction/megasam_reconstruction.py')")
s=s.replace('        # step 4:', '''        del model_uni, depth_anything, flow_model, model_raft
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        # step 4:''')
s=s.replace('        # step 5:', '''        np.savez("demo_data/quality_checks/P01_megasam/before_cvd.npz",
                 images=images,disps=disps,poses=poses,intrinsics=intrinsics,motion_prob=motion_prob,
                 flows_high=flows_high,flow_masks_high=flow_masks_high,iijj=np.asarray(iijj))
        print("Saved pre-CVD data")
        break
        # step 5:''')
Path(__file__).with_name('cache_run.py').write_text(s)
