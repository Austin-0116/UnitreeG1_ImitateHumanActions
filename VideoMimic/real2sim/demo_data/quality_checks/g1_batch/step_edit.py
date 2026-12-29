from pathlib import Path
base=Path(__file__).parent
s=(base/'solve.py').read_text()
s=s.replace('support=torch.tensor',"""if stepping:
    # Lock the support anchor during single support. Blend the foot separation
    # back to neutral in double support.
    stance[:,1]*=np.clip(abs(stance[:,2])/.08,0,1)
support=torch.tensor""")
s=s.replace('    pitch=torch.zeros',"""    shift_raw=(support[:,0]-support[:,1]).numpy()
    if stepping:
        from scipy.ndimage import maximum_filter1d
        lead=maximum_filter1d((shift_raw>0).astype(float),7)-maximum_filter1d((shift_raw<0).astype(float),7)
        lead[shift_raw!=0]=shift_raw[shift_raw!=0]
        lean=torch.tensor(gaussian_filter1d(lead,1.1))
    pitch=torch.zeros""")
s=s.replace('                shift=.5*(support[:,0]-support[:,1])\n                loss+=25*(com[:,0]-.215*shift).square().sum()',"""                load=lean[:,None]*(p[5]-p[11])*.5
                error=com-load
                loss+=2400*error[:,0].square().sum()
                loss+=1200*(error[:,1]+.025).square().sum()""")
s=s.replace('loss+=120*(com','if not stepping:loss+=120*(com')
s=s.replace('(120 if constrained else 10)','((650 if stepping else 120) if constrained else 10)')
s=s.replace('smoothed=gaussian_filter1d(limited,1.5,axis=0)','smoothed=gaussian_filter1d(limited,1.0 if stepping else 1.5,axis=0)')
s=s.replace("    weight=.25+support[:,side]*23.75 if constrained else 1","    weight=.25+support[:,side]*60 if constrained else 1")
(base/'step.py').write_text(s)
