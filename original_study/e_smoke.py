import ettlib as E, time, numpy as np
d=E.load_data("exchange_rate"); print({k:v[0].shape for k,v in d.items()})
for m,l in [("patchtst","mse"),("dlinear","fredf_off_a0.5"),("dlinear","abl_t_full_nold"),("dlinear","timeo1_off_a1.0")]:
    t=time.time(); r,a=E.run(d,m,l,0,epochs=2,return_artifacts=True,contam_p=0.1,contam_kind="cauchy"); print(m,l,round(r["test_mse"],4),r["hist"]["hld"],round(time.time()-t,1), a["resid_val"].shape, a["resid_train"].shape)
