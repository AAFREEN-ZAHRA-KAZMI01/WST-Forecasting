import ettlib as E, time
d=E.load_ett("ETTh1")
for l in ["mse","fredf_off","timeo1_off","distdf_off"]:
    t=time.time(); r=E.run(d,"dlinear",l,0,epochs=3); print(l, r["test_mse"], r["test_mae"], round(time.time()-t,1))
