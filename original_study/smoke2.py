import time, ettlib as E
d = E.load_ett("ETTh1")
for lo in ["wst_spec", "wst_spec_s", "wst_reg", "wgauss_reg", "wst"]:
    t = time.time()
    r = E.run(d, "dlinear", lo, 0, epochs=2, cosine=True, track_test=True)
    print(lo, "val", [round(v, 4) for v in r["hist"]["val_mse"]], "test", [round(v, 4) for v in r["hist"]["test_mse"]],
          "loss", [round(v, 3) for v in r["hist"]["train_loss"]], "nu", r["hist"]["nu"], f"{time.time()-t:.1f}s", flush=True)
