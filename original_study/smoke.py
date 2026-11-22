import sys, time
import ettlib as E
d = E.load_ett("ETTh1")
print({k:(v[0].shape, v[1].shape) for k,v in d.items()})
for model in ["dlinear"]:
    for loss in ["mse","fredf","timeo1","distdf","wgauss","wst"]:
        t=time.time()
        r = E.run(d, model, loss, 0, epochs=2, verbose=False)
        print(model, loss, f"test mse {r['test_mse']:.4f} mae {r['test_mae']:.4f} val {r['hist']['val_mse']} loss {r['hist']['train_loss']} nu {r['hist']['nu']} t={time.time()-t:.1f}s", flush=True)
