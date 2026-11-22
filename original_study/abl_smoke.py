import ettlib as E, jax.numpy as jnp, numpy as np
d=E.load_ett("ETTh1")
# sanity: factory reproduces existing losses at init and random params
import jax
pred=jnp.asarray(np.random.randn(8,7,96),jnp.float32); y=jnp.asarray(np.random.randn(8,7,96),jnp.float32)
for name,(c,l) in {"wst":("full","t"),"wst_diag":("diag","t"),"wst_spec":("spec","t"),"ar_t2":("ar2","t"),"wgauss":("full","gauss"),"ar_g":("ar8","gauss")}.items():
    lp=E.LOSS_INIT.get(name,E.init_wst)(7)
    lp=jax.tree.map(lambda a: a+0.1*jnp.asarray(np.random.randn(*a.shape),jnp.float32), lp)
    print(name, float(E.LOSSES[name](lp,pred,y,None,{})), float(E.make_abl(c,l)(lp,pred,y,None,{})))
for l in E.ABL:
    r=E.run(d,"dlinear",l,0,epochs=2); print(l, round(r["test_mse"],4), r["hist"]["nu"][-1])
