"""B9: training cost per loss (ms per optimisation step after JIT, ETTh1, DLinear, batch 32) and loss parameters per channel."""
import time, json, jax, jax.numpy as jnp, optax, numpy as np, ettlib as E
d = E.load_data("ETTh1"); x, y = d["train"]; C = x.shape[1]
init_fn, apply_fn = E.MODELS["dlinear"]
out = []
for l in ["mse", "fredf_off", "timeo1_off", "distdf_off", "wgauss", "wst", "wst_spec", "ar_t2", "ar_t", "wst_sar", "ps", "dbloss"]:
    aux = E.make_aux(l, y)
    params = {"m": init_fn(jax.random.PRNGKey(0)), "l": E.LOSS_INIT.get(l, E.init_wst)(C) if l in E.LEARNED else {}}
    params = jax.tree.map(lambda a: jnp.array(np.asarray(a), dtype=jnp.float32), params)   # strong types: no re-compilation inside the timing loop
    opt = optax.adam(1e-3); st = opt.init(params)
    def f(p, xb, yb):
        B = xb.shape[0]; pred = apply_fn(p["m"], xb.reshape(B * C, -1)).reshape(B, C, -1)
        return E.LOSSES[l](p["l"], pred, yb, xb, aux)
    @jax.jit
    def step(p, s, xb, yb):
        v, g = jax.value_and_grad(f)(p, xb, yb); u, s = opt.update(g, s, p); return optax.apply_updates(p, u), s, v
    xb, yb = jnp.asarray(x[:32]), jnp.asarray(y[:32])
    for _ in range(3): params, st, v = step(params, st, xb, yb)
    jax.block_until_ready(v)
    t = time.perf_counter()
    for i in range(100): params, st, v = step(params, st, xb, yb)
    jax.block_until_ready(v); ms = (time.perf_counter() - t) * 10
    npar = int(sum(a.size for a in jax.tree.leaves(params["l"]))) // C if l in E.LEARNED else 0
    out.append({"loss": l, "ms_per_step": round(ms, 3), "loss_params_per_channel": npar}); print(out[-1], flush=True)
json.dump(out, open("results_e/cost.json", "w"), indent=1)
