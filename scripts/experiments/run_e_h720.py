"""C11: horizon 720 (ETT_H=720 must be set before importing ettlib). usage: ETT_H=720 python run_e_h720.py"""
import os, json
assert os.environ.get("ETT_H") == "720", "run with ETT_H=720"
import ettlib as E
Q = os.environ.get("QUICK") == "1"
os.makedirs("results_e/H720", exist_ok=True)
for ds in (["ETTh1"] if Q else ["ETTh1", "ETTh2"]):
    data = E.load_data(ds)
    for l in (["mse", "fredf_off", "wst_spec", "ar_t2"] if Q else ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]):
        for s in range(1 if Q else 2):
            f = f"results_e/H720/{ds}_dlinear_{l}_s{s}.json"
            if os.path.exists(f): continue
            r = E.run(data, "dlinear", l, s); r.update(ds=ds, model="dlinear", loss=l, H=720)
            json.dump(r, open(f, "w"), default=float); print("H720", ds, l, s, round(r["test_mse"], 4), r["epochs_run"], round(r["time_s"]), flush=True)
