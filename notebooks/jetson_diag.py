"""Jetson CPU diagnostic: why do MAP / Laplace / MC-dropout draw ~2 W on 'one thread'?

Run from notebooks/ with the venv active (takes about 4 minutes):
    python jetson_diag.py
Each variant runs in a fresh process, because thread-pool environment variables only
take effect before torch is imported.
"""
import glob, json, os, subprocess, sys, threading, time

VARIANTS = {
    "baseline": {},
    "contiguous": {"DIAG_CONTIG": "1"},
    "omp1": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NVPL_NUM_THREADS": "1",
             "NVPL_BLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    "passive": {"OMP_WAIT_POLICY": "PASSIVE"},
    "omp1+contiguous": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NVPL_NUM_THREADS": "1",
                        "NVPL_BLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "DIAG_CONTIG": "1"},
}


def rails():
    out = {}
    for hw in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(f"{hw}/name").read().strip() != "ina3221":
                continue
        except OSError:
            continue
        for lab in glob.glob(f"{hw}/in*_label"):
            n = lab.split("in")[-1].split("_")[0]
            out[open(lab).read().strip()] = (f"{hw}/in{n}_input", f"{hw}/curr{n}_input")
    return out


def mean_power(seconds, rail):
    v, c = rail
    s, t_end = [], time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        s.append(float(open(v).read()) * float(open(c).read()) / 1e6)
        time.sleep(0.005)
    return sum(s) / len(s)


def nthreads():
    return len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else -1


def child():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    contig = os.environ.get("DIAG_CONTIG") == "1"
    W = torch.load("../artifacts/edge/surrogates_support2.pt", map_location="cpu")
    X = W["x_test"].float()
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    lay = (lambda a: a.T.contiguous()) if contig else (lambda a: a.T)
    w1, b1, w2, b2 = [t(a) for a in W["map"]]
    W1, W2 = lay(w1), lay(w2)
    d1, db1, d2, db2 = [t(a) for a in W["mc_dropout"]]
    D1, D2 = lay(d1), lay(d2)
    E = [[t(a) for a in m] for m in W["ensemble"]]
    EW1 = torch.stack([m[0].T for m in E]); Eb1 = torch.stack([m[1] for m in E])
    EW2 = torch.stack([m[2].T for m in E]); Eb2 = torch.stack([m[3] for m in E])

    fns = {
        "map": lambda x: torch.sigmoid(torch.tanh(x @ W1 + b1) @ W2 + b2),
        "mc_dropout50": lambda x: torch.sigmoid(
            (torch.tanh(x.expand(50, -1) @ D1 + db1) * (torch.rand(50, D1.shape[1]) > 0.2) / 0.8) @ D2 + db2),
        "ensemble20": lambda x: torch.sigmoid(
            torch.einsum("mh,mho->mo", torch.tanh(torch.einsum("f,mfh->mh", x[0], EW1) + Eb1), EW2) + Eb2),
    }
    R = rails()["VDD_IN"]
    xs = [X[i:i + 1] for i in range(len(X))]
    res = {"threads_idle": nthreads()}
    with torch.no_grad():
        for name, fn in fns.items():
            for i in range(200):
                fn(xs[i % len(xs)])
            p_idle = mean_power(3.0, R)
            box = []
            th = threading.Thread(target=lambda: box.append(mean_power(8.0, R)))
            n, t0 = 0, time.perf_counter()
            th.start()
            while th.is_alive():
                fn(xs[n % len(xs)]); n += 1
            dur = time.perf_counter() - t0
            res[name] = dict(us=round(dur / n * 1e6, 1), dP_W=round(box[0] - p_idle, 2),
                             uJ=round((box[0] - p_idle) * dur / n * 1e6, 1),
                             threads=nthreads())
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(); sys.exit()
    import torch
    print(torch.__config__.show())
    print(torch.__config__.parallel_info())
    rows = {}
    for v, env in VARIANTS.items():
        out = subprocess.run([sys.executable, __file__, "--child"], env={**os.environ, **env},
                             capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        rows[v] = json.loads(line[0][7:]) if line else {"error": out.stderr[-500:]}
        print(v, rows[v], flush=True)
    with open("jetson_diag.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("saved jetson_diag.json")
