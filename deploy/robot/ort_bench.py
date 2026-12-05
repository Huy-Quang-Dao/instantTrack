# load every policy of the controller config with ORT and time one 50 Hz step (single thread, as the controller)
import glob, time, sys, numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1
for f in sorted(glob.glob(sys.argv[1] + "/*.onnx")):
    t0 = time.time(); s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]); tl = time.time() - t0
    feeds = {}
    for i in s.get_inputs():
        shp = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = (np.zeros(shp, np.float32) if "float" in i.type else np.full(shp, 100, np.int64 if "int64" in i.type else np.int32))
    out = s.run(None, feeds)
    ts = []
    for k in range(200):
        a = time.perf_counter(); s.run(None, feeds); ts.append(time.perf_counter() - a)
    ts = np.array(ts) * 1e3
    act = dict(zip([o.name for o in s.get_outputs()], out))["actions"]
    print(f"{f.split('/')[-1]:32s} load {tl:4.1f} s  step mean {ts.mean():.2f} ms  p99 {np.percentile(ts, 99):.2f} ms  max {ts.max():.2f} ms  actions finite {np.isfinite(act).all()}")
