"""(R938) 이 코드가 답하는 질문: E.T. 를 free-moving 세그에서 정지 char 조건으로 학습하려면 (A = subject p0 고정 / B = 첫 카메라 앞 고정점) 데이터·standardization 을 어떻게 만드나.
원천 = R937 E.T. 데이터 (et_dynpose_v6full_vlm 파일 · et_dynpose_v6only_vlm split · val500 = tmp/r937/val500_v6test.txt). 원본은 안 건드린다.
grp = latentcam_dynpose_v5f_r10m/dynpose/<v>/da3/prompts_cam_vlmfin.json [k]["grp"] ("free" 만 바꾼다, 그 외 = oc 그대로).
좌표 (prepare_et_d200.py convert 와 같다): W = diag(1,-1,-1), t' = W (c − p0), R' = W R, char' = W (p − p0), p = target_track.npz subject 중심.
  A : free 세그 char' = W (p0 − p0) = 0 (49,3).  traj 는 원본 그대로 (원점 = p0).
  B : free 세그 원점을 q = t'_0 + d · R'_0[:,2] (첫 카메라 광축 +z 방향 d 앞) 로 옮긴다: t'' = t' − q, char'' = 0 (49,3), R' 그대로.
      d = median_{train oc} |t'_0| (= |char0 − cam0|, E.T. 좌표).  q (E.T. 원 좌표) 는 <B dir>/B_origin_r938.npz 에 저장
      → 역변환 (world, OpenCV): c = W^T (t'' + q) + p0, R = W^T R'.  oc 세그는 A·B 모두 원본 그대로 (심링크).
출력: et_dynpose_v6only_vlm_val500_{A,B}_r938 (train = v6only train, test split = val500) · et_dynpose_v6only_vlm_test_{A,B}_r938 (test split = v6 test 6027, 나머지는 val500 dir 심링크).
stats: prepare_et_d200.stage_stats 를 그대로 호출 → DIRECTOR configs/dataset/standardization/v6onlyvlm_{A,B}.yaml.
실행: /data1/cympyc1785/miniconda3/envs/GenDoP/bin/python -u tmp/r938/prep.py --stage scan,build,stats"""
import argparse, collections, importlib.util, json, os, sys, time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r938"; DL = "/data1/cympyc1785/data/DynPose-LBM"
C6 = f"{DL}/latentcam_dynpose_v5f_r10m"; ET_FULL = f"{DL}/et_dynpose_v6full_vlm"; ET_V6 = f"{DL}/et_dynpose_v6only_vlm"
VAL = f"{R}/tmp/r937/val500_v6test.txt"
OUT = {x: f"{DL}/et_dynpose_v6only_vlm_val500_{x}_r938" for x in "AB"}
OUTT = {x: f"{DL}/et_dynpose_v6only_vlm_test_{x}_r938" for x in "AB"}
SCAN = f"{L}/scan.npz"
log = lambda m: print(time.strftime("[%m-%d %H:%M:%S] ") + m, flush=True)
rd = lambda p: [n for n in open(p).read().split("\n") if n]


def names_all():
    tr, te = rd(f"{ET_V6}/mixed_train_split.txt"), rd(f"{ET_V6}/mixed_test_split.txt")
    return tr, te


def scan_scene(item):
    v, ks = item
    try:
        J = json.load(open(f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json"))
    except FileNotFoundError:
        J = {}
    out = []
    for k in ks:
        n = f"{v}__{k}"; P = np.loadtxt(f"{ET_FULL}/traj/{n}.txt").reshape(-1, 3, 4)
        out.append((n, (J.get(k) or {}).get("grp"), P[0, :, 3], P[0, :, 2]))
    return out


def stage_scan(a):
    tr, te = names_all(); by = collections.defaultdict(list)
    for n in tr + te:
        v, k = n.split("__"); by[v].append(k)
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for rr in ex.map(scan_scene, sorted(by.items()), chunksize=8) for r in rr]
    d = {n: (g, t0, f0) for n, g, t0, f0 in res}
    N = np.array(tr + te); S = np.array(["train"] * len(tr) + ["test"] * len(te))
    G = np.array([str(d[n][0]) for n in N]); T0 = np.stack([d[n][1] for n in N]); F0 = np.stack([d[n][2] for n in N])
    oc_tr = (S == "train") & (G != "free"); dist = float(np.median(np.linalg.norm(T0[oc_tr], axis=1)))
    np.savez(SCAN, names=N, split=S, grp=G, t0=T0, f0=F0, dist=dist)
    for s in ("train", "test"):
        log(f"scan {s}: {dict(collections.Counter(G[S == s]))}")
    log(f"B dist = median |t'_0| over train non-free ({int(oc_tr.sum())}) = {dist:.6f}  (|f0| min {np.linalg.norm(F0, axis=1).min():.6f} max {np.linalg.norm(F0, axis=1).max():.6f})")


def write_one(args):
    n, var, q = args
    o = OUT[var]
    np.save(f"{o}/char/{n}.npy", np.zeros((49, 3), np.float32))
    if var == "B":
        P = np.loadtxt(f"{ET_FULL}/traj/{n}.txt").reshape(-1, 3, 4); P[:, :, 3] -= q
        np.savetxt(f"{o}/traj/{n}.txt", P.reshape(len(P), 12), fmt="%.8f")
    return 1


def stage_build(a):
    z = np.load(SCAN); N, G, T0, F0, dist = z["names"], z["grp"], z["t0"], z["f0"], float(z["dist"])
    free = G == "free"; Q = T0 + dist * F0
    val = [f"{l.strip().split('/')[1]}__{l.strip().split('/')[2]}" for l in open(VAL) if l.strip()]
    for var in "AB":
        o = OUT[var]; os.makedirs(f"{o}/char", exist_ok=True)
        own = ["char"] + (["traj"] if var == "B" else [])
        if var == "B":
            os.makedirs(f"{o}/traj", exist_ok=True)
        for sub in ("cam_segments", "caption", "caption_clip", "intrinsics", "traj"):
            if sub not in own and not os.path.lexists(f"{o}/{sub}"):
                os.symlink(f"{ET_FULL}/{sub}", f"{o}/{sub}")
        if not os.path.lexists(f"{o}/char_raw"):
            os.symlink("char", f"{o}/char_raw")          # prepare_et_d200 은 char_raw/<n> → ../char/<n> (같은 파일)
        for n, f in zip(N, free):
            if not f:
                for sub in own:
                    ext = "npy" if sub == "char" else "txt"
                    if not os.path.lexists(f"{o}/{sub}/{n}.{ext}"):
                        os.symlink(f"{ET_FULL}/{sub}/{n}.{ext}", f"{o}/{sub}/{n}.{ext}")
        jobs = [(n, var, q) for n, f, q in zip(N, free, Q) if f]
        with ProcessPoolExecutor(a.workers) as ex:
            k = sum(ex.map(write_one, jobs, chunksize=64))
        if not os.path.lexists(f"{o}/mixed_train_split.txt"):
            os.symlink(f"{ET_V6}/mixed_train_split.txt", f"{o}/mixed_train_split.txt")
        open(f"{o}/mixed_test_split.txt", "w").write("\n".join(val))     # 끝 개행 없음
        if var == "B":
            np.savez(f"{o}/B_origin_r938.npz", names=N[free], q=Q[free], dist=dist,
                     note="q = E.T. 원좌표 (char0 원점) 의 새 원점; world(OpenCV) c = W^T (t''+q) + p0, W=diag(1,-1,-1)")
        t = OUTT[var]; os.makedirs(t, exist_ok=True)
        for sub in ("cam_segments", "caption", "caption_clip", "intrinsics", "traj", "char", "char_raw", "mixed_train_split.txt") + (("B_origin_r938.npz",) if var == "B" else ()):
            if not os.path.lexists(f"{t}/{sub}"):
                os.symlink(f"{o}/{sub}", f"{t}/{sub}")
        if not os.path.lexists(f"{t}/mixed_test_split.txt"):
            os.symlink(f"{ET_V6}/mixed_test_split.txt", f"{t}/mixed_test_split.txt")
        log(f"build {var}: free written {k} · oc linked {int((~free).sum())} → {o} (val {len(val)}) · test dir {t}")


def stage_stats(a):
    spec = importlib.util.spec_from_file_location("pe", f"{R}/camera_generation/dataset/exec/prepare_et_d200.py")
    pe = importlib.util.module_from_spec(spec); spec.loader.exec_module(pe)
    for var in "AB":
        pe.STD = f"v6onlyvlm_{var}"
        pe.stage_stats(Namespace(out=OUT[var]))


def stage_check(a):
    """free/oc 샘플 몇 개: 원본 대비 char·traj 차이, B 에서 q 가 첫 카메라 광축 위 dist 앞인지, cam_segments 가 평행이동에 불변인지."""
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); import torch
    from src.metrics.modules.caption import CaptionMetrics
    seg = CaptionMetrics(num_classes=27); z = np.load(SCAN); N, G, dist = z["names"], z["grp"], float(z["dist"])
    rng = np.random.default_rng(42); bad = 0
    for n in rng.choice(N, 40, replace=False):
        P0 = np.loadtxt(f"{ET_FULL}/traj/{n}.txt").reshape(-1, 3, 4); c0 = np.load(f"{ET_FULL}/char/{n}.npy")
        PB = np.loadtxt(f"{OUT['B']}/traj/{n}.txt").reshape(-1, 3, 4); cA = np.load(f"{OUT['A']}/char/{n}.npy"); cB = np.load(f"{OUT['B']}/char/{n}.npy")
        g = G[N == n][0]
        if g == "free":
            ok = np.abs(cA).max() == 0 and np.abs(cB).max() == 0 and np.allclose(PB[:, :, :3], P0[:, :, :3])
            loc = PB[0, :, :3].T @ (-PB[0, :, 3])            # 원점(B 의 char) 의 첫 카메라 좌표
            ok &= abs(loc[0]) < 1e-5 and abs(loc[1]) < 1e-5 and abs(loc[2] - dist) < 1e-5
            def segs(P):
                M = np.tile(np.eye(4), (len(P), 1, 1)); M[:, :3] = P; return seg.segment_camera_trajectories(torch.from_numpy(M).float()).numpy()
            ok &= bool((segs(P0) == segs(PB)).all())
        else:
            ok = np.array_equal(cA, c0) and np.array_equal(cB, c0) and np.allclose(PB, P0, atol=1e-7)
        bad += not ok
    log(f"check 40 samples: bad {bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    for st in a.stage.split(","):
        log(f"=== {st} ==="); globals()[f"stage_{st}"](a)
