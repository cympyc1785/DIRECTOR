"""(R937) 이 코드가 답하는 질문: baseline (GenDoP · E.T.) scratch 재학습의 validation 용 val500 (v6 test 에서 seed 42 로 500 세그) 데이터를 각 모델 학습 형식으로 어떻게 만드나.
단계 (--stage 쉼표): gendop_val · et_val.  GenDoP 변환은 tmp/r883/run.py 의 rgbd_one · resample 을 그대로 import 해 쓴다 (train 과 같은 변환, 원천만 CLV/test).
실행: /data1/cympyc1785/miniconda3/envs/GenDoP/bin/python tmp/r937/prep.py --stage gendop_val,et_val"""
import argparse, collections, importlib.util, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r937"; DL = "/data1/cympyc1785/data/DynPose-LBM"
VAL = f"{L}/val500_v6test.txt"
GDV = f"{DL}/gendop_dynpose_v6_full_vlm/val500_r937"        # 새 이름 (원본 train/_scene 은 안 건드림)
ET_V6 = f"{DL}/et_dynpose_v6only_vlm"; ET_FULL = f"{DL}/et_dynpose_v6full_vlm"; ETV = f"{DL}/et_dynpose_v6only_vlm_val500_r937"
spec = importlib.util.spec_from_file_location("r883", f"{R}/tmp/r883/run.py"); r883 = importlib.util.module_from_spec(spec); sys.modules["r883"] = r883; spec.loader.exec_module(r883)
r883.GD = GDV                                                 # rgbd_one 이 {GD}/_scene/<v> 에 쓴다
log = lambda m: print(time.strftime("[%m-%d %H:%M] ") + m, flush=True)


def segs():
    return [tuple(l.strip().split("/")[1:]) for l in open(VAL) if l.strip()]


def layout_val(vk):   # r883.layout_one 과 같은 변환, 원천 = CLV/test, 출력 = GDV/data
    import numpy as np
    v, k = vk; src = f"{r883.CLV}/test/{v}__{k}_transforms_cleaning.json"; d = f"{GDV}/data/{v}"; b = f"{d}/{k}"
    if not os.path.isfile(src) or not os.path.isfile(f"{GDV}/_scene/{v}/depth.npy"):
        return vk, "missing"
    if os.path.isfile(f"{b}_caption.json"):
        return vk, "skip"
    cap = (json.load(open(f"{r883.C6}/dynpose/{v}/da3/{r883.PROMPTS}")).get(k) or {}).get("prompt_camera_with_scene_video", {}).get("concise")
    if not cap:
        return vk, "no_caption"
    os.makedirs(d, exist_ok=True)
    J = json.load(open(src)); P = np.array([f["transform_matrix"] for f in J["frames"]], dtype=np.float64)
    J2 = {kk: vv for kk, vv in J.items() if kk != "frames"}; J2["frames"] = [{"transform_matrix": m.tolist()} for m in r883.resample(P)]
    json.dump(J2, open(f"{b}_transforms_cleaning.json", "w"))
    for n, ext in (("rgb", "png"), ("depth", "npy"), ("intrinsics", "txt"), ("traj", "txt")):
        if not os.path.exists(f"{b}_{n}.{ext}"):
            os.link(f"{GDV}/_scene/{v}/{n}.{ext}", f"{b}_{n}.{ext}")
    json.dump({"Concise Interaction": cap}, open(f"{b}_caption.json", "w"), ensure_ascii=False)
    return vk, "ok"


def gendop_val(a):
    S = segs(); vs = sorted({v for v, _ in S}); os.makedirs(f"{GDV}/_scene", exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        c = collections.Counter(s for _, s in ex.map(r883.rgbd_one, vs, chunksize=4))
    log(f"gendop val rgbd scene {len(vs)}: {dict(c)}")
    with ProcessPoolExecutor(16) as ex:
        Rr = list(ex.map(layout_val, S, chunksize=16))
    ok = sorted(f"{v}/{k}" for (v, k), s in Rr if s in ("ok", "skip"))
    open(f"{GDV}/valid.txt", "w").write("\n".join(ok) + "\n")
    log(f"gendop val layout {len(S)}: {dict(collections.Counter(s for _, s in Rr))} → {GDV}/valid.txt ({len(ok)})")
    tr = {x.split("/")[0] for x in open(f"{DL}/gendop_dynpose_v6_full_vlm/train_valid_v6only.txt").read().split()}
    log(f"val video ∩ train video = {len(tr & set(vs))}")
    chk = ("import sys; sys.path.insert(0, '.'); from core.options import config_defaults; from core.provider import ShotTrajDataset;"
           f"opt = config_defaults['ArAE']; opt.cond_mode = 'depth+image+text'; opt.num_cond_tokens = 591; opt.path = '{GDV}/data';"
           f"opt.valid_txt = '{GDV}/valid.txt'; opt.frames_exact = True; opt.testset_size = 10**9; ds = ShotTrajDataset(opt, training=False); x = ds[0];"
           "print('check len', len(ds), 'coords', tuple(x['coords'].shape), 'text', repr(x['text'][:80]))")
    print(subprocess.run([r883.PG, "-c", chk], cwd=r883.GD_REPO, capture_output=True, text=True).stdout.strip().splitlines()[-1], flush=True)


def et_val(a):
    os.makedirs(ETV, exist_ok=True)
    for d in sorted(os.listdir(ET_FULL)):
        if not d.endswith("_split.txt") and not os.path.lexists(f"{ETV}/{d}"):
            os.symlink(f"{ET_FULL}/{d}", f"{ETV}/{d}")
    if not os.path.lexists(f"{ETV}/mixed_train_split.txt"):
        os.symlink(f"{ET_V6}/mixed_train_split.txt", f"{ETV}/mixed_train_split.txt")
    names = [f"{v}__{k}" for v, k in segs()]; te = set(open(f"{ET_V6}/mixed_test_split.txt").read().split("\n"))
    miss = [n for n in names if n not in te or not os.path.isfile(f"{ETV}/char/{n}.npy") or not os.path.isfile(f"{ETV}/caption_clip/seq/{n}.npy")]
    assert not miss, miss[:5]
    open(f"{ETV}/mixed_test_split.txt", "w").write("\n".join(names))     # 끝 개행 없음 (prepare_et_d200 규약)
    log(f"et val data_dir {ETV}: test {len(names)} · train = {ET_V6}/mixed_train_split.txt 심링크")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); a = ap.parse_args()
    for st in a.stage.split(","):
        log(f"=== {st} ==="); globals()[st](a)
