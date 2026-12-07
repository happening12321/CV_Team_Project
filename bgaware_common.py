"""
bgaware_common.py
=================
피트니스 운동 분류 프로젝트 — '배경 의존도 점검' 버전의 공통 함수 모음.

네 개의 노트북(bgaware_01 ~ bgaware_04)이 모두 이 파일을 불러서 씁니다.
  import bgaware_common as bc
  bc.setup()                 # 경로·설정·폰트·장치 준비

모든 결과는 데이터 폴더 아래 새 폴더 `outputs_bgaware/` 에만 저장되고,
비교는 이 폴더 안의 실험 기록(`runs_registry.csv`)에 있는 실험끼리만 합니다.
예전 폴더(outputs/, outputs_fg/, outputs_fgbg/)는 읽지도 쓰지도 않습니다.

[목차]
  0. 설정 · 공통 도구
  1. 데이터 불러오기 · 분할 점검
  2. EDA 보조 함수 (밝기·색 통계, 중복 확인)
  3. 전처리 (P0~P5) · Dataset · DataLoader
  4. 모델 · 학습 · 실험 실행 · 실험 기록
  5. 결과 분석 · 실험 비교
  6. 사람·기구 영역 추출 (라벨 미사용) · 누출 점검
  7. 배경판 · 배경 의존도 진단 · Grad-CAM · 형태 지름길 점검
  8. 튜닝 · 개선 실험 제안 규칙
  9. VLM(OpenAI) 분석
"""

# =============================================================================
# 0. 설정 · 공통 도구
# =============================================================================
import base64
import hashlib
import inspect
import io
import json
import math
import os
import platform
import random
import re
import sys
import textwrap
import time
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib

IN_NOTEBOOK = "ipykernel" in sys.modules          # Jupyter 에서 실행 중인지
if not IN_NOTEBOOK:
    matplotlib.use("Agg")                           # 스크립트 실행이면 창 없이 파일로만 저장

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

try:
    from tqdm import tqdm                           # 위젯 대신 텍스트 막대 (VS Code 에서 위젯이 안 그려지는 문제)
except ImportError:                                 # tqdm 이 없으면 진행 막대 없이 그대로
    def tqdm(x, **k):
        return x

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

PROJECT = "bgaware"
OUT_DIR_NAME = "outputs_bgaware"                    # ★ 이 프로젝트 전용 결과 폴더
OLD_DIR_NAMES = ("outputs", "outputs_fg", "outputs_fgbg")   # 예전 폴더 (사용 금지)

# ImageNet 사전학습 모델이 학습할 때 쓴 평균·표준편차 (정규화에 사용)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FILL_RGB = tuple(int(round(m * 255)) for m in IMAGENET_MEAN)   # (124, 116, 104): 패딩·지움 색

# 모델 입력으로 절대 쓰면 안 되는 열 (정답이거나 정답과 직접 연결된 정보)
LABEL_COLUMNS = ("target_id", "exercise", "equipment", "pose", "state_code")

# 영역 지도(region map)의 값: 모델 입력 이미지의 각 픽셀이 어디서 왔는지
R_BG, R_PERSON, R_EQUIP, R_FILL, R_PAD = 0, 1, 2, 3, 4
REGION_NAMES = {R_BG: "원래 배경", R_PERSON: "사람", R_EQUIP: "기구",
                R_FILL: "지움/교체 영역", R_PAD: "패딩"}

# 학습 전략
STRATEGIES = ["scratch", "feature", "partial", "full"]
STRATEGY_LABEL = {"scratch": "Scratch", "feature": "Feature Extraction",
                  "partial": "Partial Fine-tuning", "full": "Full Fine-tuning"}

# 전처리 후보 (03 노트북에서 비교)
PREP_DESC = {
    "P0": "원본 + 비율 유지 패딩 (기준)",
    "P1": "중앙 정사각형 크롭",
    "P2": "사람 박스 + 여백 크롭",
    "P3": "배경 흐림·흑백화 (사람·기구는 그대로)",
    "P4": "사람+기구만 남기고 배경을 평균색으로 지운 뒤 크롭",
    "P5": "학습 때 배경을 무작위로 교체 (평가는 원본)",
}
MASK_PREPS = ("P2", "P3", "P4", "P5")          # 사람·기구 마스크가 필요한 전처리
DETECTOR_AT_INFERENCE = ("P2", "P3", "P4")      # 추론할 때도 검출기가 필요한 전처리

# 중요 오류 ① 의 '비슷한 운동' 묶음 (과제 문서의 유사 운동 언급 + 운동 이름 기준, 팀 정의)
SIMILAR_SETS = {
    "상체 숙여 당기기·들기": ["덤벨 벤트오버 로우", "바벨 로우", "바벨 데드리프트"],
    "누워서 하는 복근": ["라잉 레그 레이즈", "바이시클 크런치"],
}

# 실행 설정 (노트북에서 bc.setup(...) 으로 일부 값을 바꿀 수 있음)
CFG = SimpleNamespace(
    data_dir=None, out_root=None,
    seed=42,
    img_size=224,
    batch_size=32,
    num_workers=None,           # None 이면 자동
    amp=True,                   # GPU 혼합 정밀도
    deterministic=False,
    train_pct=100,              # 학습 데이터 비율 (25 / 50 / 100)
    # 베이스라인 학습 조건 (진행 가이드의 예시 값)
    epochs=30, patience=None,   # None 이면 Early Stopping 없이 epochs 까지 학습 (best 가중치 저장은 유지)
    optimizer="adam", weight_decay=0.0, scheduler="none",
    lr={"scratch": 1e-3, "feature": 1e-3, "partial": 1e-4, "full": 1e-4},
    lr_head=None,               # None 이면 전체 같은 학습률 (튜닝 때 분류기만 다르게 줄 수 있음)
    partial_layers=("layer4",), # Partial FT 에서 fc 와 함께 학습할 레이어
    aug="flip_affine",          # none / flip_affine / flip_affine_color
    class_weight=False, label_smoothing=0.0,
    # 사람·기구 영역 추출 (값은 추출 전에 고정, Validation 결과를 보고 바꾸지 않음)
    person_score=0.5, mask_thr=0.5,
    box_score=0.30, text_score=0.25,
    near_margin=0.5,            # 기구 박스 중심이 '사람 박스를 이 비율만큼 넓힌 범위' 안이면 사람 근처로 봄
    max_box=0.6,                # 이미지 넓이의 60% 를 넘는 기구 박스는 버림 (배경 전체가 잡히는 경우)
    fg_dilate=6,                # 사람·기구 마스크를 넓히는 픽셀 수
    crop_margin=0.10,           # 크롭 박스 여백 (박스 크기 대비)
    equip_prompt="barbell. dumbbell. exercise machine. cable machine. rowing machine. dip bars.",
    gd_model="IDEA-Research/grounding-dino-tiny",
    sam_model="facebook/sam-vit-base",
    # 배경판 · P5
    plate_n=40,                 # (그룹, 카메라)마다 배경판을 만들 Train 이미지 수
    p5_synth_ratio=0.5,         # P5 에서 합성 배경(단색·그라데이션·노이즈)을 쓰는 비율
    # 배경 진단
    cam_n=10,                   # Grad-CAM 을 계산할 이미지 수 (클래스당)
    # 동작 확인용 축소 실행
    smoke_test=False, smoke_train_per_class=16, smoke_val_per_class=8, smoke_epochs=1,
    rerun=False,                # True 면 같은 설정의 완료된 실험도 다시 학습
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV = {}


def setup(data_dir=None, **overrides):
    """경로·설정·폰트·장치를 준비합니다. 노트북 맨 위에서 한 번 호출합니다.

    data_dir: metadata.csv 와 images/ 가 있는 폴더 (기본: 현재 폴더)
    overrides: CFG 값 바꾸기 (예: setup(smoke_test=True))
    """
    for k, v in overrides.items():
        if not hasattr(CFG, k):
            raise KeyError(f"알 수 없는 설정: {k}")
        setattr(CFG, k, v)
    d = Path(data_dir) if data_dir else Path.cwd()
    if not (d / "metadata.csv").exists():
        raise FileNotFoundError(f"{d} 에 metadata.csv 가 없습니다. data_dir 를 데이터 폴더로 지정하세요.")
    CFG.data_dir = d
    CFG.out_root = d / OUT_DIR_NAME
    if CFG.smoke_test:                                # 동작 확인 결과는 본 결과와 섞이지 않게 따로
        CFG.out_root = CFG.out_root / "smoke_test"
    assert d.joinpath(OUT_DIR_NAME).name not in OLD_DIR_NAMES
    CFG.out_root.mkdir(parents=True, exist_ok=True)

    if CFG.num_workers is None:                       # Windows 는 작업 프로세스 시작이 느려 적게
        CFG.num_workers = 2 if platform.system() == "Windows" else min(4, os.cpu_count() or 1)

    _set_korean_font()
    ENV.update({
        "python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "gpu_mem_GB": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
        if DEVICE.type == "cuda" else 0,
    })
    print(f"[setup] 데이터: {CFG.data_dir}")
    print(f"[setup] 결과 폴더: {CFG.out_root}  (이 프로젝트 결과만 저장·비교)")
    print(f"[setup] 장치: {ENV['device']} {ENV['gpu']} | workers={CFG.num_workers} | smoke_test={CFG.smoke_test}")
    return CFG


def _set_korean_font():
    """그래프에서 한글이 깨지지 않도록 운영체제별 한글 폰트 지정."""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def out_dir(*parts):
    """결과 폴더 아래 하위 폴더를 만들고 경로를 돌려줍니다. 예: out_dir('eda')"""
    p = CFG.out_root.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def section(title):
    print("\n" + "=" * 100 + f"\n  {title}\n" + "=" * 100)


def save_fig(fig, path, show=True):
    """그림을 파일로 저장하고 (노트북이면) 화면에도 보여줍니다."""
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    if show and IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def short_hash(obj, n=8):
    """설정 사전을 짧은 문자열로 요약 (같은 설정이면 같은 값)."""
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=_json_default)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:n]


def seed_everything(seed, deterministic=False):
    """난수 고정 (재현성). seed 는 성능 튜닝 대상이 아니라 '같은 조건 비교'를 위한 것."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# =============================================================================
# 1. 데이터 불러오기 · 분할 점검
# =============================================================================
def load_metadata():
    """metadata.csv 를 읽고 이미지 절대 경로 열(abs_path)을 붙입니다."""
    m = pd.read_csv(CFG.data_dir / "metadata.csv", encoding="utf-8-sig")
    m["abs_path"] = [str(CFG.data_dir / p) for p in m["image_path"]]
    return m


def load_class_names():
    """class_mapping.csv 순서대로 운동 이름 목록 (index = target_id)."""
    cm = pd.read_csv(CFG.data_dir / "class_mapping.csv", encoding="utf-8-sig").sort_values("target_id")
    return cm["exercise"].tolist()


def class_groups(meta, class_names):
    """클래스별 기구 그룹 (분석 전용: equipment 열은 모델 입력에 쓰지 않음)."""
    g = meta.groupby("target_id")["equipment"].agg(lambda s: s.mode().iloc[0])
    return [g[i] for i in range(len(class_names))]


def get_split(meta, split, pct=None):
    """분할별 데이터. Train 은 metadata_train_{pct}pct.csv 의 이미지만 사용."""
    if split != "train":
        return meta[meta["split"] == split].reset_index(drop=True)
    pct = pct or CFG.train_pct
    f = CFG.data_dir / f"metadata_train_{pct}pct.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f.name} 이 없습니다 (train_pct 는 25 / 50 / 100).")
    sub = pd.read_csv(f, encoding="utf-8-sig")
    ids = set(sub.loc[sub["split"] == "train", "image_id"])
    return meta[(meta["split"] == "train") & meta["image_id"].isin(ids)].reset_index(drop=True)


def train_frame(pct=None, seed=None):
    """학습에 쓰는 Train (동작 확인 모드면 클래스당 몇 장만)."""
    df = get_split(load_metadata(), "train", pct)
    return smoke_subset(df, CFG.smoke_train_per_class, seed or CFG.seed) if CFG.smoke_test else df


def val_frame(seed=None):
    """비교·진단에 쓰는 Validation (동작 확인 모드면 클래스당 몇 장만)."""
    df = get_split(load_metadata(), "val")
    return smoke_subset(df, CFG.smoke_val_per_class, seed or CFG.seed) if CFG.smoke_test else df


def check_split_leak(meta):
    """같은 사람·클립이 두 분할에 동시에 있는지 확인. 겹치면 멈춥니다."""
    rows = []
    for col in ["person_id", "clip_id"]:
        sets = {s: set(meta.loc[meta["split"] == s, col]) for s in ["train", "val", "test"]}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            rows.append({"기준": col, "분할 쌍": f"{a}-{b}", "겹치는 수": len(sets[a] & sets[b])})
    res = pd.DataFrame(rows)
    if res["겹치는 수"].sum() > 0:
        print(res.to_string(index=False))
        raise RuntimeError("분할 사이에 같은 사람/클립이 있습니다 (데이터 누수). 중지합니다.")
    return res


def smoke_subset(df, per_class, seed=0):
    """동작 확인용: 클래스마다 몇 장만 뽑기."""
    return (df.sample(frac=1, random_state=seed).groupby("target_id").head(per_class)
            .sort_values("image_id").reset_index(drop=True))


def load_rgb(path):
    """이미지를 RGB numpy 배열(H, W, 3, uint8)로 읽기."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


# =============================================================================
# 2. EDA 보조 함수
# =============================================================================
def _hsv_mean(arr):
    hsv = np.asarray(Image.fromarray(arr).convert("HSV")).reshape(-1, 3).astype(float)
    return hsv.mean(0)


def image_stats_one(path, border=0.15):
    """이미지 한 장의 밝기·색 통계.
    - 전체: 밝기 평균/표준편차, R/G/B 평균, H/S/V 평균
    - 가장자리 띠(border): 왼쪽·오른쪽 15% 열 + 위쪽 15% 행. 사람이 거의 없는 영역.
      (발이 닿는 아래쪽은 제외)
    - 중복 확인용: 파일 md5, 16x16 차이 해시(dHash, 256비트)
    """
    raw = Path(path).read_bytes()
    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    H, W = arr.shape[:2]
    gray = np.asarray(Image.fromarray(arr).convert("L"), dtype=float)
    bw, bh = int(W * border), int(H * border)
    bmask = np.zeros((H, W), bool)
    bmask[:, :bw] = True
    bmask[:, W - bw:] = True
    bmask[:bh, :] = True
    b_rgb = arr[bmask].astype(float)
    b_hsv = np.asarray(Image.fromarray(arr).convert("HSV"))[bmask].astype(float)
    small = np.asarray(Image.fromarray(arr).convert("L").resize((17, 16), Image.Resampling.BILINEAR), float)
    dhash = "".join("1" if v else "0" for v in (small[:, 1:] > small[:, :-1]).ravel())   # 옆 픽셀보다 밝은지
    hsv = _hsv_mean(arr)
    return {
        "bright_mean": gray.mean(), "bright_std": gray.std(),
        "R": arr[..., 0].mean(), "G": arr[..., 1].mean(), "B": arr[..., 2].mean(),
        "H": hsv[0], "S": hsv[1], "V": hsv[2],
        "border_bright": gray[bmask].mean(),
        "border_R": b_rgb[:, 0].mean(), "border_G": b_rgb[:, 1].mean(), "border_B": b_rgb[:, 2].mean(),
        "border_H": b_hsv[:, 0].mean(), "border_S": b_hsv[:, 1].mean(), "border_V": b_hsv[:, 2].mean(),
        "md5": hashlib.md5(raw).hexdigest(), "dhash": dhash, "h": H, "w": W, "mode": Image.open(io.BytesIO(raw)).mode,
    }


def compute_image_stats(df, cache_path):
    """모든 이미지의 통계를 계산해 CSV 로 저장 (이미 있으면 불러오기)."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        st = pd.read_csv(cache_path, dtype={"dhash": str})
        if "dhash" in st.columns and set(df["image_id"]) <= set(st["image_id"]):
            return df[["image_id"]].merge(st, on="image_id", how="left")
    rows, bad = [], []
    for iid, p in tqdm(zip(df["image_id"], df["abs_path"]), total=len(df), desc="이미지 통계"):
        try:
            rows.append({"image_id": iid, **image_stats_one(p)})
        except Exception as e:                      # 손상된 이미지
            bad.append({"image_id": iid, "error": str(e)})
    st = pd.DataFrame(rows)
    st.to_csv(cache_path, index=False, encoding="utf-8-sig")
    if bad:
        pd.DataFrame(bad).to_csv(cache_path.with_name("corrupted_images.csv"), index=False, encoding="utf-8-sig")
    return df[["image_id"]].merge(st, on="image_id", how="left")


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


# =============================================================================
# 3. 전처리 (P0~P5) · Dataset · DataLoader
# =============================================================================
def mask_dir():
    """현재 검출 설정으로 만든 마스크 폴더 (설정이 바뀌면 다른 폴더)."""
    return CFG.out_root / f"masks_{det_hash()}"


def read_mask(image_id, mdir=None):
    """저장된 영역 마스크 (0=배경, 1=사람, 2=기구)."""
    p = Path(mdir or mask_dir()) / f"{image_id}.png"
    if not p.exists():
        raise FileNotFoundError(f"마스크가 없습니다: {p}  (02 노트북의 영역 추출을 먼저 실행하세요)")
    return np.asarray(Image.open(p))


def bbox_of(mask):
    """True 영역을 감싸는 박스 (x0, y0, x1, y1). 없으면 None."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_box(box, margin, W, H):
    """박스를 크기 대비 margin 비율만큼 넓히기 (이미지 밖으로는 안 나감)."""
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(W, int(math.ceil(x1 + mx))), min(H, int(math.ceil(y1 + my))))


def fg_layers(lab, dilate):
    """마스크에서 사람, 기구, 사람∪기구, 넓힌 사람∪기구 영역."""
    person, equip = lab == 1, lab == 2
    fg = person | equip
    fgd = binary_dilation(fg, iterations=dilate) if (dilate > 0 and fg.any()) else fg
    return person, equip, fg, fgd


class BackgroundPool:
    """P5 에서 쓸 무작위 배경 모음.
    - 실제 장소 배경판 (Train 으로만 만든 '사람 없는 배경')
    - 합성 배경 (단색 / 그라데이션 / 노이즈)
    정답과 무관하게 균등하게 뽑습니다 → 모델이 '이 배경이면 이 운동'을 배울 수 없음."""

    def __init__(self, plates, synth_ratio=0.5):
        self.plates = [np.asarray(p, dtype=np.uint8) for p in plates]
        self.synth_ratio = synth_ratio if self.plates else 1.0

    def sample(self, rng, H, W):
        if rng.random() >= self.synth_ratio:
            p = self.plates[rng.integers(len(self.plates))]
            if p.shape[:2] != (H, W):
                p = np.asarray(Image.fromarray(p).resize((W, H), Image.Resampling.BILINEAR))
            return p.copy()
        kind = rng.integers(3)
        c1 = rng.integers(0, 256, 3)
        if kind == 0:                                               # 단색
            return np.broadcast_to(c1, (H, W, 3)).astype(np.uint8).copy()
        if kind == 1:                                               # 그라데이션
            c2 = rng.integers(0, 256, 3)
            t = np.linspace(0, 1, W if rng.random() < 0.5 else H)
            g = (c1[None] * (1 - t[:, None]) + c2[None] * t[:, None]).astype(np.uint8)
            return (np.broadcast_to(g[None], (H, W, 3)) if len(t) == W
                    else np.broadcast_to(g[:, None], (H, W, 3))).copy()
        noise = rng.normal(0, 40, (H // 8 + 1, W // 8 + 1, 3)) + c1       # 거친 노이즈 질감
        small = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8))
        return np.asarray(small.resize((W, H), Image.Resampling.BILINEAR)).copy()


def eval_prep(prep):
    """평가 때 쓰는 전처리. P5 는 학습 때만 배경을 바꾸고, 평가는 원본(P0)과 같음."""
    return "P0" if prep == "P5" else prep


def apply_prep(img, lab, prep, train=False, rng=None, pool=None):
    """원본 이미지에 전처리 후보를 적용합니다 (패딩 전 단계).

    img : (H, W, 3) uint8 원본
    lab : (H, W) 마스크 (0 배경, 1 사람, 2 기구) — P0/P1 은 None 가능
    반환: (처리된 이미지, 영역 지도)  ※ 영역 지도는 Grad-CAM 영역 비율 계산에 사용
    사람이 검출되지 않은 이미지는 마스크가 비어 있으므로 원본을 그대로 씁니다.
    """
    H, W = img.shape[:2]
    reg = np.zeros((H, W), np.uint8)
    if lab is not None:
        reg[lab == 2] = R_EQUIP
        reg[lab == 1] = R_PERSON
    if prep == "P0":
        return img, reg
    if prep == "P1":                                        # 가운데 정사각형 (짧은 변 기준)
        s = min(H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        return img[y0:y0 + s, x0:x0 + s], reg[y0:y0 + s, x0:x0 + s]
    if lab is None:
        raise ValueError(f"{prep} 는 마스크가 필요합니다.")
    person, equip, fg, fgd = fg_layers(lab, CFG.fg_dilate)
    if not person.any():                                    # 사람 미검출 → 원본 사용
        return img, reg
    if prep == "P2":                                        # 사람 박스 + 여백으로 자르기
        x0, y0, x1, y1 = expand_box(bbox_of(person), CFG.crop_margin, W, H)
        return img[y0:y1, x0:x1], reg[y0:y1, x0:x1]
    if prep == "P3":                                        # 배경만 흐리게 + 흑백
        gray = Image.fromarray(img).convert("L").filter(ImageFilter.GaussianBlur(radius=8))
        gray = np.repeat(np.asarray(gray)[..., None], 3, axis=2)
        out = img.copy()
        out[~fgd] = gray[~fgd]
        return out, reg
    if prep == "P4":                                        # 배경을 평균색으로 지우고 사람+기구 박스로 자르기
        out = img.copy()
        out[~fgd] = FILL_RGB
        reg = reg.copy()
        reg[~fgd] = R_FILL
        x0, y0, x1, y1 = expand_box(bbox_of(fgd), CFG.crop_margin, W, H)
        return out[y0:y1, x0:x1], reg[y0:y1, x0:x1]
    if prep == "P5":
        if not train:                                       # 평가는 원본
            return img, reg
        bg = pool.sample(rng, H, W)                         # 정답과 무관한 무작위 배경
        bg[fgd] = img[fgd]
        reg = reg.copy()
        reg[~fgd] = R_FILL
        return bg, reg
    raise ValueError(f"알 수 없는 전처리: {prep}")


def resize_pad(img, size, reg=None):
    """비율을 유지해 긴 변을 size 에 맞추고, 남는 곳을 평균색으로 채웁니다 (자르지 않음)."""
    H, W = img.shape[:2]
    s = size / max(H, W)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = FILL_RGB
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR))
    if reg is None:
        return canvas
    rcan = np.full((size, size), R_PAD, np.uint8)
    rcan[oy:oy + nh, ox:ox + nw] = np.asarray(Image.fromarray(reg).resize((nw, nh), Image.Resampling.NEAREST))
    return canvas, rcan


def build_tensor_tf(train, aug):
    """패딩까지 끝난 이미지 → 텐서. 증강은 Train 에만.
    베이스라인 증강은 좌우 반전 + 약한 이동·회전·크기 변화만 씁니다.
    (밝기·색은 배경 진단의 대상이라 베이스라인에서는 건드리지 않음 → 개선 실험 후보)"""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train or aug == "none":
        return T.Compose(norm)
    ops = [T.RandomHorizontalFlip(),
           T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=FILL_RGB)]
    if aug == "flip_affine_color":
        ops.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))
    return T.Compose(ops + norm)


class FitnessDataset(Dataset):
    """CSV 기반 Dataset: 이미지 읽기 → 전처리(P0~P5) → 패딩 → 증강 → 텐서.
    마스크는 저장된 파일에서 읽기만 합니다 (정답은 전처리에 쓰지 않음)."""

    def __init__(self, df, prep, train, size, aug="none", mdir=None, pool=None):
        self.paths = df["abs_path"].tolist()
        self.ids = df["image_id"].tolist()
        self.labels = df["target_id"].to_numpy(dtype=np.int64)
        self.prep, self.train, self.size, self.pool = prep, train, size, pool
        self.need_mask = prep in ("P2", "P3", "P4") or (prep == "P5" and train)
        self.mdir = str(mdir or mask_dir()) if self.need_mask else None
        self.tf = build_tensor_tf(train, aug)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_rgb(self.paths[i])
        lab = read_mask(self.ids[i], self.mdir) if self.need_mask else None
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))  # 작업 프로세스마다 재현 가능한 난수
        out, _ = apply_prep(img, lab, self.prep, train=self.train, rng=rng, pool=self.pool)
        x = self.tf(Image.fromarray(resize_pad(out, self.size)))
        return x, self.labels[i], i


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    nw = CFG.num_workers
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=nw,
                      pin_memory=DEVICE.type == "cuda", worker_init_fn=_seed_worker, generator=g,
                      persistent_workers=nw > 0)


def show_prep_examples(df, preps, path, n=4, pool=None, seed=0):
    """같은 이미지에 전처리 후보들을 적용한 모습 (모델 입력 그대로)."""
    rng = np.random.default_rng(seed)
    pick = df.sample(n, random_state=seed)
    fig, axes = plt.subplots(n, len(preps), figsize=(max(2.6 * len(preps), 4.5), 2.7 * n))
    axes = np.array(axes).reshape(n, len(preps))
    for r, (_, row) in enumerate(pick.iterrows()):
        img = load_rgb(row["abs_path"])
        lab = read_mask(row["image_id"]) if any(p in MASK_PREPS for p in preps) else None
        for c, p in enumerate(preps):
            out, _ = apply_prep(img, lab, p, train=(p == "P5"), rng=rng, pool=pool)
            axes[r, c].imshow(resize_pad(out, CFG.img_size))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"{p}\n" + textwrap.fill(PREP_DESC[p], 15), fontsize=8)
    save_fig(fig, path)


# =============================================================================
# 4. 모델 · 학습 · 실험 실행 · 실험 기록
# =============================================================================
def build_model(strategy, num_classes, partial_layers=("layer4",)):
    """ResNet18 을 전략에 맞게 구성.
    - scratch : 무작위 초기화, 전체 학습
    - feature : ImageNet 가중치, fc(분류기)만 학습 (백본·BatchNorm 통계 고정)
    - partial : ImageNet 가중치, partial_layers + fc 학습
    - full    : ImageNet 가중치, 전체 학습
    """
    weights = None if strategy == "scratch" else models.ResNet18_Weights.IMAGENET1K_V1
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)             # 출력층을 12개 클래스로
    if strategy == "feature":
        for n, p in m.named_parameters():
            p.requires_grad = n.startswith("fc.")
    elif strategy == "partial":
        keep = tuple(f"{l}." for l in partial_layers) + ("fc.",)
        for n, p in m.named_parameters():
            p.requires_grad = n.startswith(keep)
    return m


def set_train_mode(model):
    """학습 모드로 바꾸되, 고정된 BatchNorm 은 eval 로 두어 running 평균·분산도 고정."""
    model.train()
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            ps = list(mod.parameters())
            if ps and not any(p.requires_grad for p in ps):
                mod.eval()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def trainable_scope(model):
    order = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
    tops = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    return "+".join(sorted(tops, key=order.index))


def build_optimizer(model, hp):
    """학습할 파라미터만 옵티마이저에 넣습니다. lr_head 가 있으면 분류기(fc)만 다른 학습률."""
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    groups = [{"params": head, "lr": hp["lr_head"] or hp["lr"]}]
    if body:
        groups.append({"params": body, "lr": hp["lr"]})
    if hp["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, weight_decay=hp["weight_decay"])
    if hp["optimizer"] == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=hp["weight_decay"])
    return torch.optim.Adam(groups, weight_decay=hp["weight_decay"])


def build_scheduler(optimizer, hp):
    if hp["scheduler"] == "cosine":                 # Epoch 마다 학습률을 코사인 모양으로 줄임
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])
    return None


def macro_f1(y, p, K):
    return float(f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0))


def train_one_epoch(model, loader, criterion, optimizer, scaler, use_amp, K):
    set_train_mode(model)
    tot, n, ps, ys = 0.0, 0, [], []
    for x, y, _ in tqdm(loader, desc="  train", leave=False):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)                       # 순전파
        loss = criterion(logits.float(), y)         # 손실
        scaler.scale(loss).backward()               # 역전파
        scaler.step(optimizer)                      # 가중치 갱신
        scaler.update()
        tot += loss.item() * len(y)
        n += len(y)
        ps.append(logits.argmax(1).cpu())
        ys.append(y.cpu())
    p, y = torch.cat(ps).numpy(), torch.cat(ys).numpy()
    return {"loss": tot / n, "acc": accuracy_score(y, p), "macro_f1": macro_f1(y, p, K)}


@torch.no_grad()
def evaluate(model, loader, use_amp, K):
    """평가: 손실은 클래스 가중치 없이 계산 (실험끼리 비교 가능하도록)."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot, n, probs, labels, idx = 0.0, 0, [], [], []
    for x, y, i in tqdm(loader, desc="  eval ", leave=False):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        tot += ce(logits, y).item()
        n += len(y)
        probs.append(torch.softmax(logits, 1).cpu())
        labels.append(y.cpu())
        idx.append(i)
    order = np.argsort(torch.cat(idx).numpy())                  # Dataset 순서로 정렬
    probs = torch.cat(probs).numpy()[order]
    labels = torch.cat(labels).numpy()[order]
    preds = probs.argmax(1)
    return {"loss": tot / n, "probs": probs, "labels": labels, "preds": preds,
            "acc": accuracy_score(labels, preds), "macro_f1": macro_f1(labels, preds, K)}


def resolve_hparams(strategy, overrides):
    """전략별 기본값 + 공통 설정 + 이번 실험에서 바꾼 값."""
    hp = {"epochs": CFG.epochs, "patience": CFG.patience, "optimizer": CFG.optimizer,
          "lr": CFG.lr[strategy], "lr_head": CFG.lr_head, "weight_decay": CFG.weight_decay,
          "scheduler": CFG.scheduler, "batch_size": CFG.batch_size, "img_size": CFG.img_size,
          "aug": CFG.aug, "class_weight": CFG.class_weight, "label_smoothing": CFG.label_smoothing,
          "partial_layers": list(CFG.partial_layers), "train_pct": CFG.train_pct}
    for k, v in overrides.items():
        if k not in hp:
            raise KeyError(f"바꿀 수 없는 설정: {k}")
        hp[k] = list(v) if isinstance(v, tuple) else v
    if CFG.smoke_test:
        hp["epochs"] = CFG.smoke_epochs
    return hp


REGISTRY_NAME = "runs_registry.csv"


def registry():
    """이 프로젝트에서 완료된 실험 목록 (같은 이름은 마지막 기록만)."""
    p = CFG.out_root / REGISTRY_NAME
    if not p.exists():
        return pd.DataFrame()
    r = pd.read_csv(p, encoding="utf-8-sig")
    return r.drop_duplicates("run_name", keep="last").reset_index(drop=True)


def _append_registry(summary):
    p = CFG.out_root / REGISTRY_NAME
    old = pd.read_csv(p, encoding="utf-8-sig") if p.exists() else pd.DataFrame()
    flat = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in summary.items()}
    pd.concat([old, pd.DataFrame([flat])], ignore_index=True).to_csv(p, index=False, encoding="utf-8-sig")


def get_summary(run_name):
    return load_json(CFG.out_root / "runs" / run_name / "summary.json")


def run_experiment(name, stage, strategy, prep, seed=None, note="", **overrides):
    """실험 1회: 학습 → Val Macro F1 최고 가중치 저장 (patience 가 None 이면 Early Stopping 없음) → Validation 분석 → 기록.

    name   : 실험 이름 (결과 폴더 이름)
    stage  : v0 / v0_seed / prep / v1 / tune / improve  (비교할 때 묶는 단위)
    strategy: scratch / feature / partial / full
    prep   : P0 ~ P5
    overrides: 이번 실험에서 바꾸는 학습 조건 (예: lr=3e-4, weight_decay=1e-4)
    같은 설정으로 이미 끝난 실험이 있으면 다시 학습하지 않고 그 결과를 돌려줍니다.
    """
    seed = CFG.seed if seed is None else seed
    hp = resolve_hparams(strategy, overrides)
    key = {"strategy": strategy, "prep": prep, "seed": seed, **hp, "smoke_test": CFG.smoke_test,
           "det_hash": det_hash() if prep in MASK_PREPS else None, "amp": CFG.amp}
    cfg_hash = short_hash(key)

    reg = registry()
    if not CFG.rerun and len(reg) and "cfg_hash" in reg:
        same = reg[reg["cfg_hash"] == cfg_hash]
        if len(same):
            if (same["run_name"] == name).any():         # 같은 이름으로 이미 끝난 실험
                prev = name
            else:                                        # 다른 이름의 '실제 학습' 실험을 우선 사용
                real = same[same["alias_of"].isna()] if "alias_of" in same.columns else same
                prev = (real if len(real) else same).iloc[-1]["run_name"]
            print(f"[건너뜀] 같은 설정의 완료된 실험이 있습니다 → {prev} (결과 재사용)")
            s = get_summary(prev)
            if prev != name:                         # 다른 단계에서 같은 실험을 쓰는 경우: 별칭 기록
                alias = {**s, "run_name": name, "stage": stage, "alias_of": s.get("alias_of") or prev,
                         "note": note}
                rd = out_dir("runs", name)
                save_json(alias, rd / "summary.json")
                _append_registry(alias)
                return alias
            return s

    run_dir = out_dir("runs", name)
    if (run_dir / "summary.json").exists():
        print(f"  [주의] '{name}' 폴더에 다른 설정의 결과가 있어 덮어씁니다.")
    for f in run_dir.glob("*"):                      # 끝나지 않은 이전 시도는 지우고 새로
        if f.is_file():
            f.unlink()
    section(f"실험: {name}  |  {STRATEGY_LABEL[strategy]}  |  {prep}: {PREP_DESC[prep]}")
    seed_everything(seed, CFG.deterministic)
    use_amp = DEVICE.type == "cuda" and CFG.amp

    # ---- (1) 데이터 -----------------------------------------------------------------
    K = len(load_class_names())
    train_df, val_df = train_frame(hp["train_pct"]), val_frame()
    pool = BackgroundPool(load_plates_list(), CFG.p5_synth_ratio) if prep == "P5" else None
    train_ds = FitnessDataset(train_df, prep, True, hp["img_size"], hp["aug"], pool=pool)
    val_ds = FitnessDataset(val_df, eval_prep(prep), False, hp["img_size"])
    train_loader = make_loader(train_ds, hp["batch_size"], True, seed)
    val_loader = make_loader(val_ds, hp["batch_size"] * 2, False, seed)

    # ---- (2) 모델 · 손실 · 옵티마이저 --------------------------------------------------
    model = build_model(strategy, K, hp["partial_layers"]).to(DEVICE)
    n_total, n_train = count_params(model)
    weight = None
    if hp["class_weight"]:                                       # 역빈도 클래스 가중치
        cnt = np.bincount(train_df["target_id"], minlength=K).astype(float)
        weight = torch.tensor(cnt.sum() / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=hp["label_smoothing"])
    optimizer = build_optimizer(model, hp)
    scheduler = build_scheduler(optimizer, hp)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)

    cfg = {"run_name": name, "stage": stage, "strategy": strategy, "prep": prep,
           "prep_desc": PREP_DESC[prep], "eval_prep": eval_prep(prep), "seed": seed, "note": note,
           "overrides": overrides,
           **hp, "cfg_hash": cfg_hash, "det_hash": key["det_hash"], "amp": use_amp,
           "params_total": n_total, "params_trainable": n_train, "trainable_scope": trainable_scope(model),
           "n_train": len(train_df), "n_val": len(val_df), "smoke_test": CFG.smoke_test, "env": ENV}
    save_json(cfg, run_dir / "config.json")
    print(f"  Train {len(train_df)}장 | Val {len(val_df)}장 | 학습 범위 {cfg['trainable_scope']} "
          f"| 학습 파라미터 {n_train:,} / 전체 {n_total:,} ({n_train / n_total:.1%})")
    print(f"  epochs≤{hp['epochs']}, patience {hp['patience'] if hp['patience'] is not None else '없음(끝까지)'}, "
          f"{hp['optimizer']} lr {hp['lr']}"
          f"{' / fc ' + str(hp['lr_head']) if hp['lr_head'] else ''}, wd {hp['weight_decay']}, "
          f"sched {hp['scheduler']}, batch {hp['batch_size']}, img {hp['img_size']}, aug {hp['aug']}, "
          f"class_weight {hp['class_weight']}, ls {hp['label_smoothing']}")

    # ---- (3) 학습 (Val Macro F1 기준 최고 모델 저장 + patience 가 있으면 Early Stopping) ---
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    hist, best_f1, best_epoch, best_state, bad = [], -1.0, 0, None, 0
    t_all = time.perf_counter()
    for epoch in range(1, hp["epochs"] + 1):
        _sync()
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler, use_amp, K)
        _sync()
        t_train = time.perf_counter() - t0
        t1 = time.perf_counter()
        va = evaluate(model, val_loader, use_amp, K)
        t_val = time.perf_counter() - t1
        lr_now = optimizer.param_groups[-1]["lr"]
        if scheduler is not None:
            scheduler.step()
        hist.append({"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"],
                     "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"], "lr": lr_now,
                     "train_time_s": t_train, "val_time_s": t_val, "imgs_per_s": len(train_df) / t_train})
        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad = va["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model": best_state, "epoch": epoch, "config": cfg}, run_dir / "best.pt")
        else:
            bad += 1
        print(f"  [{epoch:02d}/{hp['epochs']}] train loss {tr['loss']:.4f} f1 {tr['macro_f1']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} f1 {va['macro_f1']:.4f} | "
              f"{t_train:.0f}s+{t_val:.0f}s {'*' if improved else ''}")
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        if hp["patience"] is not None and bad >= hp["patience"]:
            print(f"  Early Stopping: {hp['patience']} Epoch 동안 Val Macro F1 개선 없음")
            break
    total_time = time.perf_counter() - t_all
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if DEVICE.type == "cuda" else 0.0
    hist = pd.DataFrame(hist)
    plot_curves(hist, run_dir / "curves.png", name)

    # ---- (4) 최고 가중치로 Validation 상세 분석 ---------------------------------------
    model.load_state_dict(best_state)
    va = evaluate(model, val_loader, use_amp, K)
    res = analyze_split(val_df, va, "val", run_dir, name)

    # ---- (5) 요약 기록 -------------------------------------------------------------------
    b = hist.loc[hist["epoch"] == best_epoch].iloc[0]
    ep_total = hist["train_time_s"] + hist["val_time_s"]
    summary = {"run_name": name, "stage": stage, "strategy": strategy, "prep": prep, "seed": seed,
               "note": note, "overrides": overrides, "cfg_hash": cfg_hash, "train_pct": hp["train_pct"],
               "lr": hp["lr"], "lr_head": hp["lr_head"], "optimizer": hp["optimizer"],
               "weight_decay": hp["weight_decay"], "scheduler": hp["scheduler"], "batch_size": hp["batch_size"],
               "img_size": hp["img_size"], "aug": hp["aug"], "class_weight": hp["class_weight"],
               "partial_layers": "+".join(hp["partial_layers"]), "trainable_scope": cfg["trainable_scope"],
               "params_total": n_total, "params_trainable": n_train,
               "epochs_max": hp["epochs"], "epochs_run": len(hist), "best_epoch": best_epoch,
               "train_f1_at_best": b["train_macro_f1"], "train_loss_at_best": b["train_loss"],
               "best_val_loss": hist["val_loss"].min(), **res,
               "train_minus_val_f1": b["train_macro_f1"] - res["val_macro_f1"],
               "mean_epoch_s": ep_total.mean(), "mean_epoch_train_s": hist["train_time_s"].mean(),
               "total_time_s": total_time, "time_to_best_s": float(ep_total.iloc[:best_epoch].sum()),
               "imgs_per_s": hist["imgs_per_s"].mean(), "peak_gpu_mem_GB": round(peak, 2),
               "detector_at_inference": prep in DETECTOR_AT_INFERENCE,
               "gpu": ENV.get("gpu", "cpu"), "smoke_test": CFG.smoke_test,
               "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    save_json(summary, run_dir / "summary.json")
    _append_registry(summary)
    print(f"\n  완료: {total_time / 60:.1f}분, best epoch {best_epoch}, Val Macro F1 {res['val_macro_f1']:.4f}")
    del model, optimizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def get_overrides(name):
    """그 실험에서 기본값 대비 바꾼 학습 조건 (튜닝·개선 실험을 이어 쌓을 때 사용)."""
    o = get_summary(name).get("overrides") or {}
    return json.loads(o) if isinstance(o, str) else dict(o)


def estimate_epoch_time(strategy, prep="P0", n_batches=30):
    """학습 몇 배치만 돌려 1 Epoch 시간을 추정합니다 (본 학습 전에 전체 실험 시간 계산용)."""
    seed_everything(CFG.seed)
    hp = resolve_hparams(strategy, {})
    tr, va = train_frame(), val_frame()
    K = len(load_class_names())
    loader = make_loader(FitnessDataset(tr, prep, True, hp["img_size"], hp["aug"]), hp["batch_size"], True, CFG.seed)
    model = build_model(strategy, K).to(DEVICE)
    opt = build_optimizer(model, hp)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda" and CFG.amp)
    crit = nn.CrossEntropyLoss()
    set_train_mode(model)
    times, t_last = [], time.perf_counter()
    for b, (x, y, _) in enumerate(loader):          # 이미지 읽기·전처리 시간까지 포함해 측정
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda" and CFG.amp):
            loss = crit(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        _sync()
        now = time.perf_counter()
        if b > 2:                                   # 처음 몇 배치는 준비 시간이 섞여서 제외
            times.append(now - t_last)
        t_last = now
        if b >= n_batches:
            break
    per_batch = float(np.mean(times)) if times else float("nan")
    n_tr_b = math.ceil(len(tr) / hp["batch_size"])
    n_va_b = math.ceil(len(va) / (hp["batch_size"] * 2))
    est = per_batch * n_tr_b + per_batch * 0.35 * n_va_b * 2     # 검증은 역전파가 없어 대략 1/3
    del model
    return {"strategy": strategy, "s_per_batch": per_batch, "train_batches": n_tr_b, "epoch_s_est": est}


def resolve_run(name):
    """별칭(같은 실험을 다른 단계에서 재사용)이면 실제 학습한 실험 이름으로."""
    s = get_summary(name)
    return s.get("alias_of") or name


def load_run_model(name):
    """저장된 최고 가중치로 모델 불러오기."""
    real = resolve_run(name)
    ck = torch.load(CFG.out_root / "runs" / real / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["strategy"], len(load_class_names()), cfg.get("partial_layers", ["layer4"]))
    model.load_state_dict(ck["model"])
    return model.to(DEVICE).eval(), cfg


def run_dir_of(name):
    return CFG.out_root / "runs" / resolve_run(name)


def evaluate_run_on(name, df, split, save_dir):
    """저장된 모델을 다른 분할(예: Test)에 평가하고 같은 방식으로 분석."""
    model, cfg = load_run_model(name)
    ds = FitnessDataset(df, cfg["eval_prep"], False, cfg["img_size"])
    t0 = time.perf_counter()
    out = evaluate(model, make_loader(ds, cfg["batch_size"] * 2, False, CFG.seed),
                   DEVICE.type == "cuda" and CFG.amp, len(load_class_names()))
    el = time.perf_counter() - t0
    res = analyze_split(df, out, split, save_dir, name)
    res.update({f"{split}_inference_s": el, f"{split}_ms_per_image": el / len(df) * 1000})
    del model
    return res, out


# =============================================================================
# 5. 결과 분석 · 실험 비교
# =============================================================================
def plot_curves(hist, path, title):
    """Epoch별 Loss / Macro F1 / Accuracy (Train vs Validation)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, k, t in zip(axes, ["loss", "macro_f1", "acc"], ["Loss", "Macro F1", "Accuracy"]):
        ax.plot(hist["epoch"], hist[f"train_{k}"], "o-", label="Train")
        ax.plot(hist["epoch"], hist[f"val_{k}"], "o-", label="Validation")
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    best = hist.loc[hist["val_macro_f1"].idxmax(), "epoch"]
    for ax in axes:
        ax.axvline(best, color="gray", ls="--", lw=1)
    fig.suptitle(f"{title} (점선: best epoch {best})")
    save_fig(fig, path, show=False)


def _class_meta():
    meta = load_metadata()
    names = load_class_names()
    return names, class_groups(meta, names)


def similar_set_of(name):
    for k, v in SIMILAR_SETS.items():
        if name in v:
            return k
    return None


def error_type(true_name, pred_name, true_group, pred_group):
    """중요 오류 분류.
    ① similar : 비슷한 운동 묶음 안의 혼동
    ② cross_group : 기구 종류가 다른 운동으로 혼동 (더 심각)
    other : 같은 기구 그룹 안의 기타 혼동"""
    if true_name == pred_name:
        return "correct"
    if true_group != pred_group:
        return "cross_group"
    s = similar_set_of(true_name)
    if s is not None and s == similar_set_of(pred_name):
        return "similar"
    return "other"


def analyze_split(df, out, split, run_dir, title):
    """클래스별 지표, Confusion Matrix, 중요 오류 ①②③, 카메라·프레임·사람·클립 분석.
    반환하는 지표 이름은 '{split}_...' 형식 (예: val_macro_f1)."""
    names, groups = _class_meta()
    K = len(names)
    y, p, prob = out["labels"], out["preds"], out["probs"]
    run_dir = Path(run_dir)

    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(K)), zero_division=0)
    rep = pd.DataFrame({"class": names, "group": groups, "precision": prec, "recall": rec, "f1": f1, "support": sup})
    rep.to_csv(run_dir / f"{split}_class_report.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y, p, labels=list(range(K)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(run_dir / f"{split}_confusion.csv", encoding="utf-8-sig")
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(cmn, annot=(cmn * 100).round(0).astype(int), fmt="d", cmap="Blues", vmin=0, vmax=1,
                xticklabels=names, yticklabels=names, ax=ax, cbar=False)
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    ax.set_title(f"[{split}] {title}\nConfusion Matrix (행 기준 %) Acc={out['acc']:.4f}, Macro F1={out['macro_f1']:.4f}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save_fig(fig, run_dir / f"{split}_confusion.png", show=False)

    pred = df[["image_id", "abs_path", "target_id", "person_id", "clip_id", "camera", "frame_no",
               "state_code", "pose"]].copy().reset_index(drop=True)
    pred["pred"] = p
    pred["true_name"] = [names[i] for i in y]
    pred["pred_name"] = [names[i] for i in p]
    pred["true_group"] = [groups[i] for i in y]
    pred["pred_group"] = [groups[i] for i in p]
    pred["confidence"] = prob.max(1)
    pred["prob_true"] = prob[np.arange(len(y)), y]
    pred["correct"] = y == p
    pred["error_type"] = [error_type(a, b, c, d) for a, b, c, d in
                          zip(pred["true_name"], pred["pred_name"], pred["true_group"], pred["pred_group"])]
    pred.to_csv(run_dir / f"{split}_predictions.csv", index=False, encoding="utf-8-sig")
    np.save(run_dir / f"{split}_probs.npy", prob)

    def by(col):
        rows = [{col: v, "n": len(g), "acc": g["correct"].mean(),
                 "macro_f1": f1_score(g["target_id"], g["pred"], average="macro", zero_division=0)}
                for v, g in pred.groupby(col)]
        return pd.DataFrame(rows)

    for col in ["camera", "frame_no", "person_id"]:
        by(col).to_csv(run_dir / f"{split}_by_{col}.csv", index=False, encoding="utf-8-sig")

    pairs = [(names[i], names[j], int(cm[i, j]), cm[i, j] / max(1, cm[i].sum()),
              error_type(names[i], names[j], groups[i], groups[j]))
             for i in range(K) for j in range(K) if i != j and cm[i, j] > 0]
    pairs = pd.DataFrame(pairs, columns=["true", "pred", "count", "rate_of_true", "error_type"]).sort_values(
        "count", ascending=False)
    pairs.to_csv(run_dir / f"{split}_top_confusions.csv", index=False, encoding="utf-8-sig")

    # 클립 단위 투표 (참고): 같은 클립 8장의 확률 평균
    cp = pd.DataFrame(prob).groupby(pred["clip_id"].values).mean()
    ct = pred.groupby("clip_id")["target_id"].first().reindex(cp.index).values
    cpred = cp.values.argmax(1)
    et = pred["error_type"].value_counts()
    res = {f"{split}_acc": out["acc"], f"{split}_macro_f1": out["macro_f1"], f"{split}_loss": out["loss"],
           f"{split}_min_recall": float(rep["recall"].min()),
           f"{split}_min_recall_class": rep.loc[rep["recall"].idxmin(), "class"],
           f"{split}_err_total": int((~pred["correct"]).sum()),
           f"{split}_err_similar": int(et.get("similar", 0)),
           f"{split}_err_cross_group": int(et.get("cross_group", 0)),
           f"{split}_err_other": int(et.get("other", 0)),
           f"{split}_clip_vote_acc": float((cpred == ct).mean()),
           f"{split}_clip_vote_f1": float(f1_score(ct, cpred, average="macro", zero_division=0))}
    return res


def compare_runs(names, path_prefix, title, label_col="run_name"):
    """이 프로젝트에서 실행한 실험(names)끼리만 비교: 표 + 그래프."""
    reg = registry()
    s = reg[reg["run_name"].isin(names)].set_index("run_name").reindex(names).reset_index()
    missing = s[s["val_macro_f1"].isna()]["run_name"].tolist()
    if missing:
        print("  [주의] 기록에 없는 실험(아직 실행 안 됨):", missing)
        s = s.dropna(subset=["val_macro_f1"])
    cols = ["run_name", "stage", "strategy", "prep", "trainable_scope", "params_trainable", "lr", "epochs_run",
            "best_epoch", "val_macro_f1", "val_acc", "val_min_recall", "val_min_recall_class",
            "val_err_similar", "val_err_cross_group", "train_minus_val_f1", "mean_epoch_s", "total_time_s",
            "time_to_best_s"]
    tbl = s[[c for c in cols if c in s.columns]]
    tbl.to_csv(f"{path_prefix}_table.csv", index=False, encoding="utf-8-sig")

    labels = s[label_col].astype(str).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.45 * len(s) + 2.5))
    axes[0].barh(labels, s["val_macro_f1"], color="#4C72B0")
    for i, v in enumerate(s["val_macro_f1"]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    axes[0].set_xlim(0, 1.05)
    axes[0].invert_yaxis()
    axes[0].set_title("Validation Macro F1")
    axes[1].scatter(s["total_time_s"] / 60, s["val_macro_f1"], s=60)
    for _, r in s.iterrows():
        axes[1].annotate(str(r[label_col]), (r["total_time_s"] / 60, r["val_macro_f1"]), fontsize=7)
    axes[1].set_xlabel("전체 학습 시간 (분)")
    axes[1].set_ylabel("Val Macro F1")
    axes[1].set_title("성능 vs 학습 시간")
    axes[1].grid(alpha=0.3)
    fig.suptitle(title)
    save_fig(fig, f"{path_prefix}_f1_time.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for nm, lb in zip(s["run_name"], labels):
        h = pd.read_csv(run_dir_of(nm) / "history.csv")
        ln, = axes[0].plot(h["epoch"], h["val_loss"], "-", label=lb)
        axes[0].plot(h["epoch"], h["train_loss"], ":", color=ln.get_color())
        axes[1].plot(h["epoch"], h["val_macro_f1"], "-", label=lb)
        axes[2].plot((h["train_time_s"] + h["val_time_s"]).cumsum() / 60, h["val_macro_f1"], "-", label=lb)
    axes[0].set_title("Loss (실선 Val, 점선 Train)")
    axes[1].set_title("Val Macro F1 (Epoch)")
    axes[2].set_title("Val Macro F1 (누적 시간, 분)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle(title)
    save_fig(fig, f"{path_prefix}_curves.png")

    rdf = pd.DataFrame({lb: pd.read_csv(run_dir_of(nm) / "val_class_report.csv").set_index("class")["recall"]
                        for nm, lb in zip(s["run_name"], labels)}).T
    fig, ax = plt.subplots(figsize=(14, 0.5 * len(rdf) + 2))
    sns.heatmap(rdf, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set_title(f"{title} — 클래스별 Recall (Validation)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save_fig(fig, f"{path_prefix}_class_recall.png")
    return tbl


def curve_diagnosis(name):
    """학습 곡선으로 상태 진단 (튜닝 근거)."""
    s = get_summary(name)
    h = pd.read_csv(run_dir_of(name) / "history.csv")
    be = int(s["best_epoch"])
    after = h[h["epoch"] > be]
    vl_min_ep = int(h.loc[h["val_loss"].idxmin(), "epoch"])
    return {"run_name": name, "best_epoch": be, "epochs_run": int(s["epochs_run"]), "epochs_max": int(s["epochs_max"]),
            "gap_f1": float(s["train_minus_val_f1"]),
            "train_f1_at_best": float(s["train_f1_at_best"]), "val_f1": float(s["val_macro_f1"]),
            "val_loss_min_epoch": vl_min_ep,
            "val_loss_rise": float(h["val_loss"].iloc[-1] - h["val_loss"].min()),
            "still_improving": be >= int(s["epochs_max"]) - 1,
            "early_peak": be <= 3 and len(after) > 0}


# =============================================================================
# 6. 사람·기구 영역 추출 (라벨 미사용) · 누출 점검
# =============================================================================
def det_config():
    """검출 설정 (이 값들로 마스크 폴더 이름의 해시를 만듦)."""
    return {"person_model": "maskrcnn_resnet50_fpn_v2 (COCO)", "person_score": CFG.person_score,
            "mask_thr": CFG.mask_thr, "box_score": CFG.box_score, "text_score": CFG.text_score,
            "near_margin": CFG.near_margin, "max_box": CFG.max_box, "prompt": CFG.equip_prompt,
            "gd_model": CFG.gd_model, "sam_model": CFG.sam_model}


def det_hash():
    return short_hash(det_config())


class Detectors:
    """사람 검출(Mask R-CNN) + 기구 검출(Grounding DINO) + 기구 모양(SAM) 모델 묶음."""

    def __init__(self, person, gd_proc, gd, sam_proc, sam):
        self.person, self.gd_proc, self.gd, self.sam_proc, self.sam = person, gd_proc, gd, sam_proc, sam


def require_detectors():
    """Grounding DINO + SAM (+ Mask R-CNN) 을 쓸 수 있는지 확인하고 불러옵니다.
    하나라도 안 되면 원인을 알려 주고 '중지'합니다 (대체 방법으로 몰래 넘어가지 않음)."""
    problems = []
    try:
        import transformers
        v = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
        if v < (4, 40):
            problems.append(f"transformers {transformers.__version__} (4.40 이상 필요: pip install -U transformers)")
    except ImportError:
        problems.append("transformers 미설치 (pip install transformers)")
    if problems:
        raise RuntimeError("Grounding DINO/SAM 을 사용할 수 없어 중지합니다:\n  - " + "\n  - ".join(problems))
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor)
    try:
        person = models.detection.maskrcnn_resnet50_fpn_v2(
            weights=models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(DEVICE).eval()
    except Exception as e:
        problems.append(f"Mask R-CNN 가중치 불러오기 실패: {e}")
    try:
        gd_proc = AutoProcessor.from_pretrained(CFG.gd_model)
        gd = AutoModelForZeroShotObjectDetection.from_pretrained(CFG.gd_model).to(DEVICE).eval()
    except Exception as e:
        problems.append(f"Grounding DINO ({CFG.gd_model}) 불러오기 실패: {e}")
    try:
        sam_proc = SamProcessor.from_pretrained(CFG.sam_model)
        sam = SamModel.from_pretrained(CFG.sam_model).to(DEVICE).eval()
    except Exception as e:
        problems.append(f"SAM ({CFG.sam_model}) 불러오기 실패: {e}")
    if problems:
        raise RuntimeError("Grounding DINO/SAM 을 사용할 수 없어 중지합니다:\n  - " + "\n  - ".join(problems))
    print(f"[검출기] Mask R-CNN + {CFG.gd_model} + {CFG.sam_model} 준비 완료 ({DEVICE})")
    return Detectors(person, gd_proc, gd, sam_proc, sam)


def _gd_post(proc, outputs, input_ids, H, W):
    """transformers 버전에 따라 인자 이름이 달라서 둘 다 시도."""
    kw = dict(text_threshold=CFG.text_score, target_sizes=[(H, W)])
    for extra in [{"threshold": CFG.box_score, "input_ids": input_ids},       # 최신 버전
                  {"box_threshold": CFG.box_score, "input_ids": input_ids},   # 4.40 ~ 4.50
                  {"threshold": CFG.box_score}]:                              # input_ids 인자가 없는 버전
        try:
            return proc.post_process_grounded_object_detection(outputs, **extra, **kw)[0]
        except TypeError:
            continue
    raise RuntimeError("Grounding DINO 후처리 함수의 인자 형식을 알 수 없습니다 (transformers 버전 확인).")


@torch.no_grad()
def detect_one(det, img):
    """이미지 한 장에서 사람·기구 영역을 찾습니다. ★ 이미지만 받습니다 (정답 정보 없음).

    1) 사람: Mask R-CNN 결과 중 점수 기준 이상인 사람 가운데 가장 큰 한 명
    2) 기구: 모든 이미지에 같은 검색어로 Grounding DINO 박스 → 사람 근처·적당한 크기만 → SAM 으로 모양
    반환: 마스크(0 배경 / 1 사람 / 2 기구), 정보 사전
    """
    H, W = img.shape[:2]
    lab = np.zeros((H, W), np.uint8)
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(DEVICE)
    out = det.person([x])[0]
    keep = (out["labels"] == 1) & (out["scores"] >= CFG.person_score)       # COCO 1번 = 사람
    info = {"status": "no_person", "person_score": 0.0, "n_equip": 0}
    if keep.sum() == 0:
        return lab, info
    boxes, masks, scores = out["boxes"][keep], out["masks"][keep], out["scores"][keep]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    k = int(areas.argmax())                                                 # 가장 큰 사람
    person = (masks[k, 0] > CFG.mask_thr).cpu().numpy()
    if not person.any():
        return lab, info
    px0, py0, px1, py1 = boxes[k].tolist()
    info.update({"status": "ok", "person_score": float(scores[k])})

    pil = Image.fromarray(img)
    inp = det.gd_proc(images=pil, text=CFG.equip_prompt, return_tensors="pt").to(DEVICE)
    r = _gd_post(det.gd_proc, det.gd(**inp), inp["input_ids"], H, W)
    pw, ph = px1 - px0, py1 - py0
    nx0, ny0 = px0 - CFG.near_margin * pw, py0 - CFG.near_margin * ph
    nx1, ny1 = px1 + CFG.near_margin * pw, py1 + CFG.near_margin * ph
    sel = []
    for b in r["boxes"].tolist():
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        area = (b[2] - b[0]) * (b[3] - b[1]) / (H * W)
        if nx0 <= cx <= nx1 and ny0 <= cy <= ny1 and area <= CFG.max_box:
            sel.append(b)
    if sel:
        s_in = det.sam_proc(pil, input_boxes=[sel], return_tensors="pt").to(DEVICE)
        s_out = det.sam(**s_in, multimask_output=False)
        ms = det.sam_proc.image_processor.post_process_masks(
            s_out.pred_masks.cpu(), s_in["original_sizes"].cpu(), s_in["reshaped_input_sizes"].cpu())[0]
        eq = ms.reshape(-1, H, W).any(0).numpy()
        lab[eq] = 2
        info["n_equip"] = len(sel)
    lab[person] = 1                                                          # 사람이 기구보다 우선
    return lab, info


def mask_info_row(image_id, lab, info):
    """형태 정보 (크롭 크기·비율, 사람 위치·크기, 기구 검출 여부) — 이미지와 마스크만 사용."""
    H, W = lab.shape
    person, equip, fg, fgd = fg_layers(lab, CFG.fg_dilate)
    row = {"image_id": image_id, **info, "equip_found": bool(equip.any()),
           "person_area": person.mean(), "equip_area": equip.mean(), "fg_area": fgd.mean()}
    pb = bbox_of(person)
    if pb:
        row.update({"p_x": (pb[0] + pb[2]) / 2 / W, "p_y": (pb[1] + pb[3]) / 2 / H,
                    "p_w": (pb[2] - pb[0]) / W, "p_h": (pb[3] - pb[1]) / H,
                    "p_aspect": (pb[2] - pb[0]) / max(1, pb[3] - pb[1])})
        fb = bbox_of(fgd)
        row.update({"fg_w": (fb[2] - fb[0]) / W, "fg_h": (fb[3] - fb[1]) / H,
                    "fg_aspect": (fb[2] - fb[0]) / max(1, fb[3] - fb[1])})
    return row


def extract_masks(items, det, tag):
    """여러 이미지의 마스크를 만들어 저장합니다. ★ image_id, image_path 두 열만 받습니다.

    items: DataFrame[image_id, image_path(또는 abs_path)]
    이미 만든 마스크는 건너뜁니다 (중간에 끊겨도 이어서 실행 가능).
    """
    allowed = {"image_id", "image_path", "abs_path"}
    bad = [c for c in items.columns if c not in allowed]
    if bad:
        raise ValueError(f"추출 함수에는 이미지 정보만 넘겨야 합니다. 받은 불필요한 열: {bad}")
    md = mask_dir()
    md.mkdir(parents=True, exist_ok=True)
    save_json(det_config(), md / "det_config.json")
    path_col = "abs_path" if "abs_path" in items.columns else "image_path"
    info_path = md / f"mask_info_{tag}.csv"
    done = pd.read_csv(info_path) if info_path.exists() else pd.DataFrame(columns=["image_id"])
    done_ids = set(done["image_id"])
    rows, t0 = [], time.perf_counter()
    todo = items[~items["image_id"].isin(done_ids) | ~items["image_id"].map(lambda i: (md / f"{i}.png").exists())]
    print(f"[영역 추출:{tag}] 전체 {len(items)}장 중 새로 추출 {len(todo)}장 → {md}")
    for n, (iid, p) in enumerate(tqdm(zip(todo["image_id"], todo[path_col]), total=len(todo), desc=f"추출 {tag}")):
        img = load_rgb(p if Path(p).is_absolute() else CFG.data_dir / p)
        lab, info = detect_one(det, img)
        Image.fromarray(lab).save(md / f"{iid}.png")
        rows.append(mask_info_row(iid, lab, info))
        if (n + 1) % 500 == 0:                                   # 500장마다 중간 저장
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("image_id", keep="last")
            done.to_csv(info_path, index=False)
            rows = []
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("image_id", keep="last")
        done.to_csv(info_path, index=False)
    if len(todo):
        el = time.perf_counter() - t0
        print(f"  소요 {el / 60:.1f}분 ({el / len(todo):.3f}s/장)")
        save_json({"tag": tag, "n": len(todo), "total_s": el, "s_per_image": el / len(todo), "device": str(DEVICE)},
                  md / f"extract_timing_{tag}.json")
    return done[done["image_id"].isin(items["image_id"])].reset_index(drop=True)


def load_mask_info(tags=("train", "val")):
    md = mask_dir()
    parts = [pd.read_csv(md / f"mask_info_{t}.csv") for t in tags if (md / f"mask_info_{t}.csv").exists()]
    if not parts:
        raise FileNotFoundError(f"{md} 에 mask_info 가 없습니다. 02 노트북의 영역 추출을 먼저 실행하세요.")
    return pd.concat(parts, ignore_index=True).drop_duplicates("image_id", keep="last")


def leak_code_check():
    """코드 점검: 추출 함수의 인자와 소스에 라벨 열 이름이 없는지 자동 확인."""
    rows = []
    for fn in [detect_one, extract_masks, mask_info_row, fg_layers]:
        src = inspect.getsource(fn)
        args = list(inspect.signature(fn).parameters)
        found = [c for c in LABEL_COLUMNS if re.search(rf"\b{c}\b", src)]
        rows.append({"함수": fn.__name__, "인자": ", ".join(args),
                     "소스 안 라벨 열 이름": ", ".join(found) or "없음", "통과": not found})
    res = pd.DataFrame(rows)
    if not res["통과"].all():
        print(res.to_string(index=False))
        raise RuntimeError("추출 함수에서 라벨 열 이름이 발견되었습니다. 중지합니다.")
    return res


def leak_data_check(det, items, n=24, seed=0):
    """데이터 점검: 표본을 이미지만으로 다시 검출해 저장된 마스크와 같은지(IoU) 확인."""
    pick = items.sample(min(n, len(items)), random_state=seed)
    rows = []
    for iid, p in zip(pick["image_id"], pick["abs_path"]):
        lab, _ = detect_one(det, load_rgb(p))
        saved = read_mask(iid)

        def iou(a, b):
            u = (a | b).sum()
            return 1.0 if u == 0 else (a & b).sum() / u
        rows.append({"image_id": iid, "사람 IoU": iou(lab == 1, saved == 1), "영역 IoU": iou(lab > 0, saved > 0)})
    return pd.DataFrame(rows)


# =============================================================================
# 7. 배경판 · 배경 의존도 진단 · Grad-CAM · 형태 지름길
# =============================================================================
def plate_dir():
    return CFG.out_root / f"plates_{det_hash()}"


def build_plates(train_df, groups_of_row):
    """(기구 그룹, 카메라)마다 '사람 없는 배경판'을 Train 이미지로만 만듭니다.
    사람·기구 영역을 비운 뒤 여러 장의 중앙값을 쓰면 사람이 지워진 배경이 남습니다.
    그래도 비는 곳(항상 사람이 있던 곳)은 배경판 평균색으로 채웁니다.
    ※ 그룹 정보는 배경판을 정리하는 데만 쓰고, P5 학습에서는 정답과 무관하게 무작위로 뽑습니다."""
    pd_ = plate_dir()
    pd_.mkdir(parents=True, exist_ok=True)
    df = train_df.assign(_g=groups_of_row)
    rows = []
    for (g, cam), sub in tqdm(df.groupby(["_g", "camera"]), desc="배경판"):
        sub = sub.sample(min(CFG.plate_n, len(sub)), random_state=CFG.seed)
        stack = []
        for iid, p in zip(sub["image_id"], sub["abs_path"]):
            img = load_rgb(p).astype(np.float32)
            _, _, _, fgd = fg_layers(read_mask(iid), CFG.fg_dilate)
            img[fgd] = np.nan
            stack.append(img)
        with warnings.catch_warnings():                 # 모든 이미지에서 비어 있는 픽셀 경고는 무시 (아래에서 채움)
            warnings.simplefilter("ignore", RuntimeWarning)
            plate = np.nanmedian(np.stack(stack), axis=0)
        hole = np.isnan(plate).any(2)
        fill = np.nanmean(plate.reshape(-1, 3), axis=0)
        plate[hole] = fill
        plate = np.clip(plate, 0, 255).astype(np.uint8)
        fname = f"plate_{GROUP_CODE.get(g, g)}_{cam}.png"
        Image.fromarray(plate).save(pd_ / fname)
        rows.append({"group": g, "camera": cam, "file": fname, "n_images": len(sub), "hole_ratio": float(hole.mean())})
    info = pd.DataFrame(rows)
    info.to_csv(pd_ / "plates.csv", index=False, encoding="utf-8-sig")
    return info


GROUP_CODE = {"맨몸 운동": "bodyweight", "바벨/덤벨": "freeweight", "기구": "machine"}


def load_plates():
    """배경판 {(그룹, 카메라): 이미지}."""
    p = plate_dir() / "plates.csv"
    if not p.exists():
        raise FileNotFoundError("배경판이 없습니다. 02 노트북의 배경판 만들기를 먼저 실행하세요.")
    info = pd.read_csv(p, encoding="utf-8-sig")
    return {(r.group, r.camera): np.asarray(Image.open(plate_dir() / r.file).convert("RGB")) for r in info.itertuples()}


def load_plates_list():
    return list(load_plates().values())


DIAG_VARIANTS = {
    "original": "원본",
    "bg_only": "배경만 (사람·기구 지움)",
    "fg_only": "사람·기구만 (배경 지움)",
    "silhouette": "실루엣만 (모양만 남김)",
    "bg_swap": "배경 교체 (다른 그룹 배경판)",
}


def make_variant(img, lab, kind, plate=None):
    """진단용 변형 이미지 (원본 해상도). 이후 모델의 평가 전처리를 그대로 적용합니다."""
    person, equip, fg, fgd = fg_layers(lab, CFG.fg_dilate)
    if kind == "original":
        return img
    out = img.copy()
    if kind == "bg_only":
        out[fgd] = FILL_RGB
    elif kind == "fg_only":
        out[~fgd] = FILL_RGB
    elif kind == "silhouette":
        out[:] = FILL_RGB
        out[fg] = 255
    elif kind == "bg_swap":
        out = plate.copy()
        out[fgd] = img[fgd]
    else:
        raise ValueError(kind)
    return out


class VariantDataset(Dataset):
    """진단용: 변형 이미지 → 모델의 평가 전처리 → 패딩 → 텐서."""

    def __init__(self, df, kind, prep, size, plate_key=None, plates=None):
        self.paths, self.ids = df["abs_path"].tolist(), df["image_id"].tolist()
        self.labels = df["target_id"].to_numpy(dtype=np.int64)
        self.kind, self.prep, self.size = kind, prep, size
        self.plate_key, self.plates = plate_key, plates
        self.mdir = str(mask_dir())
        self.tf = build_tensor_tf(False, "none")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img, lab = load_rgb(self.paths[i]), read_mask(self.ids[i], self.mdir)
        plate = self.plates[self.plate_key[i]] if self.kind == "bg_swap" else None
        v = make_variant(img, lab, self.kind, plate)
        out, _ = apply_prep(v, lab, self.prep, train=False)
        return self.tf(Image.fromarray(resize_pad(out, self.size))), self.labels[i], i


def group_metrics(y, p, groups):
    """정확도·Macro F1 을 전체 / 그룹 / 그룹 안에서."""
    y, p = np.asarray(y), np.asarray(p)
    gt, gp = np.array([groups[i] for i in y]), np.array([groups[i] for i in p])
    ok = gt == gp
    lab_y = np.unique(y)
    return {"정확도": float((y == p).mean()),
            "Macro F1": float(f1_score(y, p, average="macro", labels=lab_y, zero_division=0)),
            "그룹 정확도": float(ok.mean()),
            "그룹 Macro F1": float(f1_score(gt, gp, average="macro", labels=np.unique(gt), zero_division=0)),
            "그룹 내 정확도": float((y == p)[ok].mean()) if ok.any() else np.nan}


def _clip_bootstrap_indices(clip_ids, n_boot, seed):
    """클립 단위 부트스트랩: 클립을 복원 추출해 그 클립의 이미지를 모두 포함.
    같은 클립의 8장은 거의 같은 장면이라, 이미지 단위로 뽑으면 흔들림을 작게 잡기 때문."""
    clip_ids = np.asarray(clip_ids)
    uniq, inv = np.unique(clip_ids, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[k] for k in pick])


def bootstrap_f1(name, n_boot=1000, seed=None):
    """한 모델의 Val Macro F1 이 'Validation 표본 구성'에 따라 얼마나 흔들리는지 (클립 단위 부트스트랩).
    seed 를 바꿔 다시 학습하지 않고, 같은 예측 결과에서 Validation 클립을 다시 뽑아 계산합니다."""
    pr = pd.read_csv(run_dir_of(name) / "val_predictions.csv")
    y, p = pr["target_id"].to_numpy(), pr["pred"].to_numpy()
    K = len(load_class_names())
    # 뽑힌 표본에 없는 클래스는 계산에서 제외 (없는 클래스를 F1=0 으로 세지 않도록)
    vals = np.array([f1_score(y[ix], p[ix], average="macro", labels=np.unique(y[ix]), zero_division=0) for ix in
                     _clip_bootstrap_indices(pr["clip_id"], n_boot, CFG.seed if seed is None else seed)])
    return {"run_name": name, "val_macro_f1": macro_f1(y, p, K), "boot_std": float(vals.std(ddof=1)),
            "ci95_low": float(np.percentile(vals, 2.5)), "ci95_high": float(np.percentile(vals, 97.5))}


def bootstrap_diag(name, n_boot=1000, seed=None):
    """배경 진단 지표(배경 단서 이용도, 끌림률 − 기준)의 흔들림 (클립 단위 부트스트랩)."""
    d = CFG.out_root / "bgcheck" / resolve_run(name)
    dp = pd.read_csv(d / "diag_preds.csv")
    names = load_class_names()
    groups = class_groups(load_metadata(), names)
    gt = dp["group"].to_numpy()
    pg_bg = np.array([groups[i] for i in dp["pred_bg_only"]])
    pg_sw = np.array([groups[i] for i in dp["pred_bg_swap"]])
    pg_or = np.array([groups[i] for i in dp["pred_original"]])
    pl = dp["plate_group"].to_numpy()
    cue, gap = [], []
    for ix in _clip_bootstrap_indices(dp["clip_id"], n_boot, CFG.seed if seed is None else seed):
        major = pd.Series(gt[ix]).value_counts(normalize=True).max()
        acc = (pg_bg[ix] == gt[ix]).mean()
        cue.append(max(0.0, (acc - major) / (1 - major)))
        gap.append((pg_sw[ix] == pl[ix]).mean() - (pg_or[ix] == pl[ix]).mean())
    return {"run_name": name, "bg_cue_std": float(np.std(cue, ddof=1)), "pull_gap_std": float(np.std(gap, ddof=1))}


def mcnemar_p(correct_a, correct_b):
    """같은 이미지에서 두 조건의 정답 여부가 다른 경우만으로 McNemar 정확 검정."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)


class GradCAM:
    """Grad-CAM: 마지막 합성곱 묶음(layer4)의 활성 × 기울기 평균 → 모델이 본 위치."""

    def __init__(self, model):
        self.model = model
        self.act = None
        self.grad = None
        self.h = model.layer4.register_forward_hook(self._hook)

    def _hook(self, m, i, o):
        self.act = o
        o.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)       # 고정된 모델에서도 기울기가 흐르도록
        logits = self.model(x)
        idx = logits.argmax(1)
        logits.gather(1, idx[:, None]).sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return cam.detach().cpu().numpy(), idx.cpu().numpy()

    def close(self):
        self.h.remove()


def gradcam_regions(model, prep, df, size, n_per_class, seed, title, path):
    """Grad-CAM 질량이 어느 영역(사람·기구·원래 배경·지움·패딩)에 있는지 비율로."""
    pick = df.sample(frac=1, random_state=seed).groupby("target_id").head(n_per_class).reset_index(drop=True)
    tf = build_tensor_tf(False, "none")
    gc = GradCAM(model)
    rows, examples = [], []
    for s in range(0, len(pick), 16):
        chunk = pick.iloc[s:s + 16]
        xs, regs, ims = [], [], []
        for _, r in chunk.iterrows():
            img, lab = load_rgb(r["abs_path"]), read_mask(r["image_id"])
            out, reg = apply_prep(img, lab, prep, train=False)
            canvas, rcan = resize_pad(out, size, reg)
            xs.append(tf(Image.fromarray(canvas)))
            regs.append(rcan)
            ims.append(canvas)
        cams, _ = gc(torch.stack(xs).to(DEVICE))
        for cam, rcan, im, (_, r) in zip(cams, regs, ims, chunk.iterrows()):
            tot = cam.sum() + 1e-8
            row = {"image_id": r["image_id"], "target_id": r["target_id"]}
            for code, nm in REGION_NAMES.items():
                row[f"CAM:{nm}"] = float(cam[rcan == code].sum() / tot)
                row[f"넓이:{nm}"] = float((rcan == code).mean())
            rows.append(row)
            if len(examples) < 8:
                examples.append((im, cam))
    gc.close()
    res = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (im, cam) in zip(axes.ravel(), examples):
        ax.imshow(im)
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.axis("off")
    fig.suptitle(f"Grad-CAM 예시 — {title}")
    save_fig(fig, path)
    return res


def run_bg_diagnosis(run_name, val_df, groups, plates, tag=None):
    """배경 의존도 진단 (재학습 없이 Validation 이미지를 바꿔 넣어 예측 변화 확인).

    - 사람이 검출된 Validation 이미지만 사용 (변형에 마스크가 필요)
    - 각 변형 이미지에 '그 모델의 평가 전처리'를 그대로 적용 → 파이프라인 전체 기준 진단
    반환: 요약 사전 (배경 단서 이용도 등)
    """
    real = resolve_run(run_name)                     # 같은 모델이면 진단 결과를 다시 계산하지 않음
    model_hash = get_summary(real).get("cfg_hash")   # 어떤 학습 결과에 대한 진단인지
    d = out_dir("bgcheck", real)
    if all((d / f).exists() for f in ["summary.json", "variant_table.csv", "diag_preds.csv"]) and not CFG.rerun:
        old = load_json(d / "summary.json")
        if old.get("model_cfg_hash") == model_hash and old.get("det_hash") == det_hash():
            print(f"[재사용] {real} 의 진단 결과를 불러옵니다.")
            tbl = pd.read_csv(d / "variant_table.csv")
            print(tbl.round(3).to_string(index=False))
            return {**old, "run_name": run_name}, tbl
        print(f"[다시 계산] {real} 의 모델 또는 마스크가 진단 이후 바뀌었습니다.")
    model, cfg = load_run_model(run_name)
    prep, size = cfg["eval_prep"], cfg["img_size"]
    use_amp = DEVICE.type == "cuda" and CFG.amp
    names = load_class_names()
    K = len(names)
    info = load_mask_info()
    df = val_df.merge(info[["image_id", "status"]], on="image_id", how="left")
    df = df[df["status"] == "ok"].reset_index(drop=True)
    y = df["target_id"].to_numpy()
    gt = np.array([groups[i] for i in y])

    # 배경 교체: 같은 카메라의 '다른 그룹' 배경판 중 하나를 무작위(고정 seed)로
    rng = np.random.default_rng(CFG.seed)
    plate_key = []
    for g, cam in zip(gt, df["camera"]):
        cands = [k for k in plates if k[1] == cam and k[0] != g] or [k for k in plates if k[0] != g]
        plate_key.append(cands[rng.integers(len(cands))])
    plate_group = np.array([k[0] for k in plate_key])

    preds, rows = {}, []
    for kind, kname in DIAG_VARIANTS.items():
        ds = VariantDataset(df, kind, prep, size, plate_key, plates)
        out = evaluate(model, make_loader(ds, 64, False, CFG.seed), use_amp, K)
        preds[kind] = out["preds"]
        rows.append({"변형": kname, "이미지 수": len(df), **group_metrics(y, out["preds"], groups),
                     "평균 확신도": float(out["probs"].max(1).mean())})
    tbl = pd.DataFrame(rows)
    corr0 = preds["original"] == y
    tbl["원본 대비 McNemar p"] = [np.nan] + [mcnemar_p(corr0, preds[k] == y) for k in list(DIAG_VARIANTS)[1:]]

    # 우연 수준: 가장 많은 그룹을 늘 찍는 경우의 그룹 정확도
    g_major = pd.Series(gt).value_counts(normalize=True).max()
    pg_bg = np.array([groups[i] for i in preds["bg_only"]])
    pg_sw = np.array([groups[i] for i in preds["bg_swap"]])
    pg_or = np.array([groups[i] for i in preds["original"]])
    bg_group_acc = float((pg_bg == gt).mean())
    pull_sw, pull_or = pg_sw == plate_group, pg_or == plate_group
    summary = {
        "run_name": run_name, "prep": cfg["prep"], "eval_prep": prep, "strategy": cfg["strategy"], "n": len(df),
        "model_cfg_hash": model_hash, "det_hash": det_hash(),
        "orig_f1": tbl.loc[0, "Macro F1"], "orig_group_acc": tbl.loc[0, "그룹 정확도"],
        "group_major_rate": float(g_major),
        "bg_only_group_acc": bg_group_acc,
        # 배경 단서 이용도: 배경만으로 그룹을 '우연 이상' 맞힌 정도 (0 = 우연 수준, 1 = 완벽)
        "bg_cue_score": float(max(0.0, (bg_group_acc - g_major) / (1 - g_major))),
        # 이항 검정: 배경만 남긴 이미지의 그룹 정답 수가 '최다 그룹 비율'보다 유의하게 많은가
        "bg_only_binom_p": float(binomtest(int((pg_bg == gt).sum()), len(gt), g_major, alternative="greater").pvalue),
        "fg_only_f1": tbl.loc[2, "Macro F1"], "silhouette_group_acc": tbl.loc[3, "그룹 정확도"],
        "swap_f1": tbl.loc[4, "Macro F1"], "swap_group_acc": tbl.loc[4, "그룹 정확도"],
        # 배경 교체 끌림률: 예측 그룹이 '붙인 배경의 그룹'으로 바뀐 비율
        "swap_pull_rate": float(pull_sw.mean()),
        # 비교 기준: 원본 이미지에서도 그 배경판 그룹으로 예측한 비율 (배경과 무관한 오류)
        "swap_pull_base": float(pull_or.mean()),
        "swap_pull_mcnemar_p": mcnemar_p(pull_sw, pull_or),
        "swap_f1_drop": tbl.loc[0, "Macro F1"] - tbl.loc[4, "Macro F1"],
    }
    # Grad-CAM 영역 비율 (원본 입력 기준)
    cam = gradcam_regions(model, prep, df, size, CFG.cam_n, CFG.seed, f"{run_name} ({prep})", d / "gradcam_examples.png")
    cam.to_csv(d / "gradcam_regions.csv", index=False, encoding="utf-8-sig")
    cm = cam.filter(like="CAM:").mean()
    summary.update({"cam_person_equip": float(cm["CAM:사람"] + cm["CAM:기구"]),
                    "cam_orig_bg": float(cm["CAM:원래 배경"]), "cam_fill": float(cm["CAM:지움/교체 영역"]),
                    "cam_pad": float(cm["CAM:패딩"])})

    tbl.to_csv(d / "variant_table.csv", index=False, encoding="utf-8-sig")
    save_json(summary, d / "summary.json")
    # 이미지별 예측 (부트스트랩으로 진단 지표의 흔들림을 계산할 때 사용)
    pd.DataFrame({"image_id": df["image_id"], "clip_id": df["clip_id"], "target_id": y, "group": gt,
                  "plate_group": plate_group, **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
        d / "diag_preds.csv", index=False, encoding="utf-8-sig")
    _plot_variant_examples(df, plates, plate_key, prep, size, d / "variant_examples.png")
    print(tbl.round(3).to_string(index=False))
    print(f"\n  가장 많은 그룹 비율(우연 기준) {g_major:.3f} | 배경만 그룹 정확도 {bg_group_acc:.3f} "
          f"→ 배경 단서 이용도 {summary['bg_cue_score']:.3f}")
    print(f"  배경 교체 끌림률 {summary['swap_pull_rate']:.3f} (원본 기준 {summary['swap_pull_base']:.3f}) "
          f"| 교체 후 F1 하락 {summary['swap_f1_drop']:.3f}")
    print(f"  Grad-CAM 비율: 사람+기구 {summary['cam_person_equip']:.3f}, 원래 배경 {summary['cam_orig_bg']:.3f}, "
          f"지움/교체 {summary['cam_fill']:.3f}, 패딩 {summary['cam_pad']:.3f}")
    del model
    return summary, tbl


def _plot_variant_examples(df, plates, plate_key, prep, size, path, n=3):
    pick = df.groupby("target_id").head(1).sample(n, random_state=CFG.seed)
    fig, axes = plt.subplots(n, len(DIAG_VARIANTS), figsize=(2.8 * len(DIAG_VARIANTS), 2.9 * n))
    axes = np.array(axes).reshape(n, len(DIAG_VARIANTS))
    for r, (i, row) in enumerate(pick.iterrows()):
        img, lab = load_rgb(row["abs_path"]), read_mask(row["image_id"])
        for c, kind in enumerate(DIAG_VARIANTS):
            v = make_variant(img, lab, kind, plates[plate_key[i]] if kind == "bg_swap" else None)
            out, _ = apply_prep(v, lab, prep, train=False)
            axes[r, c].imshow(resize_pad(out, size))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(DIAG_VARIANTS[kind], fontsize=8)
    fig.suptitle(f"진단 변형 예시 (모델 입력 그대로, 평가 전처리 {prep})")
    save_fig(fig, path)


SHAPE_SETS = {
    "P2 크롭 모양 (사람 박스)": ["p_w", "p_h", "p_aspect", "p_x", "p_y"],
    "P4 크롭 모양 (사람+기구 박스, 기구 검출)": ["fg_w", "fg_h", "fg_aspect", "fg_area", "equip_found", "equip_area"],
}


def shape_probe(train_df, val_df, groups):
    """형태 지름길 점검 (데이터 수준): 크롭 모양·크기·기구 검출 여부만으로 그룹을 맞힐 수 있나.
    높게 나오면 '추출 규칙이 만든 모양'이 정답 힌트가 될 수 있다는 뜻 (라벨 누출과는 구분)."""
    info = load_mask_info()
    tr = train_df.merge(info, on="image_id").query("status == 'ok'")
    va = val_df.merge(info, on="image_id").query("status == 'ok'")
    gtr = np.array([groups[i] for i in tr["target_id"]])
    gva = np.array([groups[i] for i in va["target_id"]])
    major = pd.Series(gva).value_counts(normalize=True).max()
    rows = []
    for nm, cols in SHAPE_SETS.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        clf.fit(tr[cols].astype(float).to_numpy(), gtr)
        p = clf.predict(va[cols].astype(float).to_numpy())
        rows.append({"형태 정보": nm, "그룹 정확도(형태만)": float((p == gva).mean()),
                     "가장 많은 그룹 비율": float(major),
                     "그룹 Macro F1(형태만)": float(f1_score(gva, p, average="macro", zero_division=0))})
    return pd.DataFrame(rows)


def decide_prep(table, noise_f1, noise_bg, base="P0"):
    """미리 정한 규칙으로 전처리 선택.
    1) 성능 조건: Val Macro F1 이 기준(P0)보다 '2 × 노이즈' 이상 떨어지지 않을 것
    2) 그중 배경 단서 이용도(bg_cue_score)가 가장 낮은 후보
    3) 1위와 차이가 '2 × 배경 지표 노이즈' 이내인 후보가 여럿이면 → F1 높은 순 → 추론 때 검출기 불필요한 순
    """
    t = table.copy()
    f1_base = float(t.loc[t["prep"] == base, "val_macro_f1"].iloc[0])
    t["F1 조건 통과"] = t["val_macro_f1"] >= f1_base - 2 * noise_f1
    ok = t[t["F1 조건 통과"]]
    best_bg = ok["bg_cue_score"].min()
    tie = ok[ok["bg_cue_score"] <= best_bg + 2 * noise_bg].copy()
    tie["_det"] = tie["prep"].isin(DETECTOR_AT_INFERENCE)
    tie = tie.sort_values(["val_macro_f1", "_det"], ascending=[False, True])
    chosen = tie.iloc[0]["prep"]
    reasons = [f"기준 {base} Val Macro F1 = {f1_base:.4f}, F1 노이즈(Validation 부트스트랩 표준편차) = {noise_f1:.4f} "
               f"→ F1 ≥ {f1_base - 2 * noise_f1:.4f} 인 후보: {', '.join(ok['prep'])}",
               f"그중 배경 단서 이용도 최저 = {best_bg:.3f}, 배경 지표 노이즈 = {noise_bg:.3f} "
               f"→ 동률 범위(≤ {best_bg + 2 * noise_bg:.3f}) 후보: {', '.join(tie['prep'])}",
               f"동률 후보 중 F1 이 높고 추론 비용이 낮은 순 → 선택: {chosen} ({PREP_DESC[chosen]})"]
    return chosen, t, reasons


# =============================================================================
# 8. 튜닝 · 개선 실험 제안 규칙
# =============================================================================
def suggest_tuning(name, max_n=2):
    """학습 곡선 진단 → 바꿀 하이퍼파라미터와 이유 (한 번에 하나씩)."""
    d = curve_diagnosis(name)
    s = get_summary(name)
    pat = load_json(run_dir_of(name) / "config.json")["patience"]
    out = []
    if d["gap_f1"] >= 0.15:
        out.append(({"optimizer": "adamw", "weight_decay": 1e-4},
                    f"과적합: best epoch 의 Train F1 {d['train_f1_at_best']:.3f} − Val F1 {d['val_f1']:.3f} "
                    f"= {d['gap_f1']:.3f} ≥ 0.15 → 가중치 감쇠(weight decay 1e-4, AdamW)로 규제"))
    if d["still_improving"]:
        ov = {"epochs": int(s["epochs_max"]) + 20}
        if pat is not None:                          # Early Stopping 을 쓰는 경우에만 patience 도 늘림
            ov["patience"] = int(pat) + 3
        out.append((ov, f"학습 부족: best epoch {d['best_epoch']} 가 최대 {d['epochs_max']} 에 닿음 → Epoch 늘림"))
    if d["early_peak"]:
        out.append(({"lr": float(s["lr"]) * 0.3},
                    f"초반 정점: best epoch {d['best_epoch']} ≤ 3 이후 개선 없음 (Val loss 상승 {d['val_loss_rise']:.3f}) "
                    f"→ 학습률을 {float(s['lr']):.0e} → {float(s['lr']) * 0.3:.0e} 로 낮춤"))
    if not out:
        out.append(({"scheduler": "cosine"},
                    "뚜렷한 과적합·학습 부족 신호 없음 → 학습 후반 미세 조정을 위해 Cosine 학습률 감소 적용"))
    return out[:max_n], d


IMPROVE_OPTIONS = {
    "class_weight": ({"class_weight": True}, "Recall 이 낮은 클래스가 데이터가 적은 클래스 → 역빈도 클래스 가중치"),
    "img288": ({"img_size": 288}, "비슷한 운동 사이 혼동(①)이 많음 → 입력 해상도를 높여 자세 세부 정보 보존"),
    "color_aug": ({"aug": "flip_affine_color"}, "카메라(조명·시점)별 성능 차이가 큼 → 약한 밝기·대비 증강"),
    "partial_wider": ({"partial_layers": ["layer3", "layer4"]}, "그룹 내 혼동이 많고 Partial FT 의 학습 범위가 좁음 → layer3 까지 학습"),
}


def suggest_improvement(name, train_df):
    """오류 분석 신호로 개선 방법 하나를 고릅니다 (관찰 → 가설). 노트북에서 직접 바꿀 수 있음."""
    rd = run_dir_of(name)
    rep = pd.read_csv(rd / "val_class_report.csv")
    pred = pd.read_csv(rd / "val_predictions.csv")
    cnt = train_df["target_id"].value_counts()
    low = rep.nsmallest(3, "recall")
    low_ids = [load_class_names().index(c) for c in low["class"]]
    minority = set(cnt.nsmallest(4).index)
    wrong = pred[~pred["correct"]]
    sim_share = (wrong["error_type"] == "similar").mean() if len(wrong) else 0
    cam = pd.read_csv(rd / "val_by_camera.csv")
    cam_spread = cam["macro_f1"].max() - cam["macro_f1"].min()
    signals = {"최저 Recall 3개 클래스": ", ".join(low["class"]),
               "그중 Train 소수 클래스 수": sum(i in minority for i in low_ids),
               "오류 중 비슷한 운동 혼동(①) 비율": round(float(sim_share), 3),
               "카메라별 Macro F1 차이(최대−최소)": round(float(cam_spread), 3)}
    if signals["그중 Train 소수 클래스 수"] >= 2:
        key = "class_weight"
    elif sim_share >= 0.4:
        key = "img288"
    elif cam_spread >= 0.10:
        key = "color_aug"
    else:
        key = "partial_wider"
    return key, signals


# =============================================================================
# 9. VLM(OpenAI) 분석
# =============================================================================
VLM_PROMPT = """당신은 피트니스 운동 이미지 분류 모델의 오류를 분석하는 보조 분석가입니다.
첫 번째 이미지는 원본, 두 번째 이미지는 분류 모델이 실제로 입력받은 이미지(전처리 후)입니다.
- 실제 운동(정답): {true}
- 모델 예측: {pred} (확신도 {conf:.2f})
- 예측 결과: {result}
아래 항목을 한국어로, 이미지에서 실제로 보이는 것만 근거로 답하세요. 보이지 않거나 판단하기 어려우면 '판단 어려움'이라고 쓰세요.
JSON 객체 하나로만 답하세요. 키:
"visible_features": 사람 자세·기구·신체 가림·사람 크기 등 관찰되는 주요 시각적 특징,
"distinguishing_features": 정답 운동과 예측 운동을 구분하는 데 필요한 특징이 이 이미지에서 보이는지,
"possible_error_factors": 오분류에 영향을 줬을 가능성이 있는 이미지 특성 (배경, 밝기, 촬영 각도, 동작 시점, 가림, 전처리 영향 등),
"things_to_check": 추가로 확인하면 좋을 사항,
"uncertain": 이 이미지만으로 판단하기 어려운 점"""


def _b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def vlm_ready():
    """OpenAI 키·라이브러리 확인."""
    if not os.environ.get("OPENAI_API_KEY"):
        return False, "환경변수 OPENAI_API_KEY 가 없습니다."
    try:
        import openai  # noqa: F401
    except ImportError:
        return False, "openai 라이브러리가 없습니다 (pip install openai)."
    return True, "ok"


def vlm_analyze(rows, prep, size, model_name, cache_path):
    """선정한 이미지들을 VLM 에 보내 분석 결과를 받습니다. 결과는 캐시(jsonl)에 저장해 다시 보내지 않음."""
    from openai import OpenAI
    client = OpenAI()
    cache_path = Path(cache_path)
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["image_id"], r["vlm_model"])] = r
    out = []
    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="VLM"):
        key = (r["image_id"], model_name)
        if key in done:
            out.append(done[key])
            continue
        img = load_rgb(r["abs_path"])
        lab = read_mask(r["image_id"]) if prep in MASK_PREPS else None
        inp, _ = apply_prep(img, lab, eval_prep(prep), train=False)
        text = VLM_PROMPT.format(true=r["true_name"], pred=r["pred_name"], conf=r["confidence"],
                                 result="정답" if r["correct"] else "오분류")
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": _b64(img)}},
            {"type": "image_url", "image_url": {"url": _b64(resize_pad(inp, size))}}]}]
        try:
            resp = client.chat.completions.create(model=model_name, messages=msgs,
                                                  response_format={"type": "json_object"})
            content = resp.choices[0].message.content
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = {"raw": content}
        except Exception as e:
            parsed = {"error": str(e)}
        rec = {"image_id": r["image_id"], "vlm_model": model_name, "true_name": r["true_name"],
               "pred_name": r["pred_name"], "correct": bool(r["correct"]), "confidence": float(r["confidence"]),
               "selection_reason": r.get("selection_reason", ""), **parsed}
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
        out.append(rec)
    return pd.DataFrame(out)
