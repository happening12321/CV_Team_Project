"""피트니스 운동 종류 분류 : 04 학습 노트북과 05 분석 노트북이 함께 쓰는 공통 코드.

전처리, Dataset, 모델 구조가 노트북마다 달라지지 않도록 한곳에 둡니다.
이 파일을 고친 뒤에는 노트북 커널을 재시작해야 반영됩니다 (autoreload를 켰다면 자동 반영).
"""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

# 전처리 (03 전처리 노트북에서 정한 값) -------------------------------------------
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet 평균·표준편차
NUM_CLASSES = 12

train_tf = transforms.Compose([                              # Train : 가운데 자르기 + 좌우 반전
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([                               # Validation·Test : 무작위 변환 없음
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])

# 학습 방식 : (사전학습 가중치, 학습할 층, 학습률) ----------------------------------
SETTINGS = {
    "scratch": (None, "all", 1e-3),
    "feature": (ResNet18_Weights.DEFAULT, ("fc",), 1e-3),
    "partial": (ResNet18_Weights.DEFAULT, ("layer4", "fc"), 1e-4),
    "full":    (ResNet18_Weights.DEFAULT, "all", 1e-4),
}


class FitnessDataset(Dataset):
    """메타데이터의 한 행에서 image_path로 사진을 열어 (사진, target_id)를 돌려줍니다."""

    def __init__(self, df, root, transform):
        self.root = Path(root)
        self.paths = df["image_path"].tolist()
        self.labels = df["target_id"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def set_seed(seed):
    """가중치 시작값, 배치 순서, 증강의 무작위를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_model(mode, device, weights="default"):
    """학습 방식에 맞게 ResNet18을 만듭니다.

    weights="default"면 SETTINGS의 사전학습 가중치를 쓰고,
    None이면 가중치 없이 만듭니다 (05에서 저장한 .pt를 불러올 때는 None이면 충분).
    """
    w, train_layers, _ = SETTINGS[mode]
    model = resnet18(weights=w if weights == "default" else weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    for name, p in model.named_parameters():
        p.requires_grad = train_layers == "all" or name.startswith(train_layers)
    return model.to(device)


def set_train_mode(model):
    """학습 모드로 바꾸되, 학습하지 않는 층의 BatchNorm은 통계가 바뀌지 않게 eval로 둡니다."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
            m.eval()


def evaluate(model, loader, device):
    """평균 손실, 매크로 F1, 정확도, 예측, 정답을 돌려줍니다."""
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    with torch.no_grad():
        for x, t in loader:
            out = model(x.to(device))
            total_loss += nn.functional.cross_entropy(out, t.to(device), reduction="sum").item()
            preds.append(out.argmax(1).cpu())
            labels.append(t)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return (total_loss / len(labels), f1_score(labels, preds, average="macro"),
            (preds == labels).mean(), preds, labels)