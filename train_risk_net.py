# -*- coding: utf-8 -*-
"""train_risk_net.py — 反向传播训练风险参数 (Nexar FULL)
输入: nexar_feat/<split>/<id>.npz (每视频一行一目标-帧样本的 14 维特征) + manifest.json
可学习参数 (全部可解释, 训练后导出 risk_params.json):
  W_reg[6x8]  画面区域风险权重网格(自身参考系)
  w_cls[4]    类别权重 (pedestrian/cyclist/vehicle/unknown)
  w_time[3]   时间加权 (过去/当前/未来 时点区域风险)
  w_vln, w_accel, w_prox, w_center, b0
目标: 每视频聚合风险 logit (logsumexp 软最大池化) -> BCE 监督视频级异常标签(target)。
指标: 视频级 ROC AUC (保留集/测试集)。
"""
import os, sys, json, time, argparse, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "py_deps"))
sys.path.insert(0, "F:/Python_UserBase/site-packages")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIR = os.path.join(HERE, "nexar_feat")
MANIFEST = os.path.join(FEAT_DIR, "manifest.json")
OUT_PARAMS = os.path.join(HERE, "risk_params.json")
OUT_CURVE = os.path.join(HERE, "risk_train_curve.json")
OUT_REPORT = os.path.join(HERE, "risk_train_report.json")
R, C = 6, 8
NCLS = 4
PAST_DT, FUT_DT = 0.5, 1.0
EPOCHS = 25
LR = 0.05
L2 = 1e-3
TAU = 1.0


class RiskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_reg = nn.Parameter(torch.zeros(R, C))
        self.w_cls = nn.Parameter(torch.zeros(NCLS))
        self.w_time = nn.Parameter(torch.tensor([0.3, 0.5, 0.2]))
        self.w_vln = nn.Parameter(torch.tensor(0.5))
        self.w_accel = nn.Parameter(torch.tensor(0.2))
        self.w_prox = nn.Parameter(torch.tensor(0.3))
        self.w_center = nn.Parameter(torch.tensor(-0.2))
        self.b0 = nn.Parameter(torch.tensor(0.0))

    def forward(self, f):
        r0 = f[:, 0].long(); c0 = f[:, 1].long()
        r1 = f[:, 2].long(); c1 = f[:, 3].long()
        r2 = f[:, 4].long(); c2 = f[:, 5].long()
        ln = f[:, 6]; vln = f[:, 7]; aln = f[:, 8]
        xc = f[:, 9]; yb = f[:, 10]
        cl = f[:, 13].long().clamp(0, NCLS - 1)
        zp = self.W_reg[r1, c1]; zc = self.W_reg[r0, c0]; zf = self.W_reg[r2, c2]
        zone = self.w_time[0] * zp + self.w_time[1] * zc + self.w_time[2] * zf
        cls_w = self.w_cls[cl]
        vln_n = torch.clamp(vln * 2.0, -4.0, 4.0)
        aln_n = torch.clamp(aln * 1.5, -6.0, 6.0)
        area_frac = torch.exp(ln)
        prox = torch.clamp((yb - 0.25) / 0.65, 0.0, 1.0) * torch.clamp((area_frac - 0.001) / 0.08, 0.0, 1.0)
        center = (xc - 0.5).abs() * 2.0
        logit = self.b0 + zone + cls_w + self.w_vln * vln_n + self.w_accel * aln_n + self.w_prox * prox + self.w_center * center
        return logit


def video_logit(net, arr):
    if arr.shape[0] == 0:
        return torch.tensor(-10.0)
    lg = net.forward(torch.from_numpy(arr))
    return TAU * torch.logsumexp(lg / TAU, dim=0)


def roc_auc(y_true, y_score):
    y_true = [int(y) for y in y_true]; y_score = [float(s) for s in y_score]
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    combined = sorted([(float(s), int(y)) for s, y in zip(y_score, y_true)], key=lambda t: (t[0], t[1]))
    ranks = {}
    i = 0
    n = len(combined)
    while i < n:
        j = i
        while j + 1 < n and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[id(combined[k])] = avg
        i = j + 1
    rank_pos = [ranks[id(c)] for c in combined if c[1] == 1]
    np_ = len(pos)
    if np_ == 0:
        return None
    return (sum(rank_pos) - np_ * (np_ + 1) / 2.0) / (np_ * max(1, len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()
    meta = json.load(open(MANIFEST, encoding="utf-8"))

    def load_split(sp):
        data = []
        for key, m in meta.items():
            if m.get("split") != sp or not m.get("ok") or m.get("target", -1) < 0 or not m.get("n"):
                continue
            vid = key.split("/", 1)[1]
            path = os.path.join(FEAT_DIR, sp, vid + ".npz")
            if not os.path.exists(path):
                continue
            arr = np.load(path)["arr"]
            data.append((vid, arr, int(m["target"])))
        return data

    train = load_split("train")
    test = load_split("test")
    train.sort(key=lambda x: x[0])
    hv = max(1, int(1 / max(args.holdout, 0.05)))
    val = [t for i, t in enumerate(train) if i % hv == 0]
    tr = [t for i, t in enumerate(train) if i % hv != 0]
    print(f"train videos={len(tr)} val videos={len(val)} test videos={len(test)}", flush=True)

    net = RiskNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    curve = []
    for ep in range(1, args.epochs + 1):
        net.train()
        tot = 0.0; nb = 0
        perm = np.random.permutation(len(tr))
        for i in perm:
            vid, arr, y = tr[i]
            yt = torch.tensor(float(y))
            if arr.shape[0] == 0:
                lg = torch.tensor(-10.0)
            else:
                lg = video_logit(net, arr)
            loss = F.binary_cross_entropy_with_logits(lg, yt) + L2 * (net.W_reg.pow(2).sum() + net.w_cls.pow(2).sum() + net.w_time.pow(2).sum() + net.b0.pow(2))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        net.eval()
        with torch.no_grad():
            def scores(data):
                ys, ss = [], []
                for vid, arr, y in data:
                    ys.append(y)
                    ss.append(float(video_logit(net, arr)))
                return ys, ss
            ys, ss = scores(val)
            va = roc_auc(ys, ss)
            ta = roc_auc(*scores(test)) if test else None
        curve.append({"epoch": ep, "loss": round(tot / max(1, nb), 4), "val_auc": va, "test_auc": ta})
        if ep % 5 == 0 or ep == args.epochs:
            print(f"ep {ep} loss={curve[-1]['loss']:.4f} val_auc={va} test_auc={ta}", flush=True)
    json.dump(curve, open(OUT_CURVE, "w", encoding="utf-8"), ensure_ascii=False)

    best = max(curve, key=lambda c: c.get("val_auc") or 0.0)
    with torch.no_grad():
        W = net.W_reg.detach().numpy()
        wc = net.w_cls.detach().numpy().tolist()
        wt = net.w_time.detach().numpy().tolist()
        ys, ss = scores(val)
        val_auc_f = roc_auc(ys, ss)
        tes_auc_f = roc_auc(*scores(test)) if test else None
        params = {
            "version": 2, "grid": [R, C], "past_dt": PAST_DT, "fut_dt": FUT_DT,
            "W_reg": [[round(float(v), 4) for v in row] for row in W],
            "w_cls": [round(float(v), 4) for v in wc],
            "w_time": [round(float(v), 4) for v in wt],
            "w_vln": round(float(net.w_vln), 4),
            "w_accel": round(float(net.w_accel), 4),
            "w_prox": round(float(net.w_prox), 4),
            "w_center": round(float(net.w_center), 4),
            "b0": round(float(net.b0), 4),
            "train_videos": len(tr), "val_videos": len(val),
            "test_videos": len(test), "val_auc": val_auc_f, "test_auc": tes_auc_f,
            "epochs": len(curve), "best_epoch": best["epoch"],
        }
    json.dump(params, open(OUT_PARAMS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"params": params, "curve": curve}, open(OUT_REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    lines = ["# 学习型风险参数确认报告 (Nexar FULL 反向传播训练)"]
    lines.append("")
    lines.append(f"- 训练视频数: {len(tr)}  保留集: {len(val)}  测试集: {len(test)}")
    lines.append(f"- 最优 epoch: {params['best_epoch']}  val_auc={params['val_auc']}  test_auc={params['test_auc']}")
    lines.append("")
    lines.append("## 区域风险权重 W_reg (行=yb 自下而上, 第0行=画面最下方, 第5行=最上方)")
    lines.append("~~~")
    for row in reversed(W):
        lines.append("  " + " ".join(f"{v:+.2f}" for v in row))
    lines.append("~~~")
    lines.append("")
    lines.append("## 类别权重 w_cls [pedestrian, cyclist, vehicle, unknown]")
    lines.append(f"- {params['w_cls']}")
    lines.append("")
    lines.append("## 时间加权 w_time [过去, 当前, 未来]")
    lines.append(f"- {params['w_time']}")
    lines.append("")
    lines.append("## 运动参数")
    lines.append(f"- w_vln(接近速度)={params['w_vln']}  w_accel(加速度)={params['w_accel']}")
    lines.append(f"- w_prox(近距离)={params['w_prox']}  w_center(车道居中)={params['w_center']}  b0={params['b0']}")
    rep = "\n".join(lines)
    open(os.path.join(HERE, "risk_params_report.md"), "w", encoding="utf-8").write(rep)
    print("TRAIN_DONE", flush=True)
    print(rep, flush=True)


if __name__ == "__main__":
    main()
