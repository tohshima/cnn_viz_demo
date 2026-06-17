"""
CNN 文字認識・層可視化デモ
============================
手書き風の数字 (0-9) を CNN で学習しながら、各層が何を学習しているかを
matplotlib 上でリアルタイムに可視化するインタラクティブデモ。

可視化する内容:
  - 入力画像 (バッチからサンプル)
  - Conv1 の学習済みフィルタ (重み)
  - Conv1 / Conv2 の特徴マップ (feature map)
  - 学習曲線 (loss / accuracy)
  - 予測結果の棒グラフ

依存: torch, numpy, matplotlib のみ (torchvision 不要)
データは matplotlib のフォントレンダリングで生成する。

操作:
  - 自動で学習が進み、図が更新される
  - スライダーで「表示するテストサンプル」を切り替え
  - ボタンで一時停止 / 再開
"""

import copy
import os
import time
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("TkAgg")  # GUI バックエンド。環境に合わせて Qt5Agg / MacOSX 等に変更可
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

# 日本語フォント (macOS)。環境に無い場合は適宜変更してください。
matplotlib.rcParams["font.family"] = [
    "Hiragino Sans", "YuGothic", "Arial Unicode MS", "DejaVu Sans"
]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = 28          # 画像サイズ (28x28)
N_CLASSES = 10    # 数字 0-9
# Apple Silicon の GPU (MPS) があれば使う
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"デバイス: {DEVICE}")

torch.manual_seed(0)
np.random.seed(0)


# ----------------------------------------------------------------------------
# 1. データ: 本物の MNIST (手書き数字) を読み込む
#    torchvision を使わず、単一ファイル mnist.npz を公開ミラーから取得する
# ----------------------------------------------------------------------------
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist():
    """mnist.npz を読み込み (無ければDL)、0-1 正規化した (N,1,28,28) を返す。"""
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base = "."
    path = os.path.join(base, "mnist.npz")
    if not os.path.exists(path):
        print("MNIST をダウンロード中 ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    d = np.load(path)

    def prep(x):
        return torch.from_numpy((x.astype(np.float32) / 255.0)[:, None, :, :])

    Xtr = prep(d["x_train"]); ytr = torch.from_numpy(d["y_train"].astype(np.int64))
    Xte = prep(d["x_test"]);  yte = torch.from_numpy(d["y_test"].astype(np.int64))
    return Xtr, ytr, Xte, yte


print("MNIST 読み込み中 ...")
# 訓練データ (6万枚) は CPU に置き、バッチごとに DEVICE へ送る
X_train, y_train, X_test_full, y_test_full = load_mnist()

# 閲覧/評価用にテストから固定の部分集合を抽出 (スライダーで扱える枚数に)
N_TEST_VIEW = 500
_sel = np.random.default_rng(0).choice(len(y_test_full), N_TEST_VIEW, replace=False)
X_test = X_test_full[_sel].clone()
y_test = y_test_full[_sel].clone()
print(f"  train={len(y_train)}, test(全)={len(y_test_full)}, 閲覧/評価={len(y_test)}")


# ----------------------------------------------------------------------------
# 2. CNN モデル: Conv -> Pool -> Conv -> Pool -> FC
#    各層の中間出力 (特徴マップ) を返せるようにしておく
# ----------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)    # 8 フィルタ
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)   # 16 フィルタ
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, N_CLASSES)

    def forward(self, x, return_features=False):
        a1 = F.relu(self.conv1(x))      # (B,8,28,28)  低レベル特徴: エッジ等
        p1 = F.max_pool2d(a1, 2)        # (B,8,14,14)
        a2 = F.relu(self.conv2(p1))     # (B,16,14,14) 高レベル特徴: 形状の部品
        p2 = F.max_pool2d(a2, 2)        # (B,16,7,7)
        flat = p2.flatten(1)
        h = F.relu(self.fc1(flat))
        out = self.fc2(h)               # ロジット
        if return_features:
            return out, {"conv1": a1, "pool1": p1, "conv2": a2, "pool2": p2,
                         "fc1": h}
        return out


model = SmallCNN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# 過去の学習状態を再現するための表示専用モデルと、各ステップの重みスナップショット
view_model = SmallCNN().to(DEVICE)
snapshots = []        # 各記録時点の model.state_dict() のコピー
snap_steps = []       # それぞれの学習ステップ番号


def take_snapshot():
    """現在の重みを CPU 上にコピーして履歴に追加する。"""
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    snapshots.append(sd)
    snap_steps.append(state["step"])


def grad_cam(x, target=None, m=None):
    """Conv2 層に対する Grad-CAM ヒートマップ (28x28, 0-1) を返す。
    予測クラスのスコアを Conv2 出力で微分し、勾配の大きい特徴マップを重視する。"""
    m = m if m is not None else model
    m.eval()

    a1 = F.relu(m.conv1(x)); p1 = F.max_pool2d(a1, 2)
    a2 = F.relu(m.conv2(p1))          # ここの勾配を見る (B,16,14,14)
    a2.retain_grad()
    p2 = F.max_pool2d(a2, 2)
    logits = m.fc2(F.relu(m.fc1(p2.flatten(1))))

    if target is None:
        target = int(logits.argmax(1))
    m.zero_grad()
    logits[0, target].backward()

    grads = a2.grad[0]                     # (16,14,14)
    weights = grads.mean(dim=(1, 2))       # 各チャンネルの重要度
    cam = F.relu((weights[:, None, None] * a2[0]).sum(0))   # (14,14)
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    # 入力サイズ 28x28 に最近傍拡大
    cam = np.kron(cam, np.ones((2, 2)))
    return cam


# ----------------------------------------------------------------------------
# 3. 可視化レイアウト
# ----------------------------------------------------------------------------
import matplotlib.patches as mpatches

plt.ion()
fig = plt.figure(figsize=(15, 8.5))
fig.suptitle("CNN 文字認識 — ネットワーク構成と各層の学習過程",
             fontsize=15, fontweight="bold", y=0.985)

# データの流れ (左→右) に沿って 7 列に並べる:
#   入力 → Conv1フィルタ → Conv1特徴 → Conv2特徴 → FC1(64) → 出力 → Grad-CAM
gs = fig.add_gridspec(2, 7, height_ratios=[1, 0.85],
                      hspace=0.42, wspace=0.28,
                      left=0.035, right=0.99, top=0.74, bottom=0.18)

# 1段目: 順伝播のパイプライン
ax_input   = fig.add_subplot(gs[0, 0])   # 入力画像 (データ or 手書き)
ax_filters = fig.add_subplot(gs[0, 1])   # Conv1 フィルタ (重み)
ax_grid1   = fig.add_subplot(gs[0, 2])   # Conv1 特徴マップ 8ch
ax_grid2   = fig.add_subplot(gs[0, 3])   # Conv2 特徴マップ 16ch
ax_fc1     = fig.add_subplot(gs[0, 4])   # FC1 中間層 64 ユニット (8×8)
ax_pred    = fig.add_subplot(gs[0, 5])   # 出力 (予測確率)
ax_fmap2   = fig.add_subplot(gs[0, 6])   # Grad-CAM (判定根拠)

# 2段目: 学習曲線と説明
ax_loss = fig.add_subplot(gs[1, 0:3])
ax_acc  = fig.add_subplot(gs[1, 3:5])
ax_text = fig.add_subplot(gs[1, 5:7])
ax_text.axis("off")

for ax in (ax_input, ax_filters, ax_grid1, ax_grid2, ax_fc1, ax_fmap2):
    ax.set_xticks([]); ax.set_yticks([])

# 入力パネルは描画中に高速更新するため、永続的な画像アーティストを保持
input_im = ax_input.imshow(np.zeros((IMG, IMG)), cmap="gray", vmin=0, vmax=1)

# --- アーキテクチャ図: 図全体に重ねた軸に、各パネルの真上へ箱を描く ---
ax_arch = fig.add_axes([0, 0, 1, 1], zorder=-1)
ax_arch.set_xlim(0, 1); ax_arch.set_ylim(0, 1)
ax_arch.axis("off"); ax_arch.patch.set_alpha(0)


def draw_architecture():
    """各可視化パネルの真上に、対応するネットワーク層の箱と矢印を描画。"""
    ax_arch.clear(); ax_arch.set_xlim(0, 1); ax_arch.set_ylim(0, 1)
    ax_arch.axis("off")
    y0, y1 = 0.80, 0.90
    yc = (y0 + y1) / 2

    # (パネル, ラベル, 色) — 順伝播の流れ
    stages = [
        (ax_input,   "入力\n28×28×1",      "#cfe8ff"),
        (ax_filters, "Conv1\n3×3 ×8",       "#ffe6bf"),
        (ax_grid1,   "ReLU+Pool1\n8×14×14", "#ffe6bf"),
        (ax_grid2,   "Conv2+Pool2\n16×7×7", "#ffd6cc"),
        (ax_fc1,     "FC1+ReLU\n64",        "#e6d9b3"),
        (ax_pred,    "FC2 → 出力\n10 クラス", "#d6f0d6"),
    ]
    centers = []
    for ax, label, color in stages:
        p = ax.get_position()
        cx = (p.x0 + p.x1) / 2
        w = (p.x1 - p.x0) * 0.92
        box = mpatches.FancyBboxPatch(
            (cx - w / 2, y0), w, y1 - y0,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            linewidth=1.3, edgecolor="#444", facecolor=color)
        ax_arch.add_patch(box)
        ax_arch.text(cx, yc, label, ha="center", va="center", fontsize=8.5)
        centers.append((cx, w))

    # 順伝播の矢印 (箱と箱の間)
    for (cx, w), (nx, nw) in zip(centers, centers[1:]):
        ax_arch.annotate("", xy=(nx - nw / 2, yc), xytext=(cx + w / 2, yc),
                         arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333"))

    # Grad-CAM は出力の「解釈」: 出力パネルから破線で結ぶ
    p = ax_fmap2.get_position()
    gx = (p.x0 + p.x1) / 2
    gw = (p.x1 - p.x0) * 0.92
    gbox = mpatches.FancyBboxPatch(
        (gx - gw / 2, y0), gw, y1 - y0,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        linewidth=1.3, edgecolor="#7a5", facecolor="#e8dcff", linestyle="--")
    ax_arch.add_patch(gbox)
    ax_arch.text(gx, yc, "Grad-CAM\n判定根拠", ha="center", va="center", fontsize=8.5)
    out_cx = centers[-1][0]
    ax_arch.annotate("", xy=(gx - gw / 2, yc - 0.012),
                     xytext=(out_cx, y0),
                     arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#7a5",
                                     linestyle="--",
                                     connectionstyle="arc3,rad=-0.3"))

loss_hist, acc_hist, step_hist = [], [], []


def tile(maps, ncols):
    """(C,H,W) のマップ群を 1 枚のタイル画像に並べる。"""
    c, h, w = maps.shape
    nrows = int(np.ceil(c / ncols))
    pad = 1
    canvas = np.zeros((nrows * (h + pad) + pad, ncols * (w + pad) + pad))
    for i in range(c):
        r, cc = divmod(i, ncols)
        y0 = pad + r * (h + pad)
        x0 = pad + cc * (w + pad)
        m = maps[i]
        mn, mx = m.min(), m.max()
        m = (m - mn) / (mx - mn + 1e-8)
        canvas[y0:y0 + h, x0:x0 + w] = m
    return canvas


# 現在表示するテストサンプルの index (スライダーで変更)
#   time        : 表示中のスナップショットの index
#   follow_live : True のとき常に最新の学習状態を追従表示
#   draw_mode   : True のとき入力をマウス手書きキャンバスから取る
#   drawing     : マウスのボタンを押している間 True
state = {"sample": 0, "paused": False, "step": 0,
         "time": 0, "follow_live": True,
         "draw_mode": False, "drawing": False}

# マウス手書き用の 28×28 キャンバス (0-1)
draw_canvas = np.zeros((IMG, IMG), dtype=np.float32)


def current_input():
    """現在の入力画像 (1,1,28,28) と正解ラベル (手書き時は None) を返す。"""
    if state["draw_mode"]:
        x = torch.from_numpy(draw_canvas[None, None]).to(DEVICE)
        return x, None
    i = state["sample"]
    return X_test[i:i + 1].to(DEVICE), int(y_test[i])


def redraw():
    """現在選択中の時点 (ライブ最新 or 過去スナップショット) で各可視化を更新。"""
    # 表示に使うモデルと、その時点の学習ステップ番号を決める
    if state["follow_live"] or not snapshots:
        disp = model
        view_step = state["step"]
    else:
        t = max(0, min(state["time"], len(snapshots) - 1))
        view_model.load_state_dict(snapshots[t])
        disp = view_model
        view_step = snap_steps[t]

    disp.eval()
    x, true = current_input()
    with torch.no_grad():
        logits, feats = disp(x, return_features=True)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())

    # ① 入力画像 (データ or 手書き) — clear せず永続アーティストを更新
    input_im.set_data(x[0, 0].cpu().numpy())
    if state["draw_mode"]:
        ax_input.set_title("① 入力 (手書き✏ / 2回タップで消去)",
                           fontsize=8, color="crimson")
    else:
        ax_input.set_title(f"① 入力 (正解={true})", fontsize=9, color="black")

    # ② Conv1 フィルタ (重み)
    ax_filters.clear(); ax_filters.set_xticks([]); ax_filters.set_yticks([])
    w1 = disp.conv1.weight.detach().cpu().numpy()[:, 0]   # (8,3,3)
    ax_filters.imshow(tile(w1, 4), cmap="RdBu_r")
    ax_filters.set_title("② Conv1 フィルタ\n(学習される重み)", fontsize=9)

    # ③ Conv1 全チャンネルの特徴マップ
    ax_grid1.clear(); ax_grid1.set_xticks([]); ax_grid1.set_yticks([])
    ax_grid1.imshow(tile(feats["conv1"][0].cpu().numpy(), 4), cmap="viridis")
    ax_grid1.set_title("③ Conv1 特徴マップ 8ch\n(低レベル: エッジ・線)", fontsize=9)

    # ④ Conv2 全チャンネルの特徴マップ
    ax_grid2.clear(); ax_grid2.set_xticks([]); ax_grid2.set_yticks([])
    ax_grid2.imshow(tile(feats["conv2"][0].cpu().numpy(), 4), cmap="viridis")
    ax_grid2.set_title("④ Conv2 特徴マップ 16ch\n(高レベル: 形状の部品)", fontsize=9)

    # ⑤ FC1 中間層 64 ユニットの活性 (8×8 に並べて表示)
    ax_fc1.clear(); ax_fc1.set_xticks([]); ax_fc1.set_yticks([])
    h = feats["fc1"][0].cpu().numpy().reshape(8, 8)
    ax_fc1.imshow(h, cmap="magma")
    ax_fc1.set_title("⑤ FC1 中間層 64\n(8×8 に整形表示)", fontsize=9)

    # ⑥ 予測の確率分布
    ax_pred.clear()
    colors = ["tomato" if k == pred else "steelblue" for k in range(N_CLASSES)]
    ax_pred.bar(range(N_CLASSES), probs, color=colors)
    ax_pred.set_xticks(range(N_CLASSES))
    ax_pred.set_ylim(0, 1)
    if true is None:
        ax_pred.set_title(f"⑥ 予測={pred}", fontsize=9)
    else:
        ok = "✓" if pred == true else "✗"
        ax_pred.set_title(f"⑥ 予測={pred} {ok}", fontsize=9)

    # Grad-CAM: 判定根拠のヒートマップを入力に重ねる
    ax_fmap2.clear(); ax_fmap2.set_xticks([]); ax_fmap2.set_yticks([])
    x_cam = x.clone().detach().requires_grad_(True)
    cam = grad_cam(x_cam, target=pred, m=disp)
    ax_fmap2.imshow(x[0, 0].cpu(), cmap="gray")
    ax_fmap2.imshow(cam, cmap="jet", alpha=0.5)
    ax_fmap2.set_title("Grad-CAM\n(判定が見た領域)", fontsize=9)

    # 学習曲線 (縦線で現在の時間位置を示す)
    ax_loss.clear()
    ax_loss.plot(step_hist, loss_hist, color="crimson")
    ax_loss.axvline(view_step, color="0.4", ls="--", lw=1)
    ax_loss.set_title("学習 Loss", fontsize=10)
    ax_loss.set_xlabel("ステップ"); ax_loss.grid(alpha=0.3)

    ax_acc.clear()
    ax_acc.plot(step_hist, acc_hist, color="seagreen")
    ax_acc.axvline(view_step, color="0.4", ls="--", lw=1)
    ax_acc.set_title("テスト精度", fontsize=10)
    ax_acc.set_xlabel("ステップ"); ax_acc.set_ylim(0, 1.02); ax_acc.grid(alpha=0.3)

    # 説明テキスト (表示中の時点に対応する精度を表示)
    ax_text.clear(); ax_text.axis("off")
    if step_hist:
        nearest = min(range(len(step_hist)),
                      key=lambda k: abs(step_hist[k] - view_step))
        acc = acc_hist[nearest]
    else:
        acc = 0.0
    mode = "● ライブ (最新)" if state["follow_live"] else "◀ 過去を再生中"
    ax_text.text(0, 1.0,
                 f"{mode}\n"
                 f"ステップ: {view_step}\n"
                 f"テスト精度: {acc*100:.1f}%\n\n"
                 "学習が進むにつれて\n"
                 "・Conv1 フィルタが\n  エッジ検出器に\n"
                 "・特徴マップが\n  鮮明になり\n"
                 "・予測が正解に\n  収束していく\n"
                 "様子を観察できます。",
                 fontsize=9, va="top", transform=ax_text.transAxes)

    fig.canvas.draw_idle()


def evaluate():
    model.eval()
    with torch.no_grad():
        out = model(X_test.to(DEVICE))
        acc = (out.argmax(1).cpu() == y_test).float().mean().item()
    return acc


# ----------------------------------------------------------------------------
# 4. ウィジェット (スライダー / ボタン)
# ----------------------------------------------------------------------------
# --- 時間スライダー: 学習の時間軸を前後にスクラブ ---
ax_time = fig.add_axes([0.30, 0.095, 0.40, 0.025])
time_slider = Slider(ax_time, "時間 (学習ステップ)", 0, 1,
                     valinit=0, valstep=1)
_syncing = {"flag": False}   # set_val による on_changed の再帰呼び出しを防ぐ


def on_time(val):
    if _syncing["flag"]:
        return
    t = int(val)
    state["time"] = t
    # 右端 (最新) に合わせたらライブ追従に戻る
    state["follow_live"] = (len(snapshots) == 0) or (t >= len(snapshots) - 1)
    redraw()


time_slider.on_changed(on_time)


def sync_time_slider():
    """スナップショット数の増加に合わせてスライダーの範囲・位置を更新。"""
    n = len(snapshots)
    if n == 0:
        return
    _syncing["flag"] = True
    time_slider.valmax = n - 1
    ax_time.set_xlim(0, max(1, n - 1))
    pos = (n - 1) if state["follow_live"] else state["time"]
    time_slider.set_val(pos)            # ノブ位置だけ更新 (コールバックは抑止)
    _syncing["flag"] = False


# --- テストサンプル選択スライダー ---
ax_slider = fig.add_axes([0.30, 0.045, 0.40, 0.025])
slider = Slider(ax_slider, "テストサンプル", 0, len(y_test) - 1,
                valinit=0, valstep=1)


def on_slider(val):
    state["sample"] = int(val)
    redraw()


slider.on_changed(on_slider)

ax_btn = fig.add_axes([0.78, 0.095, 0.085, 0.035])
btn = Button(ax_btn, "一時停止")


def on_btn(event):
    state["paused"] = not state["paused"]
    btn.label.set_text("再開" if state["paused"] else "一時停止")


btn.on_clicked(on_btn)

# --- 手書き入力モードの切り替え / キャンバス消去 ---
ax_btn_draw = fig.add_axes([0.78, 0.05, 0.085, 0.035])
btn_draw = Button(ax_btn_draw, "手書きON")
ax_btn_clear = fig.add_axes([0.875, 0.05, 0.085, 0.035])
btn_clear = Button(ax_btn_clear, "消去")


def on_btn_draw(event):
    state["draw_mode"] = not state["draw_mode"]
    btn_draw.label.set_text("データに戻す" if state["draw_mode"] else "手書きON")
    if state["draw_mode"]:
        draw_canvas[:] = 0.0     # 手書き開始時は白紙から
    redraw()


def on_btn_clear(event):
    draw_canvas[:] = 0.0
    redraw()


btn_draw.on_clicked(on_btn_draw)
btn_clear.on_clicked(on_btn_clear)


# --- マウスで入力キャンバスに描く ---
_BRUSH_YY, _BRUSH_XX = np.ogrid[:IMG, :IMG]


def _stamp_segment(r0, c0, r1, c1):
    """点 (r0,c0)→(r1,c1) を補間しながらソフトブラシで連続的に描く。"""
    dist = max(abs(r1 - r0), abs(c1 - c0))
    n = max(1, int(dist / 0.4))              # 0.4px 間隔で点を補間 → 線になる
    for tt in np.linspace(0.0, 1.0, n + 1):
        r = r0 + (r1 - r0) * tt
        c = c0 + (c1 - c0) * tt
        brush = np.exp(-((_BRUSH_YY - r) ** 2 + (_BRUSH_XX - c) ** 2)
                       / (2 * 1.1 ** 2))
        np.maximum(draw_canvas, brush, out=draw_canvas)


def _fast_input_draw():
    """入力パネルだけを即時更新 (ブリット)。推論や他パネルは更新しない。"""
    input_im.set_data(draw_canvas)
    ax_input.draw_artist(input_im)
    fig.canvas.blit(ax_input.bbox)
    fig.canvas.flush_events()


def on_press(event):
    if not state["draw_mode"] or event.inaxes is not ax_input:
        return
    if event.dblclick:                        # ダブルタップでキャンバス消去
        state["drawing"] = False
        draw_canvas[:] = 0.0
        redraw()
        return
    if event.xdata is None:
        return
    state["drawing"] = True
    state["last_xy"] = (event.ydata, event.xdata)
    _stamp_segment(event.ydata, event.xdata, event.ydata, event.xdata)
    _fast_input_draw()
    redraw()                                  # 1 点目で全パネルも更新
    state["last_full"] = time.time()


def on_motion(event):
    if not (state["draw_mode"] and state["drawing"]):
        return
    if event.inaxes is not ax_input or event.xdata is None:
        return
    r0, c0 = state["last_xy"]
    _stamp_segment(r0, c0, event.ydata, event.xdata)
    state["last_xy"] = (event.ydata, event.xdata)
    _fast_input_draw()                        # 軽い: ペンを滑らかに追従
    now = time.time()
    if now - state.get("last_full", 0.0) > 0.12:   # 推論は ~8fps に間引く
        redraw()
        state["last_full"] = now


def on_release(event):
    if state["drawing"]:
        state["drawing"] = False
        redraw()                              # 最終ストロークで全パネル更新


fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_motion)
fig.canvas.mpl_connect("button_release_event", on_release)


# ----------------------------------------------------------------------------
# 5. 学習ループ (バッチごとに 1 ステップ → 定期的に再描画)
# ----------------------------------------------------------------------------
BATCH = 64
N_STEPS = 800
REDRAW_EVERY = 10

print("学習開始。ウィンドウを閉じると終了します。")
take_snapshot()        # 学習前 (step 0) の初期状態も時間軸に残す
sync_time_slider()
draw_architecture()    # 上部にネットワーク構成図を描画 (静的)
redraw()
plt.show(block=False)

step = 0
while step < N_STEPS and plt.fignum_exists(fig.number):
    if state["paused"]:
        plt.pause(0.1)
        continue

    model.train()
    idx = torch.randint(0, len(y_train), (BATCH,))
    xb, yb = X_train[idx].to(DEVICE), y_train[idx].to(DEVICE)
    optimizer.zero_grad()
    loss = criterion(model(xb), yb)
    loss.backward()
    optimizer.step()

    step += 1
    state["step"] = step

    if step % REDRAW_EVERY == 0:
        acc = evaluate()
        loss_hist.append(loss.item())
        acc_hist.append(acc)
        step_hist.append(step)
        take_snapshot()        # この時点の重みを時間軸に記録
        sync_time_slider()     # スライダー範囲を更新 (ライブ追従中は右端へ)
        redraw()
        plt.pause(0.001)

print("学習終了。")
plt.ioff()
if plt.fignum_exists(fig.number):
    plt.show()
