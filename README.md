# 猫狗识别 (TensorFlow / Keras)

基于 TensorFlow / Keras + 迁移学习（默认 `MobileNetV2`，也支持 `ResNet50`）的轻量级猫狗图像分类项目，支持命令行训练、单图/批量推理以及 Gradio 网页演示。

## 目录结构

```text
.
├── app.py                  # Gradio 网页识别界面
├── requirements.txt        # 依赖列表
├── scripts/
│   └── make_demo_data.py   # 生成用于快速跑通流程的演示图片
├── src/
│   ├── __init__.py
│   ├── dataset.py          # tf.data 数据加载与增强
│   ├── model.py            # Keras 模型构建（MobileNetV2 / ResNet50）
│   ├── train.py            # 模型训练脚本
│   └── predict.py          # 单图/文件夹预测脚本
├── data/                   # 数据集目录（已加入 .gitignore）
│   ├── train/
│   │   ├── cat/
│   │   └── dog/
│   └── val/
│       ├── cat/
│       └── dog/
└── outputs/                # 模型权重与标签输出（已加入 .gitignore）
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 准备数据

将猫狗图片按以下目录存放（支持 `.jpg` / `.jpeg` / `.png` / `.bmp`）：

```text
data/
├── train/
│   ├── cat/
│   └── dog/
└── val/
    ├── cat/
    └── dog/
```

如果只是先跑通代码流程，可以一键生成演示数据：

```bash
python scripts/make_demo_data.py
```

### 3. 训练模型

```bash
python src/train.py --data-dir data --epochs 5 --batch-size 16 --arch mobilenet_v2
```

常用参数：
- `--arch`：`mobilenet_v2`（默认，轻量快）或 `resnet50`
- `--epochs`：训练轮数（默认 `5`）
- `--batch-size`：批大小（默认 `16`）
- `--lr`：学习率（默认 `1e-3`）
- `--unfreeze-backbone`：解冻主干网络进行全量微调（默认冻结主干，CPU 训练更快）
- `--no-pretrained`：不下载 ImageNet 预训练权重（离线快速测试用）

训练完成后会在 `outputs/` 下生成 `best_model.keras` 和 `labels.json`。

### 4. 预测图片

单张图片：

```bash
python src/predict.py --image path/to/cat.jpg
```

整个文件夹：

```bash
python src/predict.py --image path/to/folder
```

### 5. 启动网页界面

```bash
python app.py
```

浏览器打开终端提示的地址即可上传图片进行识别。

### 6. 手机网页版（纯前端浏览器推理）

- 在线体验：https://dogcat-ai.pages.dev （部署在 Cloudflare Pages，支持手机拍照/相册选图，图片不会上传服务器）
- 静态部署目录：`edgeone-web/`（含 `index.html`、`edgeone.json` 与量化后的 TensorFlow.js 模型 `model/`）
- 重新导出模型（基于 `outputs/best_model.keras`）：

```bash
pip install tensorflowjs
python scripts/export_tfjs.py --quantize float16 --out-dir edgeone-web/model
```

## 推送到 GitHub / Gitee

```bash
git remote add origin <你的仓库地址>
git push -u origin main
```
