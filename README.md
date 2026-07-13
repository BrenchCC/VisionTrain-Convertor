# VisionTrain 数据标准化工具

_将海康威视 VisionTrain 图像分割项目的标注整理为可复用的 COCO、YOLO 与语义分割数据。_

---

## 📋 项目定位

本工具面向已经从 VisionTrain 导出的本地项目，以只读方式检查源数据，并生成四套标准化数据：

- COCO instance segmentation
- YOLO segmentation
- YOLO detection
- 单通道语义分割掩码

VisionTrain 的图像分割任务按类别描述像素区域，适合划痕等缺陷场景[^1]。转换工具不会移动、重命名或覆盖源目录；目标目录必须不存在，转换完成且通过验证后才会成为正式输出。

> 📌 **边界：** 本项目只整理数据和标注，不训练模型，不提供 PyTorch `Dataset` / `DataLoader`，也不解析或转换 VisionTrain 生成的专有 `.bin` 模型。

如果需要识别同一软件导出的其他项目，请先阅读[《VisionTrain 数据逆向与转换经验指南》](docs/visiontrain_data_reverse_engineering_guide.md)。该指南说明如何重新确认任务类型、样本边界、类别和标注血缘，不应直接复用当前 `examples` 的单类别结论。

## 🔧 安装与快速开始

### 环境要求

| 依赖 | 要求 |
| --- | --- |
| Python | `3.10` 或更高版本 |
| 输入数据 | 本地 VisionTrain 导出目录 |
| 输出位置 | 一个尚不存在的新目录 |

如果当前 Python 环境已经安装 NumPy、Pillow、pycocotools 和 tqdm，项目本身无需安装。直接在仓库根目录运行：

```bash
python convert_visiontrain.py audit --source examples
python convert_visiontrain.py convert --source examples --output processed
python convert_visiontrain.py validate --dataset processed
```

缺少运行依赖时，只安装依赖即可：

```bash
pip install numpy Pillow pycocotools tqdm
```

也可以通过模块入口直接运行，同样不要求安装当前项目：

```bash
python -m visiontrain_converter audit --source examples
python -m visiontrain_converter convert --source examples --output processed
python -m visiontrain_converter validate --dataset processed
```

只有希望在任意目录使用 `visiontrain-converter` 命令时，才需要可选安装当前项目：

```bash
pip install -e .
```

### Pipeline

```mermaid
flowchart LR
    accTitle: VisionTrain 数据转换流程
    accDescr: 源项目先经过只读审计，再转换为四种标准格式，最后统一验证输出的结构、数量、坐标和掩码。

    source([📥 VisionTrain 项目]) --> audit[🔍 审计样本与标注]
    audit --> convert[⚙️ 统一类别与几何]
    convert --> coco[(💾 COCO)]
    convert --> yolo_seg[(💾 YOLO segmentation)]
    convert --> yolo_det[(💾 YOLO detection)]
    convert --> semantic[(💾 Semantic masks)]
    coco --> validate[✅ 验证输出]
    yolo_seg --> validate
    yolo_det --> validate
    semantic --> validate

    classDef process fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class audit,convert process
    class coco,yolo_seg,yolo_det,semantic,validate output
```

## 🔍 输入识别与样本判定

转换器以项目内的 `dataset.json` 图片清单作为样本范围，并按以下优先级读取标注：

1. 使用逐图 JSON 中的多边形作为主要标注
2. 当逐图 JSON 缺失时，回退读取同名 XML
3. 当 JSON 和 XML 同时存在时，以 `1e-3` 的坐标容差交叉检查
4. 优先规范化已有掩码；正样本缺失掩码时，从多边形光栅化生成

只有同时满足“标注为空”和“存在明确 background 记录”的图片才会成为负样本。未出现在数据集索引中的图片只进入审计报告，不会被自动加入成品数据。

对于当前 `examples`：

| 状态 | 数量 | 处理方式 |
| --- | ---: | --- |
| 正样本 | 81 | 导出实例与语义掩码 |
| 明确负样本 | 9 | 导出空 YOLO 标签和全零语义掩码 |
| 确定样本合计 | 90 | 进入四套数据集 |
| “划伤”实例 | 103 | 进入 COCO 和两套 YOLO 标签 |

`48.png` 的索引状态与 `mark.txt` 记录不一致，因此属于歧义样本。`33.png` 和未登记的 BMP 图片也不会自动进入成品数据。

### 歧义样本策略

`convert` 的 `--ambiguous-policy` 提供三种行为：

| 取值 | 行为 | 适用情况 |
| --- | --- | --- |
| `exclude` | 排除并记录原因 | 默认；不确定时避免污染数据集 |
| `negative` | 按负样本导出 | 已人工确认不存在缺陷 |
| `error` | 立即报错 | 要求所有歧义必须先人工处理 |

示例：

```bash
python -m visiontrain_converter convert \
  --source examples \
  --output processed \
  --ambiguous-policy exclude
```

## 📦 输出与格式说明

### 输出目录

```text
processed/
├── manifest.json
├── audit_report.json
├── coco/
│   ├── images/
│   └── annotations/
│       └── instances.json
├── yolo_seg/
│   ├── images/
│   ├── labels/
│   └── classes.txt
├── yolo_det/
│   ├── images/
│   ├── labels/
│   └── classes.txt
└── semantic/
    ├── images/
    ├── masks/
    └── classes.txt
```

`manifest.json` 记录类别映射、`label_color.txt` 配置血缘、纳入与排除样本、判定原因、文件摘要、忽略文件和标注来源。`audit_report.json` 记录图片尺寸、坐标检查、掩码像素值以及多边形与掩码的 IoU 检查结果。

原图文件名、像素内容和 PNG/BMP 格式均被保留。转换器先复制一套图片，再为其他输出尝试创建硬链接；文件系统不支持硬链接时自动回退为复制。Ultralytics 支持 BMP 等常见图像格式，因此无需为 YOLO 进行有损图片转码[^2]。

硬链接可节省空间，但四套成品中的同一张图片可能共享底层文件内容。转换完成后应把成品图片视为只读；如需修改或增强图片，应先复制到新的训练目录。

### 类别与掩码映射

| 输出 | 前景“划伤” | 背景 |
| --- | ---: | ---: |
| COCO | `category_id = 1` | 隐式 |
| YOLO | `class_id = 0` | 隐式 |
| 语义掩码 | 像素值 `1` | 像素值 `0` |

源掩码按 `255 → 0`、`1 → 1` 规范化，成品为单通道 `uint8` PNG，允许的像素值严格为 `{0, 1}`。明确负样本的语义掩码全部为 `0`。

### COCO instance segmentation

所有图片和实例聚合到一个 `coco/annotations/instances.json`：

- 图片 ID 保留自源数据集
- annotation ID 按图片 ID 和实例顺序全局重编号
- 多边形写入 `segmentation`
- `bbox` 和 `area` 由 `pycocotools` 根据多边形重新计算
- 类别列表只包含 `category_id = 1` 的“划伤”

生成结果可由官方 `pycocotools` API 加载[^3]。

`instances.json` 就是本工具的 COCO annotation 文件。COCO 不强制文件必须命名为 `annotation.json`；下游框架如果要求单独传入标注路径，应指向这个文件。

### YOLO segmentation

每个实例占一行，坐标均除以图片宽高归一化，并保留 8 位小数：

```text
class_id x1 y1 x2 y2 ... xn yn
```

格式遵循 Ultralytics segmentation 数据集约定[^4]。负样本保留同名空标签文件。

### YOLO detection

检测框从实例多边形的边界计算，每个实例占一行：

```text
class_id center_x center_y width height
```

四个几何字段均归一化到 `[0, 1]` 并保留 8 位小数。负样本保留同名空标签文件。

### Semantic masks

`semantic/images/` 保存原图，`semantic/masks/` 保存同名 PNG 掩码。图片与掩码尺寸完全一致，可直接作为常见 PyTorch 语义分割数据管线的输入；读取时应保留整数类别索引，不要把掩码当作 RGB 图像或连续灰度值缩放。

## ⚙️ 命令说明

### `audit`

只读取源目录，识别索引样本、标注来源、负样本、歧义样本和未登记文件，并检查图片、坐标、类别和掩码。适合在首次转换前确认数据质量。

```bash
python -m visiontrain_converter audit --source examples
```

### `convert`

生成完整输出。若 `--output` 已存在，命令会报错而不会覆盖；转换过程使用同级临时目录，只有生成结果通过完整验证后才会原子重命名为目标目录。

```bash
python -m visiontrain_converter convert --source examples --output processed
```

### `validate`

独立验证已有成品目录，不依赖源项目。验证内容包括图片可解码性、尺寸与 SHA-256、COCO 几何、按图片统计的实例数量、图片与标签配对、归一化坐标、掩码尺寸与像素值，以及负样本是否为空。

```bash
python -m visiontrain_converter validate --dataset processed
```

多边形与源掩码的 IoU 小于 `0.5` 会被视为错误，位于 `0.5` 到 `0.75` 之间会记录警告。

## 📊 数据划分与训练准备

### 为什么不自动划分

工具不知道图片的采集批次、相邻帧关系、设备来源和业务分布。直接随机划分可能把高度相似样本放入训练集与验证集，造成数据泄漏和过于乐观的指标。因此转换结果保持未划分状态，也不会生成可能误导训练的 `data.yaml`。

应先依据真实业务边界完成 train、val 和可选 test 划分，再组织对应的 `images/` 与 `labels/` 子目录。YOLO segmentation 和 detection 可以分别使用同一结构的配置文件：

```yaml
path: /absolute/path/to/yolo_dataset
train: images/train
val: images/val
test: images/test

names:
  0: 划伤
```

如果没有独立测试集，删除 `test` 行。`path` 应指向已经完成划分的 `yolo_seg` 或 `yolo_det` 数据集根目录，而不是原始 `examples`。

### 训练前检查清单

- 运行 `python -m visiontrain_converter validate --dataset processed`
- 确认 COCO 包含 90 张图片、103 个实例和 1 个前景类别
- 确认两套 YOLO 各有 90 张图片、90 个同名标签文件和 103 条实例记录
- 确认 semantic 包含 90 张图片与 90 张掩码，掩码值仅为 `{0, 1}`
- 确认 9 张负样本具有空 YOLO 标签和全零语义掩码
- 确认 `48.png`、`33.png` 和未登记 BMP 未意外进入成品数据
- 按采集批次或业务来源划分数据，并复查不同子集之间是否存在近重复图片

## ⚠️ 限制与非目标

- 只支持当前项目的单一前景类“划伤”
- `background`、`blank` 和屏蔽类不会成为训练类别
- 不自动拆分 train、val 或 test
- 不生成训练脚本、PyTorch `Dataset` / `DataLoader` 或训练超参数
- 不解析 `examples/model/*.bin`，也不将其转换为 `.pt`、TorchScript、ONNX 或其他模型格式
- 不推断专有二进制模型的网络结构、算子或权重

若要在 PyTorch 中使用 VisionTrain 模型，应先通过软件厂商提供且与当前版本、授权和目标硬件匹配的官方导出能力取得受支持的开放格式；没有官方导出结果时，本工具不会对 `.bin` 文件做不可靠的逆向转换。

## 🔗 参考资料

[^1]: 海康机器人. “DL 图像分割说明.” https://pinfo.hikrobotics.com/hkws/unzip/20231101163730_26101_doc/GUID-AB3C1742-114E-4EA0-9EA1-9EE145EAB6E8.html

[^2]: Ultralytics. “Prediction image and video formats.” https://github.com/ultralytics/ultralytics/blob/main/docs/en/modes/predict.md

[^3]: COCO API. “Python API for COCO.” https://github.com/cocodataset/cocoapi

[^4]: Ultralytics. “Instance segmentation dataset format.” https://docs.ultralytics.com/datasets/segment/
