# 木地板心边材智能分等系统 MVP

## SGGS（研究原型）快速入口

本仓库同时包含两套代码：

- `src/` + `app.py`：桌面 MVP
- `sggs/`：Segmentation-Guided Grading System（研究实验原型）

为避免路径混乱，仓库根目录已提供 SGGS 包装脚本与配置文件。请从仓库根执行：

```bash
python -m pytest
python scripts/prepare_labels.py --input /Users/mengyuan/Desktop/wood_floor_grading_system/labels.csv --output data/sggs_metadata.csv
python scripts/extract_features.py --config configs/default.yaml
python scripts/train_ml.py --config configs/default.yaml
python scripts/eval_retrieval.py --config configs/default.yaml --split test
python scripts/run_pipeline.py --config configs/default.yaml --split test
```

若你的 shell 中没有 `python` 命令，请先激活虚拟环境（激活后会提供 `python`）。

面向工业上位机场景的 Python 桌面软件 MVP。当前版本先完成独立工程骨架、SQLite 初始化、Mock 模型接口、工业风格主界面壳、Demo 图像生成，以及后续接入真实分割/分等模型所需的分层结构。

## 1. 技术选型

- Python 3.10+
- PySide6 桌面界面
- SQLite 本地持久化
- YAML 配置管理
- logging 日志
- NumPy / Pillow / OpenCV 图像处理
- pandas 表格导出预留

## 2. 目录结构

```text
wood_floor_grading_system/
├── app.py
├── requirements.txt
├── README.md
├── config/
│   └── config.yaml
├── data/
│   ├── demo_images/
│   ├── masks/
│   └── app.db
├── logs/
├── src/
│   ├── core/
│   │   ├── models/
│   │   ├── services/
│   │   ├── repositories/
│   │   ├── database/
│   │   └── utils/
│   ├── ui/
│   │   ├── pages/
│   │   └── widgets/
│   └── edge/
└── tests/
```

## 3. 安装依赖

```bash
cd /Users/mengyuan/wood_grading_labeler/wood_floor_grading_system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. 启动项目

首次启动会自动完成以下动作：

1. 读取 `config/config.yaml`
2. 初始化 SQLite 数据库 `data/app.db`
3. 自动生成若干张演示用板材图片到 `data/demo_images/`
4. 写入默认运行参数到 `settings` 表
5. 启动 PySide6 主窗口

启动命令：

```bash
python app.py
```

## 5. 测试

```bash
python3 -m pytest tests -q
```

## 6. 当前实现范围

当前已具备：

- 完整工程骨架
- 自动建表
- 漂移度计算函数
- Mock 分割 / 分等模型接口
- 服务层 / 仓储层 / 边缘协同模块占位实现
- 左侧导航 + 右侧内容区主窗口
- Dashboard / 单样本诊断 / 复核队列等页面骨架

后续阶段将继续补齐：

- 批量导入与自动分析链路
- 复核规则与任务联动
- 结果中心与批次统计
- 标注工作台
- 模型管理与更新建议

## 7. 演示流程

1. 运行 `python app.py`
2. 查看 Dashboard 上的系统状态和快捷入口
3. 打开 `data/demo_images/` 观察自动生成的演示图像
4. 在“单样本诊断”页加载任意图像
5. 后续阶段将把“导入文件夹 -> 自动分析 -> 入库 -> 复核”完整串联

## 8. 架构方向文档

- 论文驱动四层重构总纲：`docs/ARCHITECTURE_DIRECTION_FROM_PAPERS.md`
- 最近更新：2026-04-15
- 建议：每次完成关键实现后同步更新该文档中的“实现变更记录”。

## 9. 改动存档（Git）

- 初始化基线提交：`0586317`
- 一键归档脚本：`scripts/archive_checkpoint.sh`
- 使用方式：
```bash
./scripts/archive_checkpoint.sh "feat: 描述本次改动"
```
- 行为：
- 自动 `git add -A`
- 有改动则自动 `commit`
- 如已配置 `origin`，自动 `push` 当前分支
