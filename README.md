
# CIFAR-10 图像分类（ResNet18）

使用 PyTorch 和 ResNet18 对 CIFAR-10 数据集进行图像分类，测试集准确率 **91.72%**。

本项目为复旦大学《人工智能的编程基础》课程实验。

## 项目结构

```
CIFAR10-ResNet18/
├── src/                    # 源代码
│   ├── data_loader.py      # 数据加载与预处理
│   ├── model.py            # ResNet18 模型定义
│   ├── train.py            # 训练与验证逻辑
│   ├── predict.py          # 测试集预测
│   └── main.py             # 主程序入口
├── requirements.txt        # 依赖包列表
├── .gitignore              # 忽略文件配置
└── README.md               # 项目说明
```

## 数据集

本实验使用 [Kaggle CIFAR-10 竞赛](https://www.kaggle.com/c/cifar-10) 的数据集。

- 10 个类别：airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- 训练集：50,000 张 32×32 彩色图像
- 测试集：30,000 张 32×32 彩色图像

### 下载与放置

1. 从 Kaggle 下载 `train.7z`、`test.7z` 和 `trainLabels.csv`
2. 解压后按以下结构放置：

```
cifar-10/
├── train/          # 训练集图片（.png）
├── test/           # 测试集图片（.png）
└── trainLabels.csv # 训练集标签
```

## 环境配置

```bash
pip install -r requirements.txt
```

### requirements.txt

```
torch>=1.9.0
torchvision>=0.10.0
pandas>=1.0.0
pillow>=8.0.0
tqdm>=4.60.0
matplotlib>=3.0.0
```

## 运行方法

```bash
cd src
python main.py
```

程序将自动：
1. 加载数据并进行预处理（数据增强、归一化）
2. 划分训练集（90%）和验证集（10%）
3. 训练 ResNet18 模型（50 个 epoch）
4. 保存最佳模型为 `best_model.pth`
5. 绘制训练曲线并保存为 `training_history.png`
6. 对测试集进行预测，生成 `submission.csv`

## 模型架构

- 基于预训练的 ResNet18（ImageNet 权重）
- 修改第一层卷积：`kernel_size=3, stride=1, padding=1`（适配 32×32 输入）
- 移除最大池化层（`nn.Identity()`）
- 全连接层输出 10 个类别

## 训练策略

| 配置 | 参数 |
|------|------|
| 损失函数 | 交叉熵损失 |
| 优化器 | Adam（lr=0.001） |
| 学习率调度 | ReduceLROnPlateau（factor=0.5, patience=3）|
| 批量大小 | 128 |
| 训练轮数 | 50 |
| 数据增强 | 随机裁剪、水平翻转、旋转、颜色抖动 |

## 实验结果

| 指标 | 结果 |
|------|------|
| 测试集准确率 | **91.72%** |
| 最佳验证准确率 | 91.88%（第 49 轮）|
| 训练损失（最终） | 趋近于 0 |
| 验证损失（最终） | ~0.48 |

### 训练曲线

训练过程中损失与准确率的变化：

![训练曲线](training_history.png)

## 结果分析

- 模型在测试集上达到 91.72% 的准确率，验证了 ResNet18 在 CIFAR-10 上的有效性
- 训练后期出现轻微过拟合（训练损失趋近 0，验证损失稳定在 0.45-0.48）
- 学习率从 0.001 动态衰减至 0.000001，有效促进收敛
- 相比传统 CNN（如 LeNet、AlexNet），残差连接带来的准确率提升约 5%-10%

## 改进方向

- 增加正则化（Dropout、权重衰减）缓解过拟合
- 尝试更深层网络（ResNet34、ResNet50）
- 引入注意力机制（CBAM、SE-Net）
- 模型集成进一步提升准确率

## 作者

- 黄莹
- 复旦大学，人工智能的编程基础（AIE310006.02）

## 参考资料

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)（He et al., CVPR 2016）
- [PyTorch 官方文档](https://pytorch.org/)
- [Kaggle CIFAR-10 竞赛](https://www.kaggle.com/c/cifar-10)
```

