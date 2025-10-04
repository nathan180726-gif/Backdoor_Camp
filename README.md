# Backdoor Attacks
> A Pytroch Implementation of Some Backdoor Attack Algorithms, Including BadNets, SIG, FIBA, FTrojan ...

## Usage

run on `MNIST` dataset
```
python main.py --dataset mnist --epochs 10

## 一、整体代码框架组织架构

### 1. 目录结构
```
BackdoorAttacks/
├── attacks/          # 后门攻击实现模块
├── data/            # 数据处理和触发器生成模块
├── networks/        # 网络骨干模型定义
├── utils/           # 工具函数模块
└── victims/         # 受害模型实现模块
```

### 2. 核心模块功能
- **attacks/**：实现了多种后门攻击方法
  - `base.py`: 定义了基础攻击类
  - `badnets.py`, `fiba.py`, `cleanlabel.py` 等：各种具体攻击实现
  
- **data/**：数据处理相关
  - `dataset.py`: 数据集加载和预处理
  - `trigger.py`: 触发器生成和管理
  - `utils.py`: 数据处理工具函数

- **networks/**：
  - `backbone.py`: 定义了各种网络骨干结构

- **victims/**：
  - `base.py`: 定义基础受害模型类
  - `classifier.py`: 分类器模型实现

- **utils/**：
  - `base.py`: 基础工具函数
  - `output.py`: 输出处理相关
  - `utils.py`: 通用工具函数

## 二、攻击方法分析与实现解析

### 1. BadNets 攻击
BadNets 是一种经典的后门攻击方法，主要特点：
- 在 `attacks/badnets.py` 中实现
- 通过向训练数据中注入带有触发器的样本进行攻击
- 使用固定模式的触发器
- 实现要点：
  - 触发器生成
  - 数据投毒
  - 模型训练

### 2. FIBA (Feature-Indistinguishable Backdoor Attack)
- 在 `attacks/fiba.py` 中实现
- 特点：
  - 使用特征不可区分的触发器
  - 通过优化使触发器在特征空间中难以检测
  - 保持高攻击成功率

### 3. Clean-Label 攻击
- 在 `attacks/cleanlabel.py` 中实现
- 特点：
  - 不修改训练数据的标签
  - 通过特征扰动实现后门植入
  - 更难被检测

### 4. HTBA (Hidden Trigger Backdoor Attack)
- 在 `attacks/htba.py` 中实现
- 特点：
  - 使用隐藏的触发器模式
  - 通过对抗训练优化触发器
  - 提高攻击的隐蔽性

### 5. SIG (Signature Backdoor)
- 在 `attacks/sig.py` 中实现
- 特点：
  - 使用签名式触发器
  - 更自然的触发器模式
  - 提高攻击的真实性

## 三、可视化部分解析

### 1. 触发器可视化
- 位于 `attacks/source/` 目录
- 包含示例触发器图像：
  - `badnets.png`: BadNets 使用的触发器模式
  - `fiba_target.jpg`: FIBA 攻击的目标图像

### 2. 实验结果可视化
在 `utils/output.py` 中实现了结果可视化功能：
- 攻击成功率曲线
- 模型准确率对比
- 触发器效果展示
- 特征分布可视化

### 3. 监控和调试
使用 TensorBoard 进行实验监控：
- 训练过程可视化
- 模型参数分布
- 攻击效果评估
- 使用 `tensorboard==2.11.0` 支持

## Paper And Code
**BadNets (2017)**
- `paper`: [Badnets: Identifying vulnerabilities in the machine learning model supply chain](https://arxiv.org/abs/1708.06733)
- `code`: [BadNets](https://github.com/Kooscii/BadNets)

**SIG (2019, ICIP)**
- `paper`: [A New Backdoor Attack in CNNS by Training Set Corruption Without Label Poisoning](https://arxiv.org/abs/1902.11237)

**FIBA (2022, CVPR)**
- `paper`: [FIBA: Frequency-Injection Based Backdoor Attack in Medical Image Analysis](https://arxiv.org/abs/2112.01148)
- `code`: [FIBA](https://github.com/HazardFY/FIBA)

**FTrojan (2022, ECCV)**
- `paper`: [An Invisible Black-Box Backdoor Attack Through Frequency Domain](https://link.springer.com/chapter/10.1007/978-3-031-19778-9_23)
- `code`: [FTrojan](https://github.com/SoftWiser-group/FTrojan)

**ISSBA (ICCV 2021)**
> In this repository, we did not implement ISSBA's trigger generator due to its complexity. Please refer to its official implementation.

- `paper`: [Invisible Backdoor Attack with Sample-Specific Triggers
](http://openaccess.thecvf.com/content/ICCV2021/html/Li_Invisible_Backdoor_Attack_With_Sample-Specific_Triggers_ICCV_2021_paper.html)
- `code`: [ISSBA](https://github.com/yuezunli/ISSBA)

**LCBA (2019)**
- `paper`: [Label-Consistent Backdoor Attacks](https://arxiv.org/abs/1912.02771)
- `code`: [LCBA](https://github.com/MadryLab/label-consistent-backdoor-code)

## LICENSE
This project is under the MIT license. See [LICENSE](LICENSE) for details.

