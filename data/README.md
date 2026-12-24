# 数据集说明
本项目使用 MVTec AD 工业异常检测数据集。
## 使用的类别
- bottle
- capsule
- screw
## 数据划分
- 正常图像用于构建正常外观模型
- 部分正常图像作为验证集
- 测试集包含正常图像和缺陷图像
- 缺陷图像附带像素级缺陷掩码
## 下载地址
MVTec AD 官方下载地址：
https://www.mvtec.com/company/research/datasets/mvtec-ad
## 说明
由于数据集体积较大，本仓库不直接存放原始图像，
请通过上述官方地址下载数据集，并按上述类别组织数据目录。
