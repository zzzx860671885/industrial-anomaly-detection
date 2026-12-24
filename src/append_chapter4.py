# -*- coding: utf-8 -*-
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

source = Path(r'C:\Users\ZHOUXIAO860\Desktop\机器学习_合并第三章_三线表.docx')
target = Path(r'C:\Users\ZHOUXIAO860\Desktop\机器学习_合并第三章_三线表_含第四章.docx')
doc = Document(source)


def add_heading(text, level=1):
    p = doc.add_paragraph(style=f'Heading {level}')
    p.add_run(text)
    return p


def add_body(text):
    p = doc.add_paragraph(style='Normal')
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.add_run(text)
    return p

add_heading('讨论、总结与展望', 1)
add_heading('正常样本数量对检测性能的影响', 6)
add_body('实验结果显示，正常样本数量对异常检测性能的影响并非线性，也不具有跨产品类别的一致性。bottle 上 PaDiM 和 PatchCore 在10%正常样本时已经取得接近饱和的图像级AUROC；capsule 上两种特征方法的图像级和像素级指标随样本增加总体提高；screw 上PatchCore和PaDiM的图像级AUROC提升更明显。由此可见，样本数量需求取决于具体产品，而不能仅由模型类别决定。')
add_body('bottle在少量样本下表现较好，可能与其正常外观相对规则、缺陷区域较明显有关。capsule和screw中存在更多细小缺陷与局部纹理变化，少量正常图像可能不足以覆盖产品的正常外观变化范围。缺陷掩码统计也显示，bottle的broken_large、broken_small和contamination面积中位数分别为11.88%、2.43%和7.23%，capsule不同缺陷的面积中位数约为0.22%至2.79%，screw不同缺陷的面积中位数约为0.25%至0.51%。这些数据可以解释类别差异的一部分，但本实验仅包含三个类别，不能据此建立统计相关关系或认定缺陷面积是唯一原因。')
add_body('正常样本增加并不保证所有指标持续提高。bottle上卷积自编码器的Image-AUROC在10%时为0.987，增加样本后变化较小；Precision和F1有所下降。PaDiM和PatchCore的Pixel-AUROC基本稳定，而Dice下降，核验表明阈值降低使测试图像的预测异常区域扩大。因此，样本数量与性能之间的关系需要结合具体指标解释，不能将阈值相关指标的波动直接归结为模型特征能力变化。')

add_heading('不同异常检测方法的性能差异', 6)
add_body('卷积自编码器结构相对简单，单图推理时间较短，但需要迭代训练。在bottle上其图像级检测尚可，在capsule和screw上的图像级AUROC明显低于特征方法，像素级Dice也偏低。该结果说明，基于重建误差的方法在复杂纹理或局部缺陷场景下，重建误差未必能稳定对应真实缺陷区域。')
add_body('PaDiM通过正常局部特征分布进行异常判断，构建时间较短，在bottle上取得较高的图像级和像素级AUROC。其局限在于统计特征分布与阈值设置会影响最终二值预测结果；screw上PaDiM的Pixel-AUROC较高，但低样本条件下Dice很低，说明分数排序能力并不必然转化为准确的缺陷区域。')
add_body('PatchCore利用正常局部特征记忆库进行近邻匹配。在本实验中，PatchCore在capsule和screw上的Image-AUROC与Pixel-AUROC整体较高，尤其在正常样本数量增加后改善明显；代价是特征库构建、存储和近邻搜索带来额外开销。上述比较只适用于本实验的三个类别、当前参数和资源受限实现，不能据此认定PatchCore在所有工业产品或所有评价指标上均优于其他方法。')

add_heading('图像级识别与像素级定位的差异', 6)
add_body('图像级异常识别和像素级缺陷定位衡量不同能力，实验中二者存在明显背离。screw上PaDiM在100%正常样本条件下的Pixel-AUROC为0.978，而Dice为0.218；capsule上PatchCore对scratch的Pixel-AUROC为0.979，Image-AUROC为0.912，固定阈值下Recall为0.058。这表明局部异常分数具有较好的像素排序能力时，整图异常分数仍可能不足以区分缺陷图像，固定阈值下的二值区域也可能与真实掩码重叠较少。')
add_body('造成这种差异的因素可能包括异常分数的空间聚合方式、阈值位置和缺陷区域面积。本文的图像级异常分数取异常图最高1%像素分数的均值，局部小缺陷的响应可能受到分数聚合方式影响；像素级Dice则进一步依赖像素阈值。当前实验能够观察到这些指标之间的差异，但未通过替换聚合方式或系统搜索阈值来分离各因素的具体贡献，因此不将其中某一因素认定为唯一原因。')

add_heading('工业应用场景下的方法选择', 6)
add_body('根据本实验结果，对于正常外观相对规则、缺陷较明显的产品，PaDiM和PatchCore在较少正常样本下即可取得较高的图像级识别性能；对于capsule和screw这类对样本数量更敏感的类别，需要通过实际数据验证正常样本规模是否足以覆盖产品变化。若应用重点是定位缺陷区域，应同时考察Pixel-AUROC、Dice或IoU，而不能仅依赖Image-AUROC。')
add_body('资源条件也会影响方法选择。当前设备为MX350、2GB显存，实验中PaDiM构建时间较短，PatchCore具有较大的特征库和较高推理开销，卷积自编码器则需要较长训练时间。实际部署时应将检测性能、训练更新频率、存储容量和推理时延一起考虑。本段建议仅根据本实验数据提出，不应推广为适用于所有产线的通用方案。')

add_heading('研究总结与局限', 6)
add_body('本文基于MVTec AD的bottle、capsule和screw类别，比较了卷积自编码器、PaDiM和PatchCore在10%、25%、50%和100%正常训练样本条件下的图像级识别与像素级定位表现。实验发现，正常样本数量的影响依赖产品类别：bottle上特征方法较早达到图像级性能饱和，capsule和screw则表现出更明显的样本依赖；不同缺陷类型的检测难度也不同，重复纹理区域和小面积缺陷更容易出现定位困难。实验同时显示，AUROC类排序指标与阈值相关指标可能不一致，评价结果需要结合阈值和缺陷区域共同解释。')
add_body('本研究包含三个MVTec AD类别，类别范围有限；阈值由30张正常验证图像的分位数估计，尾部分位数的稳定性有限；PatchCore采用适应2GB显存的随机预筛选与核心集实现；实验数据来自公开基准，而非真实生产线。这些条件限定了结论的适用范围，当前结果主要用于比较所选方法在既定数据和实现条件下的表现。')

add_heading('未来展望', 6)
add_body('后续研究可增加产品类别和正常验证样本数量，分析不同产品结构与正常外观变化对样本需求的影响；可进一步比较不同图像级异常分数聚合方式和阈值策略，检验其对误报、漏检及缺陷定位的影响；也可以在真实生产线图像上评估模型面对光照、相机和产品位置变化时的泛化表现，并结合部署设备重新测量存储与推理开销。')

doc.save(target)
print(target)
