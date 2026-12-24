from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

source = Path(r'C:\Users\ZHOUXIAO860\Desktop\机器学习1.docx')
target = Path(r'C:\Users\ZHOUXIAO860\Desktop\机器学习1_第四章精简版.docx')
doc = Document(source)
chapter_text = '讨论、总结与展望'
chapter = next((p for p in doc.paragraphs if p.text.strip() == chapter_text), None)
if chapter is None:
    raise RuntimeError('未找到第四章标题，未修改文档。')

body = doc._element.body
children = list(body)
start = children.index(chapter._p)
for element in children[start + 1:]:
    if element.tag.endswith('}sectPr'):
        continue
    body.remove(element)


def heading(text):
    p = doc.add_paragraph(style='Heading 6')
    p.add_run(text)
    return p


def paragraph(text):
    p = doc.add_paragraph(style='Normal')
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.add_run(text)
    return p

heading('4.1 结果综合讨论')
paragraph('综合第三章的实验结果，正常样本数量对异常检测性能的影响取决于产品类别和评价任务。bottle上PaDiM与PatchCore在10%正常样本时已取得较高的图像级AUROC，继续增加样本带来的提升有限；capsule上两种特征方法的图像级和像素级指标总体随样本增加而提高；screw上的样本依赖更明显，尤其是PatchCore和PaDiM的图像级AUROC随样本比例增加而上升。因此，正常样本数量与检测性能之间并非简单线性关系，不能用单一类别的结果推断其他产品的样本需求。')
paragraph('三种方法呈现出不同的精度与计算开销特征。卷积自编码器单图推理时间较短，但需要迭代训练，在capsule和screw上的图像级AUROC低于两种预训练特征方法。PaDiM构建时间较短，在bottle上表现稳定；PatchCore在capsule和screw上的AUROC指标较高，但特征库构建和近邻搜索带来更大的存储与推理开销。这些结果说明方法选择需要结合产品类别、检测目标和计算资源，而不能仅按某一项最高指标排序。')
paragraph('图像级异常识别与像素级缺陷定位也不总是一致。screw上PaDiM在100%正常样本条件下的Pixel-AUROC为0.978，而Dice为0.218；capsule上PatchCore对scratch的Pixel-AUROC为0.979，但Image-AUROC为0.912、固定阈值下Recall为0.058。异常分数能够较好地区分局部缺陷像素，并不保证整图异常分数或阈值二值化后的缺陷区域同样准确。分数聚合方式、阈值位置和缺陷面积都可能参与造成这种差异；现有实验没有单独控制这些因素，因此不能把差异归结为某一个唯一原因。')

heading('4.2 研究总结与局限')
paragraph('本文基于MVTec AD的bottle、capsule和screw类别，比较卷积自编码器、PaDiM和PatchCore在10%、25%、50%和100%正常训练样本条件下的图像级异常识别与像素级缺陷定位表现，并按缺陷类型分析结果。实验显示，正常样本数量的影响具有类别差异；预训练特征方法在bottle上较早达到较高图像级性能，在capsule和screw上则能从增加正常样本中获得更明显收益。缺陷类型分析还显示，周期性纹理区域和部分小面积缺陷更容易出现定位困难。')
paragraph('本研究的结论受实验范围限制。实验只包含MVTec AD的三个类别，不能代表所有工业产品；验证集仅含30张正常图像，基于高分位数的阈值估计会影响Precision、Recall、F1、Dice和IoU等阈值相关指标；PaDiM和PatchCore使用ImageNet预训练特征，PatchCore还采用了适应2GB显存的随机预筛选与核心集实现。实验数据来自公开基准，尚未验证不同相机、光照和产品位置变化下的真实产线表现。')

heading('4.3 未来展望')
paragraph('后续工作可扩展至更多产品类别，并增加正常验证样本，以进一步分析不同产品的样本需求和阈值稳定性。针对图像级与像素级指标不一致的问题，可比较不同异常分数聚合方式和阈值策略，并在独立验证数据上评估其对误报、漏检和定位结果的影响。还可在真实产线图像上测试模型面对光照、相机和产品位置变化时的泛化能力，并结合目标部署设备重新评估特征存储和推理开销。')

doc.save(target)

# Verify the source's first-three-chapter text and tables are unchanged.
original = Document(source)
updated = Document(target)
old_chapter_index = next(i for i,p in enumerate(original.paragraphs) if p.text.strip() == chapter_text)
new_chapter_index = next(i for i,p in enumerate(updated.paragraphs) if p.text.strip() == chapter_text)
old_prefix = [p.text for p in original.paragraphs[:old_chapter_index]]
new_prefix = [p.text for p in updated.paragraphs[:new_chapter_index]]
assert old_prefix == new_prefix, '前三章段落发生变化'
assert len(original.tables) == len(updated.tables), '表格数量发生变化'
assert [[c.text for row in t.rows for c in row.cells] for t in original.tables] == [[c.text for row in t.rows for c in row.cells] for t in updated.tables], '前三章表格发生变化'
print(f'SAVED {target}')
print(f'PARAGRAPHS {len(updated.paragraphs)} TABLES {len(updated.tables)} PREFIX_UNCHANGED yes')
