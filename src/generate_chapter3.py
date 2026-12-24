import csv
import os
from pathlib import Path
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Inches
from docx.enum.style import WD_STYLE_TYPE

ROOT = Path(r'E:\ai')
EXP = ROOT / 'anomaly_exp'
RES = EXP / 'results'
FIG = RES / 'figures'
OUT = ROOT / '工业表面缺陷检测课程设计报告第三章_修订版.docx'
rows = list(csv.DictReader(open(RES / 'results.csv', encoding='utf-8')))
pt_rows = list(csv.DictReader(open(RES / 'per_type.csv', encoding='utf-8')))
methods = [('ae','卷积自编码器'), ('padim','PaDiM'), ('patchcore','PatchCore')]
ratios = [.1,.25,.5,1.0]
cats = ['bottle','capsule','screw']

def avg(sel, key):
    return f"{np.mean([float(r[key]) for r in sel]):.3f}"

def sel_rows(cat, method, ratio):
    return [r for r in rows if r['category']==cat and r['method']==method and abs(float(r['ratio'])-ratio)<1e-8]

def set_cell(cell, text, bold=False):
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(8.5)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def shade(cell, fill='D9EAF7'):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)

def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement('w:tblHeader')
    tblHeader.set(qn('w:val'), 'true')
    trPr.append(tblHeader)

def add_table(headers, data, widths=None, font=8.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i,h in enumerate(headers):
        set_cell(hdr.cells[i], h, True); shade(hdr.cells[i])
    for row in data:
        cells = table.add_row().cells
        for i,v in enumerate(row): set_cell(cells[i], v)
    if widths:
        for row in table.rows:
            for cell,w in zip(row.cells,widths): cell.width = Cm(w)
    doc.add_paragraph()
    return table

def add_heading(text, level):
    p = doc.add_paragraph(style=f'Heading {level}')
    p.add_run(text)
    return p

def add_para(text):
    p = doc.add_paragraph(style='Normal')
    p.add_run(text)
    return p

def add_caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.bold=True; r.font.size=Pt(9)
    return p

def add_figure(path, caption, width=15.5):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width))
    add_caption(caption)

# document setup
doc=Document()
sec=doc.sections[0]
sec.top_margin=Cm(2.2); sec.bottom_margin=Cm(2.2); sec.left_margin=Cm(2.5); sec.right_margin=Cm(2.5)
styles=doc.styles
normal=styles['Normal']; normal.font.name='宋体'; normal._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体'); normal.font.size=Pt(10.5)
normal.paragraph_format.first_line_indent=Cm(0.74); normal.paragraph_format.line_spacing=1.5; normal.paragraph_format.space_after=Pt(0)
for name,size in [('Heading 1',16),('Heading 2',14),('Heading 3',12)]:
    st=styles[name]; st.font.name='黑体'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'黑体'); st.font.size=Pt(size); st.font.bold=True
    st.paragraph_format.space_before=Pt(10); st.paragraph_format.space_after=Pt(5)

add_heading('第三章 实验设计与结果分析', 1)
add_heading('3.1 数据集与实验设置', 2)
add_para('本文使用 MVTec AD 工业异常检测数据集，选择 bottle、capsule 和 screw 三个产品类别。每个类别分别建立正常样本训练集、验证集和固定测试集。训练阶段仅使用正常图像；验证集用于确定异常分数阈值；测试集包含正常图像和不同类型的缺陷图像，缺陷掩码用于评价像素级定位结果。')
add_para('从每个类别的正常训练图像中固定划出30张作为验证集，其余图像构成正常训练池。实验设置10%、25%、50%和100%四种训练比例，每种比例使用三个随机种子重复实验。各比例对应的训练图像数量见表3-1。')
add_table(['产品类别','10%','25%','50%','100%'], [['bottle','18','45','90','179'],['capsule','19','47','94','189'],['screw','29','72','145','290']], [4,3,3,3,3])
add_caption('表3-1 不同产品类别对应的正常训练样本数量')
add_para('所有图像统一缩放至256×256像素。实验比较卷积自编码器、PaDiM和PatchCore。卷积自编码器训练30个epoch，使用均方误差学习正常图像的重建规律；PaDiM使用ImageNet预训练的ResNet18特征，并以100维特征建立正常特征分布；PatchCore使用同一类预训练特征建立局部特征库。受2GB显存限制，PatchCore先随机预筛选不超过20000个局部特征，再按原始局部特征总数的1%通过贪心选择构建核心集。')
add_para('实验在Windows环境下使用Python和PyTorch完成，GPU为MX350，显存为2GB。实验采用分批特征提取和特征子集选择控制显存占用。构建时间和推理时间均在同一设备、同一输入尺寸下测量，构建时间包括模型训练或特征库建立过程，推理时间包括单张图像的异常分数计算。100%比例下训练图像集合固定，卷积自编码器仍受参数初始化、批次顺序和数据增强随机性的影响；PaDiM的随机性较小，PatchCore的特征预筛选仍可能受随机种子影响。')
add_para('图像级异常分数取异常图中最高1%像素分数的均值。图像级阈值取30张正常验证图像分数的99%分位数；像素级阈值取正常验证像素分数的99.9%分位数。测试集不参与模型训练和阈值选择。图像级检测使用Image-AUROC、Precision、Recall和F1-score，像素级定位使用Pixel-AUROC、Dice和IoU。Image-AUROC与Pixel-AUROC不依赖单一分类阈值，Precision、Recall、F1、Dice和IoU则依赖阈值。由于验证集只有30张正常图像，且不同方法的分数尺度不同，分位数阈值的实际工作点可能偏离预设误报率，因此本文主要依据AUROC类指标比较方法，阈值相关指标用于补充分析。')

add_heading('3.2 实验一：正常样本数量对异常检测性能的影响', 2)
add_heading('3.2.1 bottle类别结果', 3)
add_para('表3-2给出bottle类别在四种正常样本比例下的图像级异常检测结果。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('bottle',m,q); data.append([label,f'{q:.0%}',avg(s,'image_auroc'),avg(s,'precision'),avg(s,'recall'),avg(s,'f1')])
add_table(['方法','正常样本比例','Image-AUROC','Precision','Recall','F1-score'],data,[3.3,2.5,2.4,2.2,2.2,2.2]); add_caption('表3-2 bottle的图像级异常检测结果')
add_para('PaDiM和PatchCore在bottle类别上从10%正常样本开始就达到较高的图像级识别性能，增加样本后Image-AUROC变化很小。卷积自编码器在10%时的Image-AUROC为0.987，增加样本后没有继续提高，Precision和F1还略有下降。这不一定表示重建模型本身随样本增加而变差，因为Precision和F1同时受到验证阈值影响；在当前设置下，更稳妥的结论是增加正常样本没有显著改善卷积自编码器的图像级排序能力。')
add_para('表3-3给出bottle类别的像素级定位结果。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('bottle',m,q); data.append([label,f'{q:.0%}',avg(s,'pixel_auroc'),avg(s,'dice'),avg(s,'iou')])
add_table(['方法','正常样本比例','Pixel-AUROC','Dice','IoU'],data,[3.3,2.5,2.6,2.2,2.2]); add_caption('表3-3 bottle的像素级缺陷定位结果')
add_para('PaDiM和PatchCore的Pixel-AUROC接近0.98，明显高于卷积自编码器。两种特征方法的Pixel-AUROC随样本比例增加略有提高，但Dice呈下降趋势。为核对Dice下降的来源，对bottle上的PaDiM做了单次阈值核验，核验条件为随机种子0、PaDiM特征维度100。该次运行中，正常样本比例由10%增至100%时，验证集像素阈值由12.63降至9.39，测试图像中被预测为异常的平均面积由11.18%增至13.99%，Dice由0.643降至0.604。表3-3所列数值为三个种子的均值：10%时均值为0.646，与单次核验的0.643存在小幅差异；100%时三种子结果几乎完全相同，均值与单次值均为0.604。由此可见，Dice的下降主要对应固定阈值下预测区域扩大，Pixel-AUROC并未出现同步下降。')

add_heading('3.2.2 capsule类别结果', 3)
add_para('capsule类别的图像级结果见表3-4。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('capsule',m,q); data.append([label,f'{q:.0%}',avg(s,'image_auroc'),avg(s,'precision'),avg(s,'recall'),avg(s,'f1')])
add_table(['方法','正常样本比例','Image-AUROC','Precision','Recall','F1-score'],data,[3.3,2.5,2.4,2.2,2.2,2.2]); add_caption('表3-4 capsule的图像级异常检测结果')
add_para('capsule上三种方法的Image-AUROC均随正常样本数量增加而提高。PaDiM从10%的0.833提高到100%的0.929，PatchCore从0.875提高到0.950，卷积自编码器从0.632提高到0.666。该结果表明capsule的正常外观变化和局部结构差异更难由少量正常图像覆盖。')
add_para('capsule类别的像素级结果见表3-5。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('capsule',m,q); data.append([label,f'{q:.0%}',avg(s,'pixel_auroc'),avg(s,'dice'),avg(s,'iou')])
add_table(['方法','正常样本比例','Pixel-AUROC','Dice','IoU'],data,[3.3,2.5,2.6,2.2,2.2]); add_caption('表3-5 capsule的像素级缺陷定位结果')
add_para('capsule上Pixel-AUROC和Dice总体随正常样本数量增加而提高。PatchCore的Pixel-AUROC从0.966提高到0.986，Dice从0.206提高到0.347；PaDiM也呈现相似趋势。卷积自编码器的定位性能整体低于两种预训练特征方法。值得注意的是，capsule的Pixel-AUROC较高而Image-AUROC相对较低，原因可能在于异常分数取最高1%像素分数的均值，小面积缺陷在整图分数聚合时受到稀释；该解释与像素级排序能力和图像级排序能力之间的差异一致，但不能仅凭现有结果确定其为唯一原因。')

add_heading('3.2.3 screw类别结果', 3)
add_para('screw类别的图像级结果见表3-6。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('screw',m,q); data.append([label,f'{q:.0%}',avg(s,'image_auroc'),avg(s,'precision'),avg(s,'recall'),avg(s,'f1')])
add_table(['方法','正常样本比例','Image-AUROC','Precision','Recall','F1-score'],data,[3.3,2.5,2.4,2.2,2.2,2.2]); add_caption('表3-6 screw的图像级异常检测结果')
add_para('screw上正常样本数量的影响最明显。PatchCore的Image-AUROC从10%的0.671提高到100%的0.826，PaDiM从0.573提高到0.763。卷积自编码器各比例的Image-AUROC均低于0.6，说明其图像级异常排序能力较弱。卷积自编码器的Recall和F1相对较高，但screw测试集中缺陷图像占比较高，且模型误报较多，Recall和F1可能受到类别比例影响，不能脱离AUROC判断模型优劣。')
add_para('screw类别的像素级结果见表3-7。')
data=[]
for m,label in methods:
    for q in ratios:
        s=sel_rows('screw',m,q); data.append([label,f'{q:.0%}',avg(s,'pixel_auroc'),avg(s,'dice'),avg(s,'iou')])
add_table(['方法','正常样本比例','Pixel-AUROC','Dice','IoU'],data,[3.3,2.5,2.6,2.2,2.2]); add_caption('表3-7 screw的像素级缺陷定位结果')
add_para('screw上PaDiM在10%样本时Pixel-AUROC为0.950，但Dice只有0.013；25%样本时Pixel-AUROC为0.967，Dice仍只有0.036。这说明异常分数能够将缺陷像素排在正常像素之前，但当前像素阈值二值化后得到的预测区域与真实缺陷区域重叠很少。随着正常样本增加，Dice提高到0.218，但仍明显低于Pixel-AUROC。PatchCore也存在类似但较弱的差异，说明screw上的主要问题不仅是局部特征提取，还包括异常分数到二值缺陷区域的转换。')
add_heading('3.2.4 跨类别结果比较', 3)
add_para('三个类别的结果表明，正常样本数量的影响依赖于产品类别。bottle上两种基于预训练特征的方法在10%样本时已经接近图像级性能饱和；capsule和screw的Image-AUROC与Pixel-AUROC随样本增加总体提高，screw对样本数量尤其敏感。缺陷掩码统计显示，bottle的三类缺陷面积中位数分别为broken_large 11.88%、broken_small 2.43%和contamination 7.23%；capsule各缺陷类型面积中位数约为0.22%～2.79%；screw各类型面积中位数约为0.25%～0.51%。这些数据表明不同类别的缺陷尺度存在差异，可以作为性能差异的背景解释，但三个类别不足以支持统计相关性推断。')

add_heading('3.3 实验二：不同缺陷类型的检测与定位分析', 2)
add_para('实验二按照缺陷类型拆分测试结果，分析模型对不同缺陷形态的适应能力。三种方法均使用正常样本训练，不为每种缺陷单独训练。表3-8列出100%正常样本条件下的代表性结果；Image-AUROC按该缺陷类型与正常测试图像共同计算，Pixel-AUROC按该类型的缺陷掩码计算。')
data=[]
for cat in cats:
    dts=sorted({r['defect'] for r in pt_rows if r['category']==cat})
    for dt in dts:
        for m,label in methods:
            s=[r for r in pt_rows if r['category']==cat and r['defect']==dt and r['method']==m and abs(float(r['ratio'])-1)<1e-8]
            data.append([cat,dt,s[0]['n_images'],label,avg(s,'image_auroc'),avg(s,'pixel_auroc'),avg(s,'dice')])
add_table(['类别','缺陷类型','张数','方法','Image-AUROC','Pixel-AUROC','Dice'],data,[2.0,3.0,1.3,3.0,2.0,2.0,1.5]); add_caption('表3-8 不同缺陷类型的检测与定位结果')
add_para('capsule的squeeze缺陷较容易检测，PatchCore和PaDiM的Image-AUROC分别为0.999和0.996。两种方法在faulty_imprint和scratch上出现明显的图像级与像素级差异，例如PatchCore对faulty_imprint的Pixel-AUROC为0.999而Image-AUROC为0.933，对scratch的Pixel-AUROC为0.979而Image-AUROC为0.912。这表明局部异常分数具有较好的像素排序能力，但汇总为整图异常分数后，区分正常图像与缺陷图像的能力有所下降。')
add_para('screw的thread_side对三种方法都较难，PatchCore的Image-AUROC为0.671、Dice为0.026，PaDiM分别为0.647和0.024。该缺陷位于重复螺纹结构区域，缺陷纹理与正常纹理相似，是定位困难的一种可能原因。PatchCore在scratch_head、scratch_neck和thread_top上的Image-AUROC分别为0.915、0.908和0.918，但Dice仍明显低于Pixel-AUROC，说明分数排序能力和阈值后的区域重叠并不相同。')

add_heading('3.4 实验三：缺陷定位与错误案例分析', 2)
add_para('为观察模型关注的图像区域，本文对100%正常样本条件下的模型输出进行可视化。每个案例由原始图像、真实缺陷掩码、异常热力图和二值预测区域组成。案例按照固定规则选取，包括正确检测、漏检、误报和小面积缺陷。若某类别在指定设置下没有对应错误，则以分数接近阈值的边界样本展示，并在图题中明确说明。')
add_figure(FIG/'cases_bottle.png','图3-1 bottle类别PatchCore典型案例（100%正常训练样本，随机种子0）')
add_para('图3-1对应随机种子0的单次运行，该次运行的图像级阈值为1.73。第一行是正确检出的contamination缺陷；第二行是分数最低的缺陷样本broken_large，分数3.61，该次运行没有漏检缺陷，因此该行不是漏检样本；第三行是分数最高的正常图像，分数1.46，低于阈值1.73，属于被正确拒绝的正常样本，而不是误报。需要区分单次案例与三种子均值：表3-2中PatchCore在100%时的Precision为0.990，是因为随机种子1的该设置下出现了2张正常图像误报（该种子Precision为0.969），而随机种子0与2的Precision均为1.000。')
add_figure(FIG/'cases_capsule.png','图3-2 capsule类别PatchCore典型案例（100%正常训练样本，随机种子0）')
add_para('图3-2对应随机种子0，图像级阈值为1.97。第一行是正确检出的faulty_imprint缺陷，分数2.50；第二行是漏检样本，缺陷类型为scratch，分数1.30，低于阈值；第三行是分数最高的正常图像，分数1.25，低于阈值，同样属于被正确拒绝的正常样本。该类别在三个种子下的Precision均为1.000，没有出现正常图像误报，但Recall仅0.30～0.47，说明主要问题是漏检而非误报。最小面积缺陷为crack，掩码面积占比约为0.04%，其分数1.45也未超过阈值。')
add_figure(FIG/'cases_screw.png','图3-3 screw类别PatchCore典型案例（100%正常训练样本，随机种子0）')
add_para('图3-3对应随机种子0，图像级阈值为2.29。第一行是正确检出的thread_top缺陷，分数2.39；第二行是漏检样本manipulated_front，分数1.89；第三行是真实的误报样本，该正常图像分数为2.30，高于阈值，仅比阈值高0.01；第四行是最小面积缺陷scratch_neck，掩码面积占比约为0.10%，分数2.32，刚超过阈值。错误样本的分数均集中在阈值附近，说明该类别的判定结果对阈值工作点十分敏感。')
add_figure(FIG/'methods_bottle.png','图3-4 bottle同一测试图像在三种方法下的异常热力图')
add_figure(FIG/'methods_capsule.png','图3-5 capsule同一测试图像在三种方法下的异常热力图')
add_figure(FIG/'methods_screw.png','图3-6 screw同一测试图像在三种方法下的异常热力图')
add_para('上述案例表明，异常热力图能够提供局部异常位置的信息，但图像级判断还受到异常分数聚合方式和阈值设置影响。对于细小缺陷，模型可能在局部区域产生响应，却无法使整张图的异常分数超过判定阈值。')

add_heading('3.5 运行效率分析', 2)
add_para('表3-9汇总100%正常样本条件下的模型构建时间和单张图像推理时间。卷积自编码器的构建时间包括30个epoch的网络训练；PaDiM的构建时间包括正常特征提取和统计量估计；PatchCore的构建时间包括特征提取和特征库构建。')
eff=[]
for cat in cats:
    for m,label in methods:
        s=sel_rows(cat,m,1.0)
        eff.append([cat,label,f'{np.mean([float(r["fit_time_s"]) for r in s]):.3f}',f'{np.mean([float(r["infer_ms"]) for r in s]):.3f}',s[0]['extra'].split(';')[0]])
add_table(['类别','方法','构建时间（秒）','单图推理时间（毫秒）','备注'],eff,[2.0,3.3,3.0,3.2,3.8]); add_caption('表3-9 不同方法的运行效率')
add_para('PaDiM的构建时间最短，卷积自编码器因需要多轮训练而耗时最长，PatchCore的构建和推理开销随特征库规模增加而上升。screw上PatchCore特征库规模最大，单图推理时间也最高。上述时间仅用于同一设备和同一输入尺寸下的相对比较。')

add_heading('3.6 本章小结', 2)
add_para('本章研究了正常样本数量、产品类别和缺陷类型对工业异常检测结果的影响，并通过案例可视化分析了模型的定位行为。结果表明，bottle上基于预训练特征的方法在10%正常样本时已经接近图像级性能饱和；capsule和screw的检测性能随样本增加总体提高，screw对正常样本数量最敏感。不同缺陷类型的难度差异明显，整体形态变化类缺陷较易检测，重复纹理区域和细小缺陷较难定位。图像级AUROC、像素级AUROC与阈值相关的F1和Dice可能出现不同趋势，不能使用单一指标概括模型能力。运行效率方面，PaDiM构建速度较快，PatchCore具有更高特征库和推理开销，卷积自编码器需要较长构建时间。')

# save
doc.save(OUT)
print(OUT)
