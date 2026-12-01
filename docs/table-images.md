# 表格单元格里的图片

GlyphStack 在采集时同时保存识别模型读到的表格裁图和格内图片的原始像素。Studio 打开表格样本后，在候选转录和完整表格中直接显示图片。使用「导出 → 最终标签 JSONL」后，取表格记录的 `rendered_html` 就能在浏览器离线显示含图表格。仅需识别文本或训练答案时，继续读取 `label`。

## 图片为什么会从区域结果中消失

以有商品编号、参考图和审核状态的表格为例，版面检测先找出整张表和其中两张照片。PaddleX 把照片裁出来，在发给识别模型的表格副本上，把照片换成形如 `[F2]` 的编号。识别模型负责把编号写进相应单元格，PaddleX 的文档后处理再用编号查回照片。只记录区域模型的请求和响应，会得到带编号的裁图和 OTSL 转录。照片像素和编号到文件的对应关系在上游流水线内，两者都需要在采集阶段取回。

## 三种上游方案如何确定单元格位置

| 上游流程 | 图片如何进入单元格 | 同一张合成样页的 CPU 结果 |
| --- | --- | --- |
| PaddleOCR-VL 1.6 / PaddleX 3.7.2 | 版面检测找图，表格识别模型把图的编号写入单元格，后处理按编号替换 | 咖啡、猫均在正确格，2/2 |
| OXR-1.0，启用 `table_image_placeholders` | 表格裁图上印出编号，校验 HTML 单元格内的编号后回填原图 | 2/2 |
| OvisOCR3，`document_markdown` | 模型在表格 HTML 内输出带坐标的图片引用，导出时从原页裁图 | 2/2 |
| OvisOCR3，`document_structured` | 导出按模型输出的块顺序拼接内容 | 两张图片均在表格之后，格内 0/2 |

样页是 4 行 3 列的表格。验证检查了 A-17 行第二列的咖啡、B-32 行第二列的猫是否与原图像素匹配，同时检查 C-04 行第二列是否保持空白。这一结果描述该样页和上述运行模式。GlyphStack 的常规批次只做一次 Paddle 版面检测，OXR 和 Ovis 作为区域识别模型读取同一张带编号的裁图。

### PaddleOCR-VL

1. `gather_imgs` 按版面检测的图片类别裁出原图，记录图片对象、页内坐标和路径。`_paddleocr_vl_collect_page_vlm_entries_core` 遇到表格时调用 `tokenize_figure_of_table`。
2. `tokenize_figure_of_table` 检查图片框是否完全落在表格框内。3.7.2 对短边至少 25 像素的图绘制编号，同时返回「编号 → 图片路径」映射。编号来自上游分配，不能根据行号推算。
3. 表格模型读取这张裁图并输出 OTSL。`untokenize_figure_of_table` 在文档组装时，用映射把编号替换为图片标签。编号出现在哪个单元格，由模型转录决定。[PaddleX 表格流水线](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/pipelines/paddleocr_vl/pipeline.py) · [编号与还原函数](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/pipelines/paddleocr_vl/uilts.py)

### OXR

`group_table_images` 将置信度足够的 Picture 块分配给完全包含它的 Table。`prepare_table_images` 保存图片像素，在表格副本中绘制蓝底白字的编号。`restore_table_images` 校验编号集合完整、唯一，且每个编号都出现在有效单元格内，随后按编号写入图片标签。恢复失败时，`table_image_fallback` 可保留整张表格截图；这种结果能看到照片，但不能逐格读取。此处依据实测版本 `b2ee4ac`。[OXR 表内图片处理源码](https://github.com/SoMarkAI/OXR/blob/b2ee4ac12ed220bf7fefa74951babf0d3b05e766/oxr/pipeline/postprocess/table_images.py)

### OvisOCR3

`document_markdown` 提示模型用 HTML 写表格，并用带归一化边界框的图片路径表示插图。模型若将引用写在对应的 `<td>` 内，`_save_document_crops` 会按页号和坐标裁图，保存到引用指向的文件。`structured_to_markdown` 按模型输出顺序拼接块的 `content`；本例的两个图片块在表格块之后，因此裁图成功，仍显示在表外。[文档重建和裁图源码](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/document_crosspage.py) · [Markdown 模式提示词](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/prompts/document_markdown.txt)

## GlyphStack 的数据流

| 阶段 | 源码入口 | 处理 |
| --- | --- | --- |
| 采集 | [capture.py](../rsi_ocr/capture.py) 的 `record_table_images`、`Recorder.reserve` | 读取 PaddleX 对本张表实际生成的映射，把图保存为 `capture/crops/<sha256>.png`。并发请求通过本地请求头关联到具体裁图对象，避免两份像素相同的带编号裁图串图。转发给模型的请求体和保存的原始响应可照常回放。 |
| 规范化与择优 | [formats.py](../rsi_ocr/formats.py)、[mining.py](../rsi_ocr/mining.py)、[ce.py](../rsi_ocr/ce.py) | 将 OTSL 或 HTML 解析成单元格，保留行列跨度、文字和编号。HTML 的图片来源只有与本表已登记的路径匹配时才转成编号。已登记编号缺失或重复会记录在候选的 `image_token_errors`，自动择优和 CE 参考标签会跳过该候选。所有可解析候选都遗漏或重复图片时，进入待人工选模。 |
| 复核 | [review_app.py](../rsi_ocr/review_app.py)、[workbench.js](../rsi_ocr/review_ui/workbench.js) | 每个候选都按自己的单元格文本回填已登记编号，跨行、跨列和图文混排沿用原结构。浏览器向当前批次、样本、编号对应的接口取 PNG。服务端检查文件哈希，模型输出的外部图片 URL 不会作为图片地址加载。 |
| 标签与训练 | [table_images.py](../rsi_ocr/table_images.py)、[training.py](../rsi_ocr/training.py) | 已选择的含图表格额外导出 `rendered_html`，其中 PNG 以 data URL 内嵌。人工改选后，最终导出按改选结果重新回填。SFT 的 OTSL 答案及 GRPO 的参考表格保留编号，与实际输入裁图对应。 |

在 `capture/regions.jsonl` 的表格记录中，`table_images["[F2]"].source` 是 PaddleX 的原始资源名，`sha256` 指向同目录树的 PNG。编号只在当前表格内有意义。相同 PNG 按内容去重，含图样本的标识包含图片哈希，以便区分裁图相同、原图不同的表格。`production/evidence.jsonl` 保留各模型原始输出，`production/selected.jsonl` 保存自动选择，Studio 的最终标签导出会应用人工改选。训练清单也携带对应图片映射。

### 一条样本从识别到导出的实测

同一张样页经过实际采集代理、CPU 版面检测及 PaddleOCR-VL 1.6 CPU 推理，共得到一个表格区域和两个文字区域。表格的原始 OTSL 片段为 `<fcel>A-17<fcel>[F3]<fcel>Approved<nl><fcel>B-32<fcel>[F2]<fcel>Pending<nl><fcel>C-04<ecel><fcel>No sample<nl>`。

在 Chromium 中打开 Studio，第二行第二列的 `[F3]` 显示为咖啡，第三行第二列的 `[F2]` 显示为猫，第四行第二列为空。浏览器收到的两张 PNG 与原页检测框内的像素逐像素相同。再单独打开最终标签导出的 HTML，两个单元格均能离线加载图片。本次端到端验证使用单个 Paddle 候选；多候选改选和漏图筛选由回归测试覆盖。

## 样本中仍然缺图时怎么看

- **原页有图，采集记录没有映射。** 检查版面结果是否同时检测到表格和图片、图片框是否完全在表格内，以及短边像素是否达到上游阈值。旧批次如只保存了带编号的裁图，需要用原页重新采集才能补回图片。
- **有映射，某个候选却显示空格。** 对照该模型的 `raw`、`label` 和 `image_token_errors`。编号遗漏会使该格保持空白；若模型把两个编号写反，两张图仍会显示在各自转录的位置，需要对照原页复核。单凭编号完整性无法发现互换。
- **Studio 有图，下游只看到编号。** 文档展示读取 `rendered_html`，训练读取 `label`。前者可直接显示，后者可与带编号的模型输入逐格对照。

运行 `python -m unittest discover -s tests -p test_table_images.py -v` 可在无模型服务的环境下复查并发关联、图片损坏后的恢复、漏图候选筛选、合并格图文混排及人工改选导出。用实际批次复核时，打开「表格 → 查看完整表格」，逐格对照原页。

## 表尾的 Note、Legend 与合并单元格

同一块注释可能包含图例、多个编号和多行文字。GlyphStack 在候选规范化时检查模型实际读取的表格裁图。如果最下方区域有完整外框，能辨认出与正文相隔的横线，且区域内部没有分格线，就从正文网格推算注释起始行和跨列数。只有该位置的模型输出也以 Note、Legend 或中文注释标记开头时才还原。模型拆出的几行、同一行拆出的几个格，以及 HTML 闭合后紧随的纯文本注释，都可以回到同一个单元格。每份候选沿用自己的注释文字。详见[表注边框识别与回填](../rsi_ocr/table_notes.py)。

区域模型的原始响应保存在 `models.<模型>.raw`。发生修复时，该候选的 `note_cell_repair` 记录从零开始的行号与跨列数。Studio 在候选旁提示修复，评分、HTML 导出和 OTSL 训练标签均读取修复后的结构。没有足够边框证据的表格沿用模型原有结构；对于确有内部分隔线的注释区域，系统不会把多格强行合并。已完成的历史批次需要用区域识别记录重新运行挖掘阶段才能生成这些标签。

JESD209-6 表 4 的图例和五条 Note 在原页中共占一个跨 21 列的单元格。CPU 原始输出中，Paddle 拆成 11 行，OXR 拆成 2 行，Ovis 把文字写在表格外。用相同输出回放后，三份候选均得到一个跨 21 列的表注；OXR 和 Ovis 的注释文字在折叠空白后与 PDF 一致，Paddle 的注释仍含字符误读。表 18 的表注则跨 5 列，修复只作用于表注，正文表头仍按各模型的转录显示。

用修复后的候选再跑双教师家族纠错推荐，五张抽样表中仍为 0/5。该对照将 Jev 分数统一设为 1，用于单独检查家族门槛。表 19、75 原本就与 Paddle 一致。表 4、18、74 的两份教师标签仍分属两个各只有一票的组。表 4 的两个教师都把实际跨 17 个速率列的表头写成跨 16 列。因此，看自动 GT 比例时要区分「原标签已一致」和「有差异但未达成纠错共识」。针对后一类，可以在复核时优先检查叶表头与正文的列边界。

## 教师有分歧时核验原 PDF

从 PDF 导入的页面会记录源文件路径、页码和渲染 DPI。挖掘完成强教师复读后，仍无推荐纠错标签的表格难例进入原页核验。在 CE 模式下，已有正式 CE 标签的区域沿用该标签。核验重新渲染相同的页面区域，逐像素比对 PNG 或重现 PaddleX 的 JPEG 编码。两组线条提取参数均得到同一闭合网格后，程序用 PDF 文字层核对每一行的单元格数和逐格文字，包括空格子。逐行一致的候选可以按原页坐标回填跨度。多份候选都满足条件时，优先取需要调整格数最少的一份。[核验实现](../rsi_ocr/pdf_tables.py)

批次的 `production/pdf_table_candidates.jsonl` 记录尝试过的区域、来源模型、改动格数和核验标签；无法核验的记录带有 `needs_review` 和原因。Studio 在难例详情中显示「PDF 原页核验」，审核员可以对照裁图后采用并导出。该候选独立于教师票数，人工采用前不作为新的核验 GT 写入训练集。含图片、疑似上下标、原页无法复现和边框有歧义的区域交给复核。JESD209-6 的五表回放中，表 18 采用 OXR 后 47/47 格吻合。表 4 用原页校正 OXR 的 3 个格子后 170/170 格吻合。两项均按格坐标、跨度和文字与参考逐一比对。

已有批次可用以下命令核对单表。页码从 PDF 第一页起按 1 编号，四个坐标以左上角为原点、单位为 PDF 点。命令读取本地原 PDF 和原裁图，结果输出到终端。

```bash
rsi-ocr verify-pdf-table production/evidence.jsonl --case-id CASE_ID \
  --pdf document.pdf --page 42 --bbox 70 108 722 448
```

## 单元格里嵌入另一张表

![两层表格，右下单元格含独立的 Min/Max 子表](examples/nested-table.png)

合成样例的外表是两行两列，右下单元格中有一张带独立边框的两行两列子表。三套本地 CPU 权重读取同一张图，使用项目的区域表格提示词。PaddleOCR-VL 1.6 生成单层 OTSL；OXR-1.0 和 OvisOCR3 各生成一张单层 HTML 表。三者都读出了 Min、Max、10、20，重建后均为四行三列，没有表达子表属于哪个格子。这是单个样例的结构检验。

另外向三套官方后处理输入正确的嵌套结构，结果如下。

| 官方库与路径 | 已有正确的子表标记时 |
|---|---|
| PaddleX 的 OTSL 转 HTML | 将格内的字面 HTML 转义为文字；导出结构由单层网格和合并格组成。[转换源码](https://github.com/PaddlePaddle/PaddleX/blob/release/3.7/paddlex/inference/pipelines/paddleocr_vl/uilts.py) |
| OXR 的 HTML 导出 | 保留嵌套 HTML，在浏览器中可显示。转成 Markdown 时，测试中的父格和子格文字粘连，外表相邻单元格丢失。表内图片的回填只关联 Picture 块。[HTML 导出](https://github.com/SoMarkAI/OXR/blob/b2ee4ac12ed220bf7fefa74951babf0d3b05e766/oxr/pipeline/postprocess/table_postprocess.py) · [Markdown 转换](https://github.com/SoMarkAI/OXR/blob/b2ee4ac12ed220bf7fefa74951babf0d3b05e766/oxr/utils/table.py) |
| OvisOCR3 的单页 Markdown 与跨页回写 | 单页 Markdown 保留了测试的嵌套 HTML。跨页处理在替换原表片段时明确拒绝了嵌套表。[官方实现](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/main/document_crosspage.py) |

GlyphStack 现有 HTML 解析器在父单元格内再次遇到 `<table>` 时会报告格式无效；评分、GT 和训练都按单层网格表示。若要保留可编辑的子表，需要为父格保存子表节点，并在预览、评分和导出时遍历各层。只把子表保存成格内图片可以展示外观，不能提供子表的逐格 GT。[表格格式解析](../rsi_ocr/formats.py)
