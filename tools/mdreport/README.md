# mdreport

Markdown 报告导出工具。将 Markdown 源文件转换为 Word 文档，按指定模板的样式体系完成语义化排版，并可选导出 PDF。

## 快速开始

```bash
python tools/mdreport.py check report.md          # 结构检查
python tools/mdreport.py build report.md --pdf    # 导出 docx 与 pdf
```

输出文件与源文件同目录、同名，扩展名为 `.docx` / `.pdf`。

## 命令行接口

```
python tools/mdreport.py build  <input.md> [-o <output.docx>] [--pdf] [--rebuild-ref] [--profile <yaml>]
python tools/mdreport.py check  <input.md> [--profile <yaml>]
python tools/mdreport.py pdf    <input.docx>
python tools/mdreport.py styles [template.docx]
```

| 子命令 | 功能 | 输出 |
|---|---|---|
| `build` | 转换、样式后处理、XML 合法性校验 | `.docx`；指定 `--pdf` 时附带 PDF |
| `check` | 只读检查，不修改文件 | 汉字数、标题数、表格数、图片数、表题数及问题清单 |
| `pdf` | 已有 docx 转 PDF | `.pdf`，附带页数 |
| `styles` | 检查模板的必需样式 | 逐行输出 `✓/✗ 样式名 styleId` |

| 选项 | 适用命令 | 说明 |
|---|---|---|
| `-o, --output` | `build` | 输出路径；扩展名非 `.docx` 时自动修正。缺省为输入文件同名 `.docx` |
| `--pdf` | `build` | 转换完成后调用 LibreOffice 导出 PDF |
| `--rebuild-ref` | `build` | 强制从 `reference.source` 重新抽取参考文档 |
| `--profile` | 全部 | 指定配置文件，缺省为 `tools/profile.yaml` |

退出码：`0` 表示成功；`check` 在存在结构性错误时返回 `1`；`build` 失败时返回非零值并输出原因。

`build` 的行为约定：

- 中间文件 `_pandoc_<名称>.docx` 生成于源文件目录，流程结束后自动删除。
- 目标文件被 Word 占用时不会中断，输出自动改写为 `<名称>_导出.docx`。
- 结束前解析 `word/document.xml` 与 `word/styles.xml`；若 XML 非法，删除半成品并以错误退出，不产出不可打开的文件。

工具以脚本自身位置定位配置与模板，可在任意工作目录调用：

```bash
cd /path/to/anywhere
python /path/to/tools/mdreport.py build report.md
```

## 输入约定

源文档须满足以下约定。违反约定不会中断转换，但对应元素将按普通段落处理，样式不会生效。

| 元素 | 写作要求 | 违反后果 |
|---|---|---|
| 文档题目 | 首个 `#` 标题，全文仅一处 | 可能被误判为章节标题 |
| 章节标题 | 一级用 `##`，二级用 `###`，以此类推 | 样式层级与模板编号错位 |
| 正文 | 普通段落 | — |
| 表题 | 独立一行，以 `表 N` 开头，≤ 60 字，不含句号，紧邻表格上方 | 按普通正文处理；写在表格下方时由后处理自动上移 |
| 图题 | 写入图片替代文本，且图片独占一段：`![图 N　说明](path.png)` | 不生成题注样式，仅插入图片 |
| 图片 | 路径相对 Markdown 文件所在目录 | 转换失败或图片缺失 |
| 列表 | `-` 或 `1.` 标准语法 | — |

表题判定规则见 `profile.yaml` 的 `checks.table_caption_pattern`，`check` 子命令按同一规则校验。

## 样式映射

| Markdown 元素 | 目标样式 | 附加处理 |
|---|---|---|
| 首个 `#` | Title（标题） | 不参与章节编号 |
| `##` | heading 1（标题 1） | 由 heading 2 上移一级 |
| `###` | heading 2（标题 2） | 由 heading 3 上移一级 |
| 正文段落 | Body Text（正文文本） | 由 First Paragraph / Compact / Text Body 归位；保留首行缩进 |
| 列表项 | Body Text + 保留 `numPr` | 补充悬挂缩进 240 twips |
| `表 N　…` | Table Caption（表题） | 确保位于表格上方 |
| 图片 | Captioned Figure + Image Caption | 居中；超出 15.5 cm 时等比缩放 |
| 表格 | Table | 宽度 100%；无外框与竖线；表头下 1 pt 横线；表头加粗；单元格使用 Body Text 且首行不缩进；行内禁止分页；数据行不超过 10 行的表格整体不跨页 |
| 代码块 | Source Code | 外观由模板定义 |

## 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `pandoc 失败` 或找不到命令 | 未安装 pandoc 或不在 `PATH` | 安装后执行 `pandoc --version` 验证 |
| `缺少 pyyaml` | 未安装依赖 | `pip install pyyaml` |
| 输出文件名为 `*_导出.docx` | 目标文件正被 Word 打开 | 关闭 Word 后重新导出 |
| 标题层级与预期不符 | 源文档未按 `#` / `##` 约定书写 | 调整源文档，或将 `shift_headings` 设为 `false` |
| 表题未应用题注样式 | 非独立短行、含句号或超过 60 字 | 按 `表 N　标题` 格式独立成行，紧邻表格 |
| 图题未应用题注样式 | 题注未写入图片替代文本，或图片与文字同段 | 改为独占一段的 `![图 N　说明](path)` |
| LibreOffice 中表格列宽被重排、表头文字被拆分 | `layout: autofit` 触发排版软件重算 | 使用 `layout: fixed` |
| PDF 中正文首行缩进缺失 | LibreOffice 不识别 `firstLineChars` | 参考文档已补 `firstLine` 回退值；更换模板后执行 `--rebuild-ref` |
| `check` 报告表格上方无表题 | 该表为无编号的清单表 | 属预期提示；需要编号时补写表题 |
| `styles` 提示缺少某样式 | 模板不含该语义样式 | 更换模板，或在样板文档中补齐同名样式后重建参考文档 |

## 已知限制

- **不生成目录。** pandoc 写入的是 TOC 域，Word 首次打开为空白，需手动更新域；目录应由交付模板提供。
- **不处理封面、页眉与页码字段。** 页脚由模板的 `sectPr` 继承，其余部分依赖模板。
- **公式依赖 pandoc 的 OMML 转换**，字体与编号规则由模板决定。
- **不支持单元格合并。** Markdown 表格语法不具备该能力，需要合并时应在 Word 中另行处理。
- **列宽为启发式估算。** 基于字符宽度的近似值，内容极长或中英混排比例特殊时可能仍需人工微调。
- **表格样式依赖模板中的 `Table` 样式存在。** 缺失时 pandoc 回退为默认表格外观。

## 版本

当前版本 1.0。验证环境：Windows 11、Python 3.10.20、pandoc 3.12.1、LibreOffice 26.8。
