# LaTeX 编译环境说明

## 一、环境概览

云原生开发环境基于 **Ubuntu 24.04 LTS**，已集成 **XeLaTeX** 编译工具链，支持 `.tex` 源文件编译生成 PDF，并内置**中英文混排**支持。

| 项目 | 版本 |
|------|------|
| 操作系统 | Ubuntu 24.04 LTS |
| TeX Live | 2023（Ubuntu 24.04 官方源，上游为 Debian 打包） |
| XeTeX 引擎 | 3.141592653-2.6-0.999995 |
| latexmk | 4.83 |

> **关于版本**：TeX Live 2023 是 Ubuntu 24.04 LTS 官方源提供的稳定版本。LaTeX 核心宏包（amsmath、ctex、booktabs 等）长期保持稳定，2023 版本完全满足日常学术写作需求。从 Dockerfile 构建时会自动安装 Ubuntu 24.04 源中的最新 TeX Live 包。

---

## 二、已安装包

### 核心包（5 个，约 500MB）

| 包名 | 用途 |
|------|------|
| `texlive-xetex` | XeTeX 引擎，支持 Unicode 编码与系统字体 |
| `texlive-latex-recommended` | LaTeX 核心宏包集（amsmath, booktabs, geometry 等） |
| `texlive-fonts-recommended` | 西文推荐字体（Computer Modern, URW Base35 等） |
| `texlive-lang-chinese` | 中文支持（ctex 文档类 + xeCJK 排版 + Fandol 字体族） |
| `latexmk` | 自动化编译工具（自动处理多次编译、交叉引用、参考文献） |

### 中文字体

| 字体名 | 类型 |
|--------|------|
| FandolSong | 宋体 |
| FandolHei | 黑体 |
| FandolKai | 楷体 |
| FandolFang | 仿宋 |

### 核心宏包

| 宏包 | 说明 |
|------|------|
| `ctexart` / `ctexbook` / `ctexrep` | 中文文档类 |
| `xeCJK` | XeLaTeX 中日韩排版引擎 |
| `amsmath` | 数学公式 |
| `booktabs` | 三线表 |
| `geometry` | 页面布局 |
| `graphicx` | 插图支持 |
| `hyperref` | 超链接 |

---

## 三、使用方法

### 单次编译

```bash
xelatex your-document.tex
```

### 自动化编译（推荐）

```bash
latexmk -xelatex your-document.tex
```

> `latexmk` 会自动检测引用变化，智能决定是否需要多次编译，省去手动多次运行 `xelatex` 的麻烦。

### 清理编译中间文件

```bash
latexmk -C    # 删除所有中间文件（.aux, .log, .out 等）
latexmk -c    # 仅删除中间文件，保留 PDF
```

---

## 四、中文文档示例

### 文章类

```latex
\documentclass{ctexart}
\title{论文标题}
\author{作者姓名}
\date{\today}
\begin{document}
\maketitle

\section{引言}
你好，世界！这是一段中文测试文本。

\section{数学公式}
\[ E = mc^2 \]

\end{document}
```

### 含摘要与参考文献

```latex
\documentclass{ctexart}
\usepackage[backend=biber]{biblatex}
\addbibresource{refs.bib}

\begin{document}

\begin{abstract}
本文讨论了...
\end{abstract}

\section{主要内容}
详见文献 \cite{example}。

\printbibliography

\end{document}
```

---

## 五、按需补充宏包

如果在编译时遇到 `xxx.sty not found` 错误，可以按需安装对应包：

```bash
# 安装 TeX Live 扩展宏包集（约 2-3 GB，涵盖大量宏包）
apt-get install -y texlive-latex-extra

# 安装 BibTeX 扩展样式
apt-get install -y texlive-bibtex-extra

# 安装扩展字体
apt-get install -y texlive-fonts-extra
```

常用补充场景：

| 缺失宏包 | 所属包 |
|----------|--------|
| `algorithm2e`, `minted`, `pgfplots` | `texlive-latex-extra` |
| `natbib`, `apacite` 等引用样式 | `texlive-bibtex-extra` |
| 特殊西文字体 | `texlive-fonts-extra` |

---

## 六、注意事项

1. **编译器**：使用 `xelatex` 而非 `pdflatex`，前者原生支持 Unicode 和系统字体，是中文文档的最佳选择。
2. **字体警告**：编译时可能看到 `Font "FandolSong-Regular" does not contain requested Script "CJK"` 的提示，这是正常现象，不影响 PDF 输出。
3. **PDF 预览**：容器内已安装 `mathematic.vscode-pdf` 扩展，编译完成后可直接在 code-server 中预览 PDF。
