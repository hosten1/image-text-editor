# 图片文字编辑器 — 项目全量操作记录（会话交接文档）

> 目的：任何一个新会话读完这份文档，就能知道这个项目从哪来、本机怎么跑、已经改过什么、还剩什么待办、以及关键的设计取舍。
> 最后更新：2026-12-29（GMT+8，第九轮：按效果图改造真实页面 index.html / style.css / workspace.js / i18n.js，后端与 editor.js 未改）
> 仓库：`git@github.com:hosten1/image-text-editor.git`（`origin`，个人 fork）；原作者仓库为 `upstream` = `https://github.com/nikhilcherry/image-text-editor.git`

---

## 0. 一眼看懂现状

| 项目 | 状态 |
| --- | --- |
| 本地运行 | `./install.sh`（只需一次）→ `./run.sh`，UI 自动挑 5000/5001…（macOS 5000 常被 AirPlay 占用） |
| 默认端口 | Flask UI 5001（macOS 上 5000 被占用时自动切换），IOPaint 8080，ComfyUI 8188（可选） |
| 本机 Python | 系统 pyenv Python 3.12.3，**不要安装 Python 3.11**（用户明确要求） |
| 两个 venv | `venv_app`（Flask + RapidOCR + OpenCV 等）、`venv_iopaint`（IOPaint 1.6 + torch 2.6.0） |
| 修复引擎 | 默认 LaMa（CPU，约 3 秒/图）；本地 SD 1.5（MPS，约 40 秒/图，`IOPAINT_MODEL=sd-local ./run.sh`） |
| OCR | 本地 RapidOCR（离线、不需要 key、约 0.1 秒/图）；Tesseract / Groq / Gemini 仅作可选回退 |
| 界面 | 简体中文为默认，头部有“中文 / EN”实时切换，后端错误消息也双语 |
| 测试 | `PYTHONPATH=app venv_app/bin/python -m pytest -q` → 89 passed（+ 前端 `node tests/js/test_workspace_view_preview.js` 41 项视图回归） |
| 本地 SD 模型 | 软链接 `models/iopaint_cache/stable_diffusion/v1-5-pruned-emaonly.safetensors` → `/Users/lym/Documents/luoyongmeng/works/stable-diffusion-webui/models/Stable-diffusion/v1-5-pruned-emaonly.safetensors` |
| 最近提交 | 本轮：点选替换工作流 + 浅色三栏工作台 + 体检表测试用例驱动的字体状态/遮罩/渲染修复（见第 9 节）；之前：`3896bb1`（画面修复）← `fc12de1`（本地 OCR / 遮罩 / 字体匹配 / SD1.5）← `8aa5da3`（macOS 适配 + 汉化 + 语言切换） |

---

## 1. 最初的请求与完成情况（按时间顺序）

1. **macOS 上 `./run.sh` 报错、`./install.sh` 失败**
   - 原因：原脚本按 Linux 编写，依赖 `apt-get`、`nvidia-smi`、`wget`。
   - 处理：重写 `install.sh`、`run.sh`、`setup/*.sh` 为跨平台（`uname -s` 判断 Darwin/Linux）；macOS 用 Homebrew 但不强求 sudo；端口冲突自动换；`torch` 固定 `2.6.0` + `torchvision 0.21.0`（torch>=2.10 移除了 `torch.jit.load`，IOPaint 加载 LaMa 会崩）。
2. **“Python 3.11 不要安装，用我现有的 Python 版本”**
   - 已改为只检测现有 Python，不再创建或安装 3.11。
3. **汉化 UI**
   - `app/templates/index.html` 全面中文化，技术名词保留英文（LaMa / MAT / ZITS / IOPaint / ComfyUI）。
4. **加语言切换**
   - 新增 `app/static/js/i18n.js`（235 键中英字典、`t/setLang/getLang/applyI18n/onLangChange`，cookie + localStorage 持久化，默认中文）。
   - 新增 `app/i18n.py`（`current_lang()`、`tr(zh, en)`）；`app/app.py` 用 `_ERRORS` 表 + `_err(key, status, **kw)` 返回双语错误。
   - `editor.js` 65 处文案改走 `t()`；`index.html` 131+4+10+8+2 处 `data-i18n*` 标记；头部 `.lang-switch`（中文 / EN）。
5. **Git 远程**
   - `origin` 改为 SSH 地址 `git@github.com:hosten1/image-text-editor.git`（HTTPS 推送无缓存凭据会 `could not read Username`，本机 `~/.ssh/id_ed25519` 已认证 hosten1）。
   - 原作者仓库改名为 `upstream`；`master` 与 `macos` 分支已推送。
   - `.workbuddy-ai/` 通过 `.git/info/exclude` 仅在本机忽略，不提交。
6. **“效果连 tugaigai 的十分之一都不到；AI 识别文字更是不行”**
   - 定位原因：无 `.env`（无 GROQ/GEMINI key）、无 tesseract → 自动识别走 OpenCV 启发式（`method=solid`，OCR 全空）；查找替换总是 not_found；遮罩是整块矩形；字体匹配是整串 “AaBbCc” 对比；无文字特效。
   - 于是有下一轮优化（见第 2 节）。
7. **“开始优化，先用本地 OCR；SD1.5 模型在 /Users/lym/Documents/luoyongmeng/works/stable-diffusion-webui/models/Stable-diffusion/v1-5-pruned-emaonly.safetensors”** → 已完成（第 2 节）。
8. **“加载进来的图显示不对；自动识别乱七八糟；标记也跟原图没对齐”** → 已修复（第 3 节，提交 `3896bb1`）。
9. **当前请求（2026-12-25 16:43）**
   - 把做过的所有操作写进文档，换会话也能看懂；
   - 把用户给的参考网站保存到项目里；
   - 补充三个后续方向（**本轮只写入文档，不改功能**）：
     1. 页面设计参考 tugaigai 网站；
     2. 第二步不应强制“先修复背景”，应让用户选择要替换的文字，替换文字时自动定位位置并修复；
     3. 添加文字时能否自动识别字体、颜色、大小以及当前字体状态。

---

## 2. 第一轮优化：本地 OCR + 笔画遮罩 + 字形匹配 + 本地 SD1.5（提交 `fc12de1`）

### 2.1 新增 `app/local_ocr.py`（RapidOCR，离线）
- 依赖 `rapidocr-onnxruntime`（已装在 `venv_app`），返回 `poly + text + score`，约 0.1 s/图，中英文。
- `detect_lines(image)` → `[{text, bbox:[x0,y0,x1,y1], score, poly}]`，按 `(y, x)` 排序。
- `detect_words(image)`：把行内文字切成词。
  - 先用 `_TOKEN_RE` 分出拉丁词 / CJK 单字 / 标点，再按“是否有空白”分组。
  - 对每个行框用 `refine_box_to_mask` 做墨迹列投影得到横向 run，按最小间隙合并到组数；每个组内的多个 token 若 run 数匹配就直接用 run 边界，否则按 `_char_width` 比例切。
  - 实测 `examples/before.png`：`name [67,251,304,348]`、`:`、`imge [387,251,583,348]`。

### 2.2 新增 `app/mask_utils.py`（笔画级遮罩）
- `refine_box_to_mask(img_rgb, box, dilate=2, pad=2)`：
  1. 窗口内 Otsu 二值化；当两类均值差 ≥ 35、少数类占比 0.003–0.45 时，把离背景更远的一类当文字；
  2. 否则回退局部对比度（`|gray - GaussianBlur| > 35`）；
  3. `MORPH_OPEN 2x2` 去噪、限制在框内（允许 1px 溢出）；
  4. 墨迹占比 < 0.004 或 > 0.80 时退回整矩形；否则按 `dilate` 膨胀。
- `boxes_to_mask(img_rgb, boxes, dilate=2)` 合并多个框。
- 实测 `examples/before.png`：框内覆盖 26.4%、全图 4.0%；`sd_before.png` 框内 49.3%。

### 2.3 `app/auto_detector.py`
- `__init__` 创建 `LocalOCR()`。
- `detect()` 新增 **Stage 0 本地 OCR（优先）**：OCR 行框 + 文本直接作为结果，`method="localocr"`；OCR 无结果才走原有 solid/mser/gradient。
- OCR 框与文字**成对**过滤（`_box_ok`），避免滤掉框后标签错位（`3896bb1` 修复）。
- Groq 区域去重（IoU > 0.25 跳过）后追加。
- 遮罩改为 `boxes_to_mask(img, merged, dilate=2)`。
- 新增 `_iou` 静态方法。

### 2.4 `app/word_replace.py`
- 引入 `LocalOCR`，OCR 顺序改为 **local → tesseract → gemini**；`detected` 列表含 local_words。
- `_match_targets` 末尾新增“无空格拼接连续 token（同行垂直重叠 ≥ 50%）”匹配层，支持中文和 OCR 断词。
- `_refine(precise=True)` 输出笔画级 mask（`refine_box_to_mask`）。
- 后续修正：
  - `precise and not snap` 时（本地 OCR 词框）直接信任框，只做笔画遮罩；`snap=True`（Tesseract）才做墨迹吸附，避免彩色插画背景把框“吸”到整幅图。
  - 替换文字颜色改为使用采样到的原文字色（原来写死 `#000000`）。
  - 调用采样器时传 `ocr_hint=find`，让字体匹配只看这个词。

### 2.5 `app/font_sampler.py`
- 颜色判定：取离 mask 外背景色最远的一类为文字；再取离背景最远的 1/3 像素中位数。
- OCR 文本：优先整图 `detect_lines(source_path)` 里与 mask 重叠 ≥ 0.4 且宽度合理（≤ mask 宽×1.8）的行；否则对紧裁剪 `sample_out` 做 OCR；再不行用整图行文本。新增 `ocr_hint` 参数（词级替换直接传入要替换的词）。
- `_match_fonts(..., ocr_text, text_pixel_mask)` 重写为**逐字符字形匹配**：
  - `_split_char_cells` 用列投影把原文字 ink mask 切成每个字符的 cell；
  - `_render_char` 渲染单个字符，缩放后与 cell 算 IoU，取平均；
  - 长宽比差 > 2.2 记 0 分；没有 OCR 文本时返回 `[]`。
- 实测 `before.png`：`color #000000`、`size 133`、`ocr 'name : imge'`，top: ヒラギノ明朝 ProN 0.712 / NewYork 0.699 / Charter 0.683 / Baskerville 0.678 / Georgia 0.672（原来错配 Kannada MN 之类）；`sd_before.png`：`size 25`、bold、Verdana 0.807。采样耗时约 0.77 s。

### 2.6 本地 SD1.5 接入
排查过程（重要）：
- IOPaint 的 `scan_single_file_diffusion_models` 扫描 `XDG_CACHE_HOME/stable_diffusion/*.safetensors`，用 `get_sd_model_type` 判断模型类型：会调用 `StableDiffusionInpaintPipeline.from_single_file(..., num_in_channels=9)`；若抛 `ValueError: With local_files_only set to False, you must first locally save the tokenizer in the following path: 'openai/clip-vit-large-patch14'`，会被当成“非 sdxl 文件”忽略（日志 `Ignore non sdxl file`），然后尝试联网下载 → 失败。
- 网络约束：huggingface.co / github.com 直连不可达；PyPI、hf-mirror.com、gh-proxy.com 可用；环境有 `HTTP_PROXY=http://127.0.0.1:51631`。`huggingface_hub` 走 hf-mirror API 会 429。
- 解决：用 `curl` 直接从 `https://hf-mirror.com/openai/clip-vit-large-patch14/resolve/main/` 下载 6 个 tokenizer/配置文件（`vocab.json`、`merges.txt`、`tokenizer_config.json`、`special_tokens_map.json`、`config.json`、`preprocessor_config.json`，共约 1.5 MB）到：
  `models/iopaint_cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/dummy0000000000000000000000000000000000/`，并写 `refs/main` = 该 dummy sha。
  验证 `XDG_CACHE_HOME=... HF_HUB_OFFLINE=1 venv_iopaint/bin/python` 调 `scan_single_file_diffusion_models` → 返回 `v1-5-pruned-emaonly.safetensors ModelType.DIFFUSERS_SD`。
- 第二个坑：加载 SD 时会去下载 `CompVis/stable-diffusion-safety-checker` → 离线报错。启动必须带 `--disable-nsfw-checker`，并加 `--local-files-only` + `HF_HUB_OFFLINE=1`。
- 启动命令（`run.sh` 已封装）：
  ```bash
  IOPAINT_MODEL=sd-local ./run.sh
  # 等价于：
  XDG_CACHE_HOME="$PWD/models/iopaint_cache" HF_HUB_OFFLINE=1 \
  venv_iopaint/bin/iopaint start --model=v1-5-pruned-emaonly.safetensors \
    --port=8080 --host=127.0.0.1 --model-dir="$PWD/models/iopaint_cache" \
    --device=mps --disable-nsfw-checker --local-files-only
  ```
- 实测：MPS 20–25 步约 40 s/图；SD 1.5 base（4 通道）不是专用 inpainting，笔画遮罩会残留字形，所以 `app/inpaint.py` 对 SD 模型 **mask 额外膨胀 6px**（`_mask_to_b64(mask_path, ref_path, extra_dilate=6)`），默认 `sd_steps=25`、`sd_strength=1.0`、超时 300 s。
- `run.sh`：支持 `IOPAINT_MODEL=sd-local`（自动找 `models/iopaint_cache/stable_diffusion/*.safetensors` 第一个）或直接写 `xxx.safetensors`；本地 SD 时自动附加 `--disable-nsfw-checker --local-files-only` 并 `export HF_HUB_OFFLINE=1`。
- `app/app.py`：`/health` 返回 `sd_local: [本地 safetensors 文件名]`；`/api/inpaint` 透传 `negative_prompt / sd_steps / sd_strength / sd_guidance`。
- 前端：`modelSelect` 增加 `SD 1.5（本地模型）`（`id=modelSdLocal`，默认 hidden，按 `/health.sd_local` 显示并把 value 设为实际文件名）；SD 模式判断扩展为 `=== 'sd-inpainting' || endsWith('.safetensors')`；`i18n.js` 增加 `model.sd_local` 中英文。
- 新增 `setup/setup_local_sd.sh [path]`：找/接本地 checkpoint（默认搜索用户机器上的 SD WebUI 路径）→ 软链到 `models/iopaint_cache/stable_diffusion/` → curl 下载 CLIP tokenizer（幂等，已存在跳过）→ 提示启动命令。

### 2.7 本轮端到端验证
- `pytest -q` → 38 passed。
- 上传 `examples/before.png` → `/api/auto-detect`（`method=localocr`，1 个框 `[66,250,591,348]`，文本 `name : imge`）→ `/api/inpaint` SD 本地模型 39.9 s → `/api/replace-word`（lama）`name→title, imge→photo` 9.6 s 成功，regions 报告 `font=ヒラギノ明朝 ProN / NewYork`、位置字号贴合。
- 清理了测试临时文件；`git commit` → `fc12de1`；`git push origin master` 成功 `8aa5da3..fc12de1`。

---

## 3. 第二轮修复：加载图显示不对 / 识别框错位（提交 `3896bb1`）

用户截图：上传体检表后，画布上只显示图片左上角裁切的一部分，绿色识别框和红色遮罩全部对不上。

根因（前端坐标系问题，不是 OCR 问题）：
- `editor.js` 的 `loadImageToCanvas` 先把三个 canvas 缩到适应窗口的尺寸 `dw×dh`，却用 `ctxBase.drawImage(img, 0, 0)` 按原图尺寸画 → 只画出左上角一块；而识别框、遮罩按 `S.scale` 计算坐标，于是三者错位。

修复：
1. `loadImageToCanvas` 改 `ctxBase.drawImage(img, 0, 0, cvBase.width, cvBase.height)`。
2. `applyZoom` 缩放时同步重算 `AD.boxOverlays` 的 `left/top/width/height`（`x0*S.scale` 等）。
3. `/api/upload` 增加 `ImageOps.exif_transpose`，按 EXIF 校正手机照片方向，保证服务端像素与浏览器显示一致。
4. `auto_detector.detect` 把 OCR 框和文本成对过滤（新增静态 `_box_ok`，`_sanity_filter` 复用），标签不再串位。
- `node --check app/static/js/editor.js` 通过；pytest 38 passed；提交 `3896bb1` 已推送。
- 记忆文件 `.workbuddy-ai/memory/2026-12-25.md` 已追加记录。

---

## 4. 本机运行与配置备忘

### 4.1 启动 / 停止
```bash
cd /Users/lym/Documents/luoyongmeng/works/image-text-editor
./install.sh                 # 仅首次；macOS 跨平台脚本
./run.sh                     # 默认 LaMa（CPU，~3s/图），自动挑 5001 等端口
IOPAINT_MODEL=sd-local ./run.sh   # 使用本地 SD 1.5（MPS，~40s/图）
./stop.sh                    # 停止全部服务
```
- 日志：`temp/iopaint.log`、`temp/flask.log`、`temp/comfyui.log`。
- 模型缓存：`models/iopaint_cache/`（LaMa 等），`models/iopaint_cache/stable_diffusion/`（本地 SD checkpoint 软链），`models/iopaint_cache/huggingface/hub/`（CLIP tokenizer）。
- 环境变量：`IOPAINT_MODEL`、`IOPAINT_DEVICE=cuda|mps|cpu`、`IOPAINT_PORT`、`PORT`、`IOPAINT_URL`（Flask 默认 `http://127.0.0.1:8080`）、`MODELS_FOLDER`。
- `.env`（可选，不入库）：`GROQ_API_KEY`、`GEMINI_API_KEY`；没有 key 时全程走本地 OCR/RapidOCR 也能用。

### 4.2 为什么某些模型跑在 CPU
- IOPaint 1.6 `MPS_UNSUPPORT_MODELS = ["lama","ldm","zits","mat","fcf","cv2","manga"]`，明确强制 CPU；只有 SD 扩散模型走 MPS。
- `run.sh` 对 MPS + 上述模型会提示并切 CPU；若 MPS 启动失败会自动重试 CPU。

### 4.3 测试
```bash
source venv_app/bin/activate && python -m pytest -q   # 38 passed
```
- `tests/`：`test_auto_detector.py`（合并/裁剪/过小框）、`test_font_sampler.py`（serif/skew/字体名映射）、`test_text_overlay.py`（颜色解析）、`test_word_replace.py`（匹配规则）。
- 注意 Bash 工具里 `env` 会打印很长的 MCP 配置（含 token），不要整段输出 `env`。

### 4.4 涉及的关键文件
- 后端：`app/app.py`（路由/会话）、`app/inpaint.py`（IOPaint 客户端）、`app/local_ocr.py`、`app/mask_utils.py`、`app/auto_detector.py`、`app/word_replace.py`、`app/font_sampler.py`、`app/text_overlay.py`、`app/blender.py`、`app/tesseract_ocr.py`、`app/gemini_ocr.py`、`app/comfyui_client.py`、`app/batch_processor.py`、`app/i18n.py`。
- 前端：`app/templates/index.html`、`app/static/js/editor.js`、`app/static/js/i18n.js`、`app/static/css/style.css`。
- 脚本：`install.sh`、`run.sh`、`stop.sh`、`setup/*.sh`、`README.md`。
- 运行时目录（不入库）：`temp/`（会话文件 `temp/<session_id>/`）、`output/`（保存结果）。

---

## 5. 保存的参考网站（tugaigai / 图改改）

用户给的参考：`https://tugaigai.com/editor/?id=wAFubGFEVk`。已保存到仓库 `docs/reference/`：

| 文件 | 说明 |
| --- | --- |
| `docs/reference/tugaigai_editor.html` | 页面完整 HTML 快照（约 200 KB，Next.js 渲染后的 DOM，含文案与结构） |
| `docs/reference/tugaigai/screenshot_editor.png` | 无头 Edge 截图（1440×900），直观看到布局与配色 |
| `docs/reference/tugaigai/css/style_*.css` | 页面引用的 12 个 CSS 文件（已抓取保存） |

### 5.1 该站界面结构（从 HTML/截图/WebFetch 提取）
- 顶部栏：左「图改改 返回」，中间文件名（如“微信图片_…jpg”下拉），右「下载」「登录」。
- **左侧竖向工具栏**：调整 / 消除 / 添加 / 滤镜 / 文字 / AI；底部“快捷键”“反馈”。
  - 选中「文字」时，左边变成**识别出的文字列表**（每行：原文文本 + “手动编辑 | AI编辑 | 翻译”操作）。
- **中间画布**：图片居中显示，底部「对比」按钮、缩放比例（如 42%）与缩放条；文字区域有红框（被选中）。
- **右侧面板**（当前是「文字」工具）：
  - 顶部：“点击图中文字进行编辑 或” + 「＋ 文本框」。
  - **字体**：预设 / 本地字体 / 黑体 / 艺术字 / 手写 / 楷书 / 宋体 / 无衬线(英) / 衬线(英) / 艺术字(英) / 手写(英) / 等宽(英) / 其他；字体卡片（如 “Times New Roman 0123456789,.+-”“Arial 0123456789,.+-”）；「识别字体」「上传字体」「查找字体」。
  - **样式**：颜色（色块 + 取色器 + 透明棋盘）、大小（滑杆）、粗细（滑杆）、字距（滑杆）、透明度（滑杆）。
  - **格式**：B 粗体、I 斜体、U 下划线、S 删除线；对齐；行高。
  - **位置**：X、Y。
  - **原文字**：未选中文字时显示“未选中文字”；可编辑原文字。
  - **阴影**；**文字特效**。
- 视觉：浅色主题（白底、浅灰分割线、主色偏玫红 `#E8557A` / 深色文字 `#181818`），右侧面板分组用细横线 + 小标题；字体卡片式选择；左列表 + 中画布 + 右属性 三栏工作台。
- 思路差异：**该站是“先点选图中文字 → 直接原位编辑/重排”，不是我们现在的“先涂遮罩 → 修复背景 → 再手动加字”五步流程。**

---

## 6. 用户补充的三个后续方向（本轮仅记录，未改代码）

> 用户原话：“页面设计可以参考我给你的网站；为啥第二步一定要是修复背景，应该是用户选择那个文字要替换，然后再替换文字的时候自动定位位置然后修复；添加文字的时候能做到自动识别字体，颜色，大小，已经当前的字体状态不”

### 6.1 方向一：页面设计参考 tugaigai 网站
- 参考第 5 节：左侧工具/文字列表 + 中间画布 + 右侧属性面板的三栏工作台；浅色主题、玫红主色、字体卡片、滑杆样式、顶部文件名与下载按钮。
- 现有 `app/templates/index.html` / `style.css` 是深色 + 五步向导弹窗式；可逐步迁移为“工具切换 + 右侧属性面板”，同时保留中英文切换（i18n.js 的 `data-i18n` 机制）。
- 现有画布逻辑（`cvBase/cvMask/cvText` 三层 + `S.scale`）可以复用。

### 6.2 方向二：调整交互流程 —— 先选文字，再在替换时自动定位并修复
- 现状：Step 2「涂抹遮罩」→ Step 3「修复背景」（`/api/inpaint`）→ 弹窗输入新文字 → Step 4「添加文字」。
- 期望：第二步改为“**选择要替换的文字**”（点选识别到的文字框/列表项，可多选），输入替换文字后，后端**自动定位该文字区域 → 生成笔画级遮罩 → 修复背景（IOPaint）→ 按采样样式渲染新文字**，一步完成；不再要求用户先手工完成一次独立的“修复背景”。
- 可复用：`/api/replace-word`（`WordReplacer.replace`：本地 OCR → 匹配 → `_refine` 笔画遮罩 → inpaint → 采样字体 → 渲染混合）；`/api/auto-replace`（按框批量修复+渲染）。前端已有 `/api/auto-detect` 返回的 `boxes + ocr` 可用于点选。
- 需要的改动点（待实施时确认）：Step 导航精简/重排；`editor.js` 中 `goStep` 与面板显隐；点选框交互（画布点击命中 `AD.boxes`）；新增或改造后端接口（接受 `session_id + selected boxes/text`，返回结果图与采样信息）；保留手动涂抹作为兜底入口。

### 6.3 方向三：添加文字时自动识别字体、颜色、大小、当前字体状态
- 已有能力（本地、离线）：
  - `FontSampler.sample` 返回 `color / bg_color / font_size / bold / italic / is_serif / skew_angle / density / bbox / mask_bbox / best_family / matches / ocr_text`；其中 `best_family` 用逐字符字形 IoU 在所有系统字体中排序，返回前 5（`matches`）。
  - `editor.js` 有 `applySampleStyle()` / `renderSampleBox()` / `autoPlaceSampledText()`，会把采样结果填入 Step 4 表单（字体、颜色、字号、粗斜体、位置），并在文本参考框展示原文字裁剪与匹配字体。
  - 局限：`italic` 目前默认 False（仅 Groq 高置信度才置 True）；`bold` 用墨迹密度阈值 > 0.30；`font_size` ≈ 实际字高 × 1.25；字体匹配需要 OCR 文本，且只匹配已安装字体；没有下划线/删除线、字距、行高、旋转/倾斜、阴影、特效、描边的自动检测。
- 待完善方向：把“当前字体状态”识别完整（粗细分级、斜体、下划线/删除线、旋转/倾斜角、字距、行高、描边、阴影/特效、透明度）；在属性面板中显示置信度与候选字体列表供切换；对中文/艺术字补充匹配策略（如字形模板归一化、投影特征），并保留无 OCR 文本时的启发式兜底。

---

## 7. 已知限制与后续建议

- LaMa/MAT/ZITS 在 macOS 只能 CPU；SD1.5 base 在 MPS 约 40 s/图，且需要 mask 额外膨胀避免残字；真正的 SD inpainting checkpoint 效果更好。
- SD 本地模型依赖 `models/iopaint_cache/huggingface/hub/...clip-vit-large-patch14` 的 6 个文件；换机器要重新运行 `setup/setup_local_sd.sh`（需要能访问 hf-mirror 或 huggingface）。
- tesseract 在本机未安装（可选回退）；Groq/Gemini 未配置 key（可选）。
- 自动检测对复杂表单/密集小字仍可能漏检或误检；本次用户截图里的“识别乱七八糟”主因是前端画布绘制裁切导致的错位，已修（`3896bb1`）。
- 参考网站文件是公开页面的静态快照（HTML/CSS/截图），仅作设计与功能参考，未复制其业务代码；页面若更新需重新抓取。

---

## 8. 交接检查清单

1. 读第 0、6 节即可知道现状与待办。
2. 改代码前先 `git status`；本项目约定：改动完成后 `pytest -q` 必须 38+ 通过，再 commit 并 `git push origin master`。
3. 新会话开始时若需回忆细节，可查 `.workbuddy-ai/memory/2026-12-25.md`（按时间记录的每日日志）。
4. 若用户要求继续做三个后续方向：先确认是否动 UI（方向一）、是否重构步骤（方向二）；方向三可先只增强 `FontSampler` 输出与属性面板展示，不破坏现有接口字段。


---

## 9. 第三轮改造：点选替换工作流 + 字体状态识别修复 + 体检表测试用例（2026-12-28）

> 用户原话：“继续 改造 优化”；“@image#1:1798423420148.png 讲这个表格图作为 测试用例，关键信息已经隐藏”。
> 测试图片：`tests/assets/form_health_check.png`（518×680 RGB，手机拍打印的“某市…医院健康体检表”，关键信息已马赛克隐藏；蓝灰偏色/光照渐变/低对比/10–15px 宋体细笔画/整表倾斜约 +1°（表格线右端略低）/红章与红字“所查项目未见异常”）。

### 9.1 新主流程（替换旧的五步向导主入口）
- **上传 → 自动识别（`/api/auto-detect`，本地 RapidOCR，不调用 Groq）→ 左栏文字列表 + 画布 `.bbox-overlay` 可点击框 → 点选某处 → `/api/analyze-text` 自动采样字体状态 → 右栏属性面板编辑（字体/字号/粗细/斜体/下划线/删除线/字距/行高/旋转/描边/阴影/颜色/对齐）→ `cvText` 实时预览 → 点击“替换”`/api/replace-region`（自动把所选框转笔画级遮罩 → IOPaint LaMa 修复 → 按采样样式渲染新文字）**。
- 新文本框：`/api/add-text`（`source:"with_text"`，`fit_bbox` 自动适配）；手动涂抹模式：画布遮罩包围盒作为区域；撤销：`/api/undo-text`（删除 `with_text.png` 回退到 `inpainted.png`/`source.png`）；保存：`/api/save`。
- 前端新增 `app/static/js/workspace.js`（WS 状态、`setMode`、`detectText`、`_drawOverlays`/`selectRegion`/`analyzeRegion`、属性面板 `showPropEditor/syncPropsToUI/onPropInput/setWeight/toggleFmt/setAlign/chooseMatchFont`、`renderPreview()`、`applyReplace()`、`_applyNewTextBox()`、手动涂抹、撤销、对比、保存/下载；导出到 window 覆盖 `editor.js` 同名函数，`editor.js` 保留旧逻辑并补 DOM 空值守卫）。`index.html` 改为浅色三栏工作台（左：`#wsReplacePane` 列表 + 模式切换；中：`#canvasWrapper/#canvasStack/#zoomControls`；右：`#wsProps` 属性面板）；`i18n.js` 新增 `ws.* / prop.* / mask.* / state.*` 键。
- `workspace.js` 中 `applyReplace` 的 `source` 由 `'source'` 改为 `'current'`，后端 `/api/replace-region` 默认 `"current"`（优先 `with_text.png`→`inpainted.png`→`source.png`），连续替换多处不再互相覆盖。

### 9.2 体检表测试暴露的问题与修复

**问题 A：识别框含表格线 → 字体状态全错**
- 现象：`FontSampler.sample` 用 mask 内 Otsu 分出的“文字像素”里混入 1px 表格线，导致 `actual_text_h` 虚高 → `font_size = ink_h × 1.25` 得到 31–33px（真实 13–20px）；`shear_angle` 报 -47°/+43° → `italic=True` 误报；`rotation` 报 ±2–4°；`_match_fonts` 无字形覆盖过滤，选到 `SFArabic/SFCamera/Apple Braille/KohinoorGujarati/Trattatello` 等无中文字形的字体。
- 修复（`app/font_sampler.py`）：
  - 新增 `@staticmethod _clean_text_mask(mask)`：8-连通域按 `line_kind` 判线（横线 `(hh<=3 and ww>=max(8,3*hh)) or (hh<=5 and ww>=12 and fill<=0.80 and ww>=4*hh)`，竖线对称；`fill=area/(w*h)`）；**非线状且面积 >2 的连通域 <2 个时直接原样返回**（保护单字“一”/纯线场景）；由非线连通域算行/列墨量主带（阈值 15% 峰值，间隙 ≤2 合并取最大带）；删除位于文字带外的线状连通域；保留像素 < max(12, 35% 原墨) 时回退原 mask；保持输入 dtype/数值约定（bool→bool，0/255→0/255）。
  - 字号：`_estimate_font_size(text, ink_w, ink_h)` —— CJK 字形约占 0.90em 高、1.0em 宽；拉丁约 0.70em 高、0.56em 宽；多字符优先用宽度估计 `(w+0.10*h)/adv`，单字形取 `min(width/0.95, height/0.90)`；无 OCR 文本用 `median(h/0.88, w/0.9)`；夹在 8–400。体检表实测：姓名 15、女 19、陕西西安 17、130/90mmHg 10、58kg 11、血常规… 15、所查项目… 12、医院健康体检表 17、体检结论 13（旧值 30–33）。
  - 斜体：`_estimate_shear_ex(mask)` 投影方差法（s∈[-0.45,0.45] step 0.015 剪切后列投影 `sum(col²)/sum(col)` 与 s≈0 基线比得 `conf`），`sample()` 中 `italic = deg>5 and conf >= (0.08 多字符 / 0.20 单字符)`，否则 `shear_deg=0`。实测：真实斜体字体（Times New Roman Italic/Georgia Italic/Arial Italic/Verdana Italic）conf 0.11–0.36、角度 11–14°；体检表全部框 conf≈0 → `italic=False`；`_estimate_shear()` 保留为兼容包装（conf<0.05 返回 0）。
  - 旋转：`_estimate_rotation(mask, text="")` 仅对长行（墨迹宽 ≥40px 且非空字符 ≥3）估计，角度扫描 -8..8 step 0.5 用行投影平方和，要求 gain ≥ 0.35 且 |角度|≥1.5°，否则 0；约定与 overlay/canvas 一致（**正值 = 顺时针倾斜**，因为 overlay `layer.rotate(-rot)`、canvas `ctx.rotate(+rot)`）；体检表全部框 `rotation=0`。
  - 字体覆盖过滤：`_font_coverage(path)` 用 fontTools `TTFont/TTCollection(lazy=True).getBestCmap()` 生成每 face 的 8KB BMP 位集 + 非 BMP 集合，实例级缓存（全量 370 字体约 1s，之后命中缓存）；`_face_index(path, text, bold)` 剔除不覆盖 OCR 非空白字符的字体（`LastResort` 显式排除；TTCollection 1 面及以上逐个校验），并给 TTC 选面打分（SC/GB/STSong 优先、TC/Interface 降权、regular vs bold）；`_match_fonts` 用 `ImageFont.truetype(path, size, index=face_idx)` 渲染；CJK 文本额外对真正中文字体 +0.08、对 Arial Unicode/NISC18030 -0.05。无 fontTools 时降级不崩（不过滤）。
  - 体检表实测 `best_family`：姓名→Hiragino Sans GB、女→STHeiti Medium、陕西西安→STHeiti Light、血常规…→Songti、所查项目…→Songti、医院健康体检表→STHeiti Medium、体检结论→STHeiti Medium；`130/90mmllg`/`58kg` 仍为拉丁字体 SFNS/AppleMyungjo（字体形状接近，可接受）。
  - 其他：`sample()` 里 Otsu 阈值段简化为单次 `cv2.threshold`（删掉三个未使用变量）；`_detect_decorations` 返回 Python bool；`_pick_default_family(is_serif, text="")` 对 CJK 文本优先 `Songti/STSong/Hiragino Sans GB/STHeiti/PingFang/Arial Unicode/Noto CJK`。

**问题 B：`text_overlay` 自动适配字号溢出 + 非中文字体渲染豆腐块**
- 现象：63×25 框渲染“西安市”`_fit_size` 给出 19–20px（曾是 33px 当字体无中文时），且 `font.getbbox()` 含 ascend/descend 高度、tracking 与 `_draw_spaced` 不一致；`_find_font` 只看 family 子串，选中 `KohinoorGujarati` 等无中文字形的字体渲染成空框。
- 修复（`app/text_overlay.py`）：
  - `_fit_size` 改为**真实渲染墨迹 bbox 二分**（逐字符 `draw.text` + `textlength` 推进 + 固定 px `letter_spacing`，与 `_draw_spaced` 完全一致；多行按 `line_height`）；`margin=0.95` 预算。
  - `_face_info(path)`（fontTools 读取每个 face 的 family/style/weight/italic + 8KB cmap 位集，实例级缓存 `_face_cache`）；`_face_covers(face, cps)`；`_find_font(family, bold, italic, size, text="")` 先匹配请求 family（精确优先、子串次之），再按脚本回退 `CJK_FALLBACK_FAMILIES = [Songti, STSong, Hiragino Sans GB, STHeiti Medium, STHeiti Light, PingFang SC, PingFang, Heiti SC, Arial Unicode, Noto…, Microsoft YaHei, SimSun, SimHei, WenQuanYi]` / `LATIN_FALLBACK_FAMILIES = [Arial, Helvetica, Helvetica Neue, HelveticaNeue, Liberation Sans, DejaVu Sans]`；对每个候选按 glyph 覆盖过滤、weight/slant 打分、CJK 时 SC/STSong/GB +3、TC -2、Interface -6；最终 `ImageFont.truetype(path, size, index=face_index)`。`_load_font(family, size, bold, italic, text="")` 缓存键含 text。
  - `add_text` 在 `fit_bbox` 模式把渲染墨迹块在框内**垂直居中**（`multiline_textbbox` 取 ink_top/ink_bot，`py = box_y + (boxH-inkH)/2 - ink_top`；水平仍按 `align`，`bxw` 用框宽）。实测“西安市”渲染墨迹 59×19，位于 63×25 框内 y 154–172（框 152–177）；“男”23px。
  - `workspace.js renderPreview()`：字体栈加 CJK 回退（`"Songti SC","Songti","STSong","Hiragino Sans GB","PingFang SC","Heiti SC","STHeiti","Microsoft YaHei","Noto Sans CJK SC",sans-serif`），两处 `ctxText.font` 统一走 `fontStack(p.font_family)`。

**问题 C：`mask_utils.refine_box_to_mask` 旧版退化整矩形**（上一轮已改，此处补记）
- 改为双极性局部背景归一（形态学闭/开估计纸张背景 + 高斯）→ 各自 Otsu → 在原始灰度上校验（墨迹中位 vs 背景中位差 ≥22、p85-p15 ≤95、墨迹/背景像素各 ≥15）→ 通过者按“墨迹为少数类”排序取最优 → 连通域面积 ≥3 去噪（不再用 2×2 开运算，保 1px 细笔画）→ 覆盖度不在 [0.015, 0.88] 或无可靠极性时回退填充矩形。体检表 12 个框 dil=0 frac 0.11–0.25、dil=2 0.53–0.80。合成白字/黑字极性、空白区回落矩形、单字保护均有测试。

### 9.3 端到端验证（体检表）
- `tests/assets/form_health_check.png` → 上传 → `/api/auto-detect`（40 框）→ `/api/analyze-text`（陕西西安 size 17 / italic False / rotation 0 / STHeiti Light；女 19 / STHeiti Medium；结论 12 / Songti）→ 连续 `/api/replace-region`：**女→男**（STHeiti Medium，23px，位置/颜色/底纹融合良好）、**陕西西安→西安市**（STHeiti Light，20px，墨迹 59×19 居中于框内）、**所查项目来见异常→所查项目未见异常**（Songti 12px，红章/斜盖章区域修复后仍可读，颜色偏红为采样自红章像素的 `#957e9a`，属预期采样行为）。
- 仍存在的已知限制：RapidOCR 把 `130/90mmHg` 认成 `130/90mmllg`、`所查项目未见异常` 认成 `来见异常`（OCR 模型精度，不在本轮范围）；红章区域遮罩会连带盖掉部分红字，inpaint 后颜色变浅。

### 9.4 新增测试 `tests/test_font_state.py`（28 项，全量 66 passed）
- `mask_utils`：暗字/亮字极性、间隙保持笔画级、均匀区域回落矩形、细笔画保留。
- `FontSampler._clean_text_mask`：单字“一”不动、横线/竖线剔除、bool dtype 保持、微小 mask 不变。
- `_estimate_font_size`：CJK 宽度法、拉丁宽度法、空文本兜底。
- `_estimate_shear_ex/_estimate_shear`：正体低 conf→0、斜体（shear -0.22）conf≥0.08 且 >5°、小 mask 返回 0。
- `_estimate_rotation`：短框 0、直行 0、6° 倾斜识别为负值（顺时针约定）。
- `_estimate_weight` 阈值、`_detect_decorations` 下划线、`_face_index` 对拉丁字体返回 None/对 Songti 有效、`TextOverlay._fit_size` 63×25 框“西安市”8–22px 且墨迹不超框、letter_spacing 增大时 size 不增、`_load_font` 对 KohinoorGujarati+中文回退到可渲染字形、`add_text` auto-fit 墨迹落在框内、体检表资产回归（掩码非矩形、size 10–22、italic False、rotation≈0、matches 含中文候选）。

### 9.5 交接要点（本轮未提交前先看这里）
- 改动文件：`app/mask_utils.py`、`app/font_sampler.py`、`app/text_overlay.py`、`app/app.py`、`app/inpaint.py`、`app/static/css/style.css`、`app/static/js/editor.js`、`app/static/js/i18n.js`、`app/static/js/workspace.js`(新)、`app/templates/index.html`、`tests/test_font_state.py`(新)、`tests/assets/form_health_check.png`(新测试用例)。
- 约定：改完 `node --check app/static/js/editor.js app/static/js/workspace.js app/static/js/i18n.js`；`source venv_app/bin/activate && python -m pytest -q`（66 passed 基线）；`git commit` 并 `git push origin master`。
- 注意：`tests/test_font_state.py` 里 `tmp_path` 在本机 pytest 环境会触发沙箱目录 mkdir 冲突，已改用 `tempfile.mkdtemp`；新增测试不要用 pytest 的 `tmp_path` fixture。

## 10. 第四轮修复：替换后效果不佳（LaMa 鬼影 / 字号偏大 / 印章框假下划线）（2026-12-28）

> 用户原话：“先提交哦；貌似替换文字后的效果不是很好”。上一轮提交 `c2e3e09` 之后，本轮全部改动集中解决“替换后看着不对”的三类现象：底图留鬼影残字、新字比周围大一号、盖章区凭空多出下划线/字重偏粗。

### 10.1 根因定位（先做实验，不猜）
- **LaMa 鬼影**：在 1280×1706 的真实表单上，对 `130/90mmHg` 框 `[317,694,490,726]` 实测：
  - `refine_box_to_mask(dilate=2)` 的覆盖率 cov≈0.59–0.64 超过 `RECT_FALLBACK_FRAC=0.60`，实际走的是“整框矩形回退”——`region_mask.png` 就是整块矩形；
  - 对同一块矩形，dilate=2..6 的 mask 送进 IOPaint 后**输出逐字节相同**：IOPaint 的 `hd_strategy="Crop"` 会按 mask 的轮廓包围盒裁剪、在内部做 padding 推理再整块贴回，mask 细节被忽略、只要包围盒相近结果就一样；
  - 结论：靠调 `dilate`/`pad`/矩形形状救不了 LaMa；文档/表单这类**平坦纸面**根本不该走生成模型。
- **字号偏大**：采样字号（30–35）本来接近真实，但 `add_text(auto_fit=True)` 与前端 `renderPreview` 的 auto-fit 会把文字**放大**填满 OCR 框（框中带 padding），实际渲染成 36–41px，比原字大 15–20% 并贴到表格线。
- **盖章区假下划线/字重 700**：红章“所查项目未见异常”的矩形红框被 `refine_box_to_mask` 判成整框（cov=1.0），`sample()` 把红框底边当成了下划线（行覆盖率 ≥0.55），左右竖框拉高了 density（0.30→weight 700），取色也偏紫（`#937c98`）。

### 10.2 修复 A：平坦纸面直接拟合填充（`app/mask_utils.py` + `/api/replace-region`）
- 新增 `_fill_mask_from_box(img, box, grow, protect_rules)`：以 `grow = clamp(round(box_h*0.16), 2, 8)` 外扩的矩形为填充区（印刷字形常探出 OCR 紧框 2–6px），并减去 `keep_rules_crossing_box(detect_form_rules(...))` 的穿框表格线。
- 新增 `paper_surface_fill(img_rgb, mask, margin=40, deg=2)`：对框周围未遮罩、且非彩色墨迹（`_colored_ink`）的纸面像素做二次多项式曲面拟合（`[1,u,v,u²,uv,v²]`，3 轮 MAD 鲁棒剔除离群点），把拟合面填进遮罩像素。返回 `(filled_rgb, stats)`；若拟合残差 `rms > PAPER_FILL_MAX_RMS(4.0)` 或 `p95 > PAPER_FILL_MAX_P95(9.0)` 判为 `not_flat`，返回 `None` 交给 IOPaint。
- 新增 `paper_fill_for_box(...)` 包装（返回 `(filled, used_mask, stats)`）。
- `app/app.py` `/api/replace-region` 第 3 步：先 `paper_fill_for_box`，成功则 `inpainted.png = 拟合结果`（不调 IOPaint，实测 ≈10–45ms），失败才回退 `iopaint.inpaint`。`region_mask.png` 在成功后保存的是实际填充掩膜，便于排查。
- 实测（1280 表单）：所有框 rms 0.5–2.9 / p95 1.0–4.6，10 个框替换后肉眼无鬼影、无残字、表格线完整；合成噪声图 rms 4.8 / p95 9.5、正弦纹理图 rms 10.0 → 被正确拒绝并走 LaMa。

### 10.3 修复 B：字体识别改为逐字滑窗 NCC（`app/font_sampler.py`）
- 旧 `_match_fonts`（28×28 归一化软 IoU + 连通域/等分切字）区分力差，印刷宋体常被判成 STHeiti/Hiragino，拉丁文本被 Andale Mono/Menlo 抢走；旧切字 helper（`_split_char_cells`/`_split_equal_cells`/`_norm_glyph`/`_render_char`）**已删除**。
- 新实现：
  - 候选字体：CJK 文本用 `self._face_index(path, text)` 过滤（真正覆盖该文本的字体，通常 5–10 个）；拉丁文本用精选白名单 `LATIN_FONT_CANDIDATES`（Times New Roman/Times/Georgia/Palatino/Baskerville/Garamond/Book Antiqua/Cambria/Constantia/Iowan Old Style/Arial/Arial Narrow/Helvetica/Helvetica Neue/Verdana/Tahoma/Trebuchet MS/Calibri/Avenir/Avenir Next/Courier New/Menlo/Monaco/Andale Mono/Courier，**精确名小写匹配**）；排除 symbol/emoji/stix/math 等装饰字体。
  - 打分 `_slide_glyph_score`：对每个字符，把候选字体在 3× 参考字号渲染成 float alpha glyph（`_glyph_alpha`：`ImageFont.truetype(path, size, index)`，L 画布，`>0.12` 紧裁，`GaussianBlur σ=0.8`），在墨迹 alpha 覆盖率图 `A`（`sample()` 传入的 `ink_alpha`，紧裁到一个墨迹 bbox）上用 `cv2.matchTemplate(A, glyph, TM_CCOEFF_NORMED).max()` 取最佳位置；字号阶梯 `font_size*(0.72,0.80,0.88,0.95,1.0,1.05,1.10)`，逐字取最优，再对字符平均。最多取前 8 个非空字符。
  - CJK 分数校正：名字含 song/heiti/hiragino/pingfang/kaiti/fangsong/noto cjk/stheiti/stson → **+0.04**；arial unicode/nisc18030/lastresort → **−0.06**。
  - `sample()` 把 `ink_alpha=alpha` 传给 `_match_fonts`；匹配到后 `is_serif = _family_is_serif(best_family, is_serif)`（新增：名字含 song/stson/ming/times/georgia/palatino/baskerville/garamond/cambria/constantia/serif/roman/antiqua 且不含 sans/gothic/heiti → True；含 heiti/stheiti/hiragino sans/pingfang/gothic/sans/arial/helvetica/verdana/tahoma/menlo/monaco/courier/andale → False；否则沿用启发式）。
- 1280 表单实测：女/张三/陕西西安/血常规/房性心律/心肺/结论/姓名 → **Songti**（0.82–0.89），标题与体检时间 → **STHeiti Medium**（0.79–0.85），130/90mmHg → Baskerville 0.875、169cm → Baskerville 0.853、58kg → Georgia 0.754；`is_serif` 宋/黑分离正确。518 资产 `陕西西安` 仍 10–22px、matches 含 song/heiti/hiragino（测试保持通过）。

### 10.4 修复 C：auto-fit 只缩不放（`app/text_overlay.py` + `app/static/js/workspace.js`）
- `add_text` 的 `fit_bbox` 分支：`fitted = _fit_size(...)`，再用 `min(fitted, round(font_size*1.05))` 封顶——长文本仍可缩小，但绝不因 OCR 框带 padding 而放大；前端 `renderPreview` 的 auto-fit 系数同样加 `Math.min(..., 1.05)` 上限。
- 效果：张三→李四 30→36（原 40），陕西西安→西安市 41→36，血常规 40→36，与周围原字大小一致。

### 10.5 修复 D：剥离印章框/文本框（`app/font_sampler.py`）
- 新增 `@staticmethod _strip_box_frame(mask)`：在墨迹紧裁 bbox 上按行/列覆盖率从四边向内剥离连续高覆盖线（阈值 0.55，逐行/逐列直到跌破），即“红章矩形框 / 文本框线 / 下划线框”；若剥离后剩余墨迹 <60 px 或 < 原墨 45% 则放弃（保护单字与真实下划线文本）。`sample()` 在 `_clean_text_mask` 之后调用它，再取色/算 density/装饰检测。
- 同时修 `_detect_decorations`：行覆盖率的分母由 crop 宽改为**墨迹宽**（`iw`），避免宽 crop 里短文字行永远达不到 0.55 阈值（也避免印章框被误判）。
- 实测：所查项目未见异常 `underline=False`、weight 700→500、density 0.30→0.26；体检时间/性别/心电图/体检专用章均无误报下划线。盖章字取色仍为红章油墨色（`#927c98`，因原字本身就是红章印泥），属预期。

### 10.6 端到端验证（1280×1706 表单，`/api/replace-region` 连续替换）
- 女→男、张三→李四、陕西西安→西安市、130/90mmHg→125/76mmHg、血常规未见明显异常→血常规大致正常、房性心律→窦性心律、心肺隔未见明显异常→心肺未见异常、体检时间 1月1日→1月5日：8 处全部 200，字体/大小/颜色与原文一致，无鬼影，表格线完好；红章/印章区未被误改。
- 518×680 资产：陕西西安→西安市（STHeiti Light 13px，与周边一致）。
- 单次 replace-region 端到端 ≈2.3s（其中采样字体匹配为主，IOPaint 已不参与平坦纸面）。

### 10.7 测试与交接
- `tests/test_font_state.py` 新增 6 项（共 71 passed）：`test_paper_fill_removes_ink_on_flat_paper`、`test_paper_fill_rejects_textured_photo`、`test_strip_box_frame_removes_frame_keeps_glyphs`、`test_strip_box_frame_keeps_plain_text_untouched`、`test_add_text_auto_fit_does_not_grow_beyond_requested_size`（+ 原 66 项）。
- 改动文件：`app/mask_utils.py`（纸面填充）、`app/font_sampler.py`（新 _match_fonts / _strip_box_frame / _family_is_serif / 删死代码）、`app/app.py`（replace-region 纸面填充优先）、`app/text_overlay.py`（auto-fit 上限）、`app/static/js/workspace.js`（预览 auto-fit 上限）、`tests/test_font_state.py`。
- 未改：`/api/inpaint`、`/api/auto-replace`、`/api/batch/process`、`word_replace.py` 仍全部走 IOPaint（后续可按同样思路接纸面填充）。

---

## 11. 替换后的两种查看模式（预览替换效果 / 显示原文字）

### 11.1 需求与旧实现缺陷
- 需求：替换文字后，界面要能一键在「预览替换后的整体效果」与「显示原来的文字（原图）」之间切换，方便肉眼核对替换得好不好。
- 旧实现是底栏一个 `#btnCompare`「对比」按钮 + `workspace.js: toggleCompare()`，存在三个问题：
  1. 切换时把 `S.urls.current` 改成 `S.urls.source`，污染了后续 `applyReplace()` 压栈的 undo 快照（会把原图当成“替换前”存进去）以及连续替换的 source 语义；
  2. 每次切换都重走 `reloadBase()` 加载整图，没有状态区分；
  3. 只有“对比”一个语义模糊的开关，且未替换前也能点，用户看不出“预览结果”与“原文字”是两个明确功能。

### 11.2 新实现
- `app/templates/index.html` 底栏 `#zoomControls`：把 `#btnCompare` 换成按钮组 `#viewSwitch`：
  - `#btnViewResult` 「👁 预览替换效果」→ `setViewMode('result')`
  - `#btnViewOriginal` 「🖼 显示原文字」→ `setViewMode('original')`
- `app/static/js/workspace.js`：
  - 新增状态 `WS.viewMode: 'result' | 'original'`（保留 `WS.compare` 作兼容镜像）。
  - `_hasReplacement()`（`S.urls.withText` 存在或存在 `status==='applied'` 的 region）、`_viewUrl()`（original → `S.urls.source`；result → `S.urls.withText || S.urls.current || S.urls.source`）。
  - `_syncViewButtons()`：按钮 active / `aria-pressed` / disabled 同步；无替换结果时「显示原文字」禁用并弹 `ws.no_replacement`。
  - `_applyViewMode()`：写 `S.viewUrl = _viewUrl()`，仅在 URL 变化时调 `reloadBase()`；original 时 `_hideOverlays(true)` 隐藏识别框、`renderPreview()` 清空 `cvText` 实时预览层；result 时恢复。
  - `setViewMode(mode)`（新导出）；`toggleCompare()` 保留为兼容包装，改为 `setViewMode` 取反。
  - **绝不改写 `S.urls.current`**：切换只改 `S.viewUrl`，undo 快照、连续 replace 的 `source:'current'` 语义不受影响。
  - `applyReplace()` / `_applyNewTextBox()` / `undoStep()`（两条分支）成功后统一 `WS.viewMode = 'result'` 再 `_applyViewMode()`；编辑属性（`onPropInput`/`setWeight`/`toggleFmt`/`setAlign`/`chooseMatchFont`）、`selectRegion()`、`startAddTextBox()` 都先 `_ensureResultView()` 自动回到结果视图（在 original 下编辑样式能立刻看到实时预览）。
  - `_drawOverlays()` 末尾：若当前是 original 视图则重新隐藏新画的框。
  - `onSessionReady` / `onSessionReset` 重置 `viewMode` 与 `S.viewUrl`，并 `_syncViewButtons()`；`refreshI18n()` 改为 `_syncViewButtons()`（按钮文案走 `data-i18n`）。
- `app/static/js/editor.js`：
  - `S.viewUrl` 新字段（默认 null），`loadImageToCanvas(url)` 成功后写 `S.viewUrl = url`；`reloadBase()` 改为读 `S.viewUrl || S.urls.current`，并加 `_reloadBaseSeq` 序号防快速切换时旧图晚到覆盖新图。
  - `startOver()` 清空 `S.viewUrl`；旧 `showComparison()` 同步写 `S.viewUrl = url`。
  - `applyZoom()` / `zoomFit()` / `resizeCanvases` 都走 `reloadBase()`，因此缩放 / 适应窗口 / 改变窗口大小后仍保持当前查看模式。
- `app/static/js/i18n.js`：新增 zh/en 键 `ws.view_result`、`ws.view_original`、`ws.view_result_tip`、`ws.view_original_tip`、`ws.no_replacement`（复用已有 `ws.original`/`ws.edited` 不在按钮上）。
- `app/static/css/style.css`：新增 `.pill-btn.active`、`.pill-btn.active:hover`、`.pill-btn:disabled`、`.ws-view-switch` 布局。

### 11.3 验证
- `node --check` 三个 JS 通过；`pytest` 71 passed（后端未改）。
- 无头 DOM 模拟脚本（`/tmp/test_view_toggle.js`，未入库）验证 12 项：初始 result、切 original（按钮 active 正确、`S.urls.current` 不变、`S.viewUrl` 指向 source、`reloadBase` 只调一次、`WS.compare` 镜像）、切回 result、original 下编辑样式自动回 result、`toggleCompare` 兼容、未替换时拒绝切 original 并 toast、reset 清 `viewUrl` 且禁用原文字按钮 → 全部通过。
- Flask `test_client`：`GET /` 200 且包含两个新按钮与文案；三个静态资源 200。

---

## 12. 第五轮修复：替换后「50」字形明显不对（半角等宽字格 cell-fit）（2026-12-28）

### 12.1 用户反馈与根因
- 用户反馈：“看你测试 的替换 那个 50字体明显不对。。”——把 `130/90mmHg` 替换成 `110/50mmHg` 后，`50`（以及 `H`、`m`）与原文形态不一致：旧结果 `H` 宽 24px、`mm` 合并成 63px、数字被整体压扁。
- **根因一（排版方式误判）**：原图不是西文比例衬线，而是**中文表单的半角等宽字型排版**（宋体/仿宋的半角 ASCII 或点阵打印）。实测原图 `130/90mmHg` 逐字连通域：
  `1:9×23, 3:14×24, 0:15×24, /:14×28, 9:15×24, 0:15×24, mm:34×16(合并), H:16×24, g:15×22`，
  每个字符步进约 17–18px，**`H` 与数字同宽（H/0≈1.07）**，`m` 也只占一格。
- **根因二（字体打分只看形状不看宽比）**：`_match_fonts` 用逐字滑窗 NCC 评分，只奖励形状重叠、不惩罚宽高比。系统里没有任何比例字体能把 `H` 做到数字宽度（实测 H/0 宽比：Times New Roman 1.45、Times 1.45、Bodoni 72 1.33、Baskerville 1.60、Cochin 1.65、Songti SC 1.76…），于是 NCC 仍选 Baskerville（0.875），`H` 宽 24px。
- **根因三（整体 squeeze 连带压扁数字）**：旧逻辑把整行横向压缩到盒宽，数字也被一起压窄，显得又瘦又高，与原文的“细长数字 + 窄 H”完全不同。

### 12.2 修复：等宽字格（cell-fit）逐字排版
- **检测端 `app/font_sampler.py`**
  - 新增 `_estimate_cell_width(mask, text="", bg=30)`（static）：连通域取体高 `body_h`（p90 字形高）→ 取高字形（`h>=0.72*body_h`）→ 相邻左边缘间距中位数作为 `cell` → 一致性校验 `(p85-p15)/cell<=0.42`、`cell∈[0.35,2.4]*body_h`，不满足返回 0.0。
  - 新增 `_is_halfwidth_line(mask, text="")`：在 `cell` 基础上用 `ink_w / 字数 ≈ cell`（±35%）交叉验证，防止比例文本被误判。
  - `sample()`：仅当 `local_text` 非 CJK 时调用 `_is_halfwidth_line(text_pixel_mask, local_text)`，结果写入 `result["cell_width"]`（`_empty_result()` 加默认 `0.0`）。实测体检表该行：`text_pixel_mask` 直接调用返回 17.0，`sample()` 内返回 18.0；对 Courier New/Menlo 等真等宽字体返回 ~18，对 Times New Roman/Baskerville/Arial/Georgia 返回 0.0。
- **渲染端 `app/text_overlay.py`**
  - `add_text(..., cell_width=None)`；`cell_use` 贯穿 auto-fit 与 `line_w`。
  - auto-fit 高度优先块新增分支：`if cell_width>4 and len(text)>=2: cell_use=cell_width; fitted=hs`（不走整体 squeeze），避免“H 太宽就压扁整行”的旧路径。
  - 新增 `_draw_cell_line()`：按 `cell` 等间隔逐字摆位，用 `font.getmetrics()` 的 `asc` 统一基线 `anchor="ls"`；`k=min(1, cell*0.96/max(1,advance))`，仅当字形超宽时把该字形单独横向 LANCZOS 压缩并居中（`1/0/5` 等数字不压扁，只有 `H/m` 收窄到格内）；超宽字形先画在临时 `L` 位图再裁剪缩放，经 `_blit_mask()` 合成（支持描边膨胀）。
  - `add_text` 返回字典新增 `"cell_width"`。
- **接口端 `app/app.py`**
  - `/api/add-text` 透传 `cell_width`。
  - `/api/replace-region`：`applied` 回显 `cell_width`，调用 `add_text(cell_width=sample["cell_width"] if auto_fit else None)`，渲染后回写实际 `cell_width`。
  - **墨量/柔化标定**：cell 模式下 `edge_soften` 封顶 0.35px（原 `solid_frac=0.143` 推出 0.75px，会把墨量从 1604 推到 2037，原图 1438，笔画过糊过重）；封顶后覆盖率 1018→1109（旧方案 1296），笔画平均厚度 1.17→1.22px（旧 1.4），核心墨色 (95,101,126)→(87,92,115)（旧 (87,94,116)）。
- **前端镜像 `app/static/js/workspace.js`**
  - `DEFAULT_STYLE` 增 `cell_width: 0`；`styleFromSample`/`_styleFromApplied` 读写 `cell_width`；`stylePayload`/`_applyNewTextBox` 透传。
  - `renderPreview()`：`autoFit` 且非 CJK 且单行且 `cell_width>4` 时按 `cellPx=cell_width*sc` 逐格绘制（与后端 `_draw_cell_line` 同算法：居中、超宽才 `ctx.scale(k,1)`），并令 `squeeze=1`；`softenPx` 同样在 `cellPx>0` 时封顶 0.35（× 画布缩放）。

### 12.3 验证
- 端到端（`/api/replace-region`，**不传 style 覆盖**）结果：`sample.best_family=Baskerville, cell_width=18.0, actual_core_h=24`，`applied={font_size:36, squeeze:1.0, cell_width:18.0, edge_soften:0.35, weight:500, color:#525871}`。
- 逐字连通域对比（默认流程 vs 原图）：
  - 原图：`1:10×24, 3:14×24, 0:15×24, /:14×28, 9:15×24, 0:15×24, mm:35×17(合并), H:16×24, g:15×22`
  - 新结果：`1:9×24, 1:9×24, 0:14×24, 5:14×25, 0:14×25, m:17×15, m:17×15, H:16×24, g:16×24` —— 数字不再被压扁、`H` 收窄到与原图同宽（16 vs 16）、`m` 不再合并成一个宽块。
  - 墨量/笔画：面积 1288 vs 原图 1277（旧方案 1766），覆盖率 1109 vs 1018（旧 1296），笔画平均厚度 1.22 vs 1.17（旧 1.4）。
- 视觉：`temp/compare_50mmHg.png`（4× 放大对比：上原图 `130/90mmHg`，下新结果 `110/50mmHg`）——`50`、`mm`、`Hg` 形态与原文一致。`/tmp/oldnew.png` 三行对比（原图 / 旧方案 / 新结果）可看出旧方案 `H/mm` 明显偏宽、数字偏窄。
- 测试：`tests/test_font_state.py` 新增 5 项（`test_cell_width_detects_monospace_halfwidth_line`、`test_cell_width_rejects_proportional_fonts`、`test_cell_fit_keeps_digits_uncompressed_and_caps_letters`、`test_edge_soften_capped_for_cell_render`等）；全量 **81 passed**（基线 77），`node --check workspace.js` 通过。
- 未做/已知：默认字体仍选 `Baskerville`（NCC 0.875）——半角等宽原图的 H/0 比例无法由任何比例字体天然满足，靠 cell-fit 在渲染期把 H/m 收进格内即可，视觉已验证；若想更贴近原文可选 Times New Roman（整行/后缀相关度 0.559/0.688 均高于 Baskerville 的 0.455/0.591），但需改 NCC 评分体系（如共享 glyph 排序或 H/0 宽比惩罚），留待后续。

---

## 13. 第六轮修复：显示原文字时叠加替换文字 + 右侧调参实时反映（2026-12-28）

### 13.1 用户反馈与根因
- 用户反馈：“如果选择了显示原文字，那要替换的文字在原文字上面显示，并且右侧的参数调整应该是实时的反映到效果图上，”
- **根因一（original 视图主动隐藏预览）**：`workspace.js renderPreview()` 开头有 `if (WS.viewMode === 'original' && !WS.addMode) { 清空并 return; }`，切到「显示原文字」后实时预览层被清空，替换文字不会画在原文字上方。
- **根因二（预览层一直是 display:none）**：模板 `index.html` 的 `<canvas id="cvText" class="cv-overlay hidden">` 初始带 `hidden`（`.hidden{display:none!important}`），全仓只有 `startAddTextBox()` 和旧流程 `editor.js activateTextTool()` 会移除它，`renderPreview()` 本身从不解除 `hidden`。因此点选替换流程里右侧调参**从未**在画布上实时显示过（只有“应用替换”后才能看到结果）。
- **根因三（调参强制跳回 result 视图）**：`onPropInput` / `setWeight` / `toggleFmt` / `setAlign` / `chooseMatchFont` / `selectRegion` 开头都调用 `_ensureResultView()`，在 original 视图下改任何参数都会强制切回结果图，无法边看原文字边调。
- **根因四（自动适配吞掉字号/位置）**：`自动适配位置与字号`（默认勾选）下，预览和后端都以 box 尺寸拟合字号、忽略 `x/y`，拖「字号」「X/Y」滑块画面完全不动；`chkAutoFit` 也没有 `onchange`，勾选切换不触发重绘。
- **根因五（已替换区域在 result 视图会重影）**：result 视图的底图 `with_text.png` 已烘焙替换文字；若实时预览无条件叠加，PIL 与 Canvas 的基线/字宽略有差异会画出双边缘重影，所以需要在“未修改”时隐藏预览。

### 13.2 修复（`app/static/js/workspace.js` 为主）
- **`renderPreview()` 重写开头**：
  - 两种视图都绘制预览：result 视图叠在替换后/当前底图上；original 视图叠在原图（原文字）上方，满足“替换的文字在原文字上面显示”。
  - 有内容要画时 `cvText.classList.remove('hidden')` 真正显示预览层；无内容/未选中时清空并 `hidden`（`addMode` 拖框期间保持可见作拖拽层）。
  - 新增 `WS.previewDirty`（最近一次应用后是否被用户改过）：`baked = rg.status==='applied' && rg.applied`，result 视图下 `!baked || previewDirty` 才画；应用成功后 `previewDirty=false` → 结果图干净无重影，用户一改参数 `previewDirty=true` → 立即显示实时预览。
  - 未选中区域（如 undo 后 `selectedId=null`）不再用残留 `WS.props` 在旧位置画预览。
- **调参不再跳视图**：`onPropInput` / `setWeight` / `toggleFmt` / `setAlign` / `chooseMatchFont` / `selectRegion` 删除 `_ensureResultView()` 调用（该函数仅保留给 `startAddTextBox()` 新增文本框时用），改为置 `WS.previewDirty = true` 后 `renderPreview()`，在 original 视图下改字体/颜色/粗细/斜体/下划线/删除线/字距/行高/旋转/描边/阴影/透明度/对齐/X/Y 都保持原视图并实时重绘。
- **手动字号/位置优先于自动适配**：新增 `_manualOverrideAutoFit()`，`onPropInput` 改 `font_size` / `x` / `y` 时自动取消勾选 `chkAutoFit`（并 toast `ws.autofit_off`），使预览与下一次应用都按手动值；新增 `onAutoFitChange()` 绑定到 `#chkAutoFit onchange`（已导出到全局），勾选切换也立即重绘。
- **预览镜像与后端一致**（auto_fit 关闭时）：`boxW/boxH` 仅在 autoFit 时启用；位置用 `Number.isFinite(+p.x) ? +p.x : rg.box[0]`；对齐基准 `alignW = boxW || maxW`（对应后端 `box_width` 为空时 `bxw=max(line_w)`）。
- **手动位置回显**：`applyReplace()` body 增加 `x/y`；`_styleFromApplied` 复制 `applied.x/y`；`selectRegion` 优先恢复 `applied.x/y`，否则用 `rg.box[0]/[1]`；`_applyNewTextBox` 的 `region.applied` 也写入 x/y。
- `showPropEmpty()` 重置 `previewDirty` 并隐藏 `cvText`；`applyReplace` / `_applyNewTextBox` / `undoStep` 两条分支重置 `previewDirty=false`；`analyzeRegion` 非选中分支不再限定 result 视图才重绘。
- **后端 `app/app.py` `/api/replace-region`**：`auto_fit=false` 时接受 `x`/`y` 覆盖 box 原点（`draw_x/draw_y` 传给 `add_text`），并把 `applied.x/y` 回显；`auto_fit=true` 时仍用 box 原点（`x0,y0`），忽略手动 x/y。
- **模板 `app/templates/index.html`**：`#chkAutoFit` 增加 `onchange="onAutoFitChange()"`；「显示原文字」按钮 title 更新为“查看替换前的原图文字（替换文字叠加显示在原文字上方）”。
- **文案 `app/static/js/i18n.js`**：更新 `ws.view_result_tip` / `ws.view_original_tip`；新增 zh/en `ws.autofit_off`（“已关闭自动适配，按手动字号/位置实时预览”）。

### 13.3 验证
- `node --check`：`workspace.js` / `i18n.js` / `editor.js` 全部通过。
- 无头前端回归（已入库 `tests/js/test_workspace_view_preview.js` + `tests/test_workspace_view_preview.py`，无 node 自动 skip）43 项断言全部通过，覆盖：已烘焙区域在 result 视图不画预览、调色后立即重绘且保持 result、应用后隐藏、切 original 时替换文字叠加绘制、original 下调参保持 original 且重绘、改字号自动关 auto-fit、auto-fit 切换重绘、粗细/格式/对齐/匹配字体均不跳视图、未应用区域在 result 视图可见预览、无选中隐藏、未替换拒绝 original、reset 清理状态。
- 后端回归 `tests/test_replace_region_xy.py`（Flask `test_client` + 临时 `UPLOAD_DIR`）：`auto_fit=false, x=210, y=140` 时 `applied.x/y` 回显且渲染墨迹落在 (210,140) 附近；`auto_fit=true` 时忽略手动 x/y、墨迹仍在原 box。全量 **84 passed**（基线 81）。
- 未做/已知：result 视图在“已替换区域 + 用户改过参数未重新应用”时，实时预览会叠在旧烘焙文字上（旧字未重新擦除，属预期：点“应用替换”后重烘焙即干净）；原文字视图下识别框仍按原设计隐藏。

---

## 14. 第七轮优化：字体识别改走 CJK 字体池 + 右侧「相似字体」预览卡片（2026-12-28）

### 14.1 用户反馈与根因
- 用户反馈（附截图：苹果宋/宋体-简、思源宋体、华文仿宋、冬青黑体等“相似字体”列表，带百分比与替换文字预览条）：“你看人识别的字体还是比较准确的，。。”——意思是当前默认选出的字体（Baskerville / Georgia 等西文衬线）与表单原件（宋体/明朝体类中文印刷体）差距明显，且右侧只显示一排文字小标签、看不出实际字形效果。
- **根因一（候选池错配）**：体检表里 `130/90mmHg`、`169cm`、`58kg` 等半角数字/单位行，是中文表单**宋体/仿宋/明朝体的半角 ASCII 字形**（逐字等宽）。旧 `_match_fonts` 对非 CJK 文本只从 `LATIN_FONT_CANDIDATES`（25 个西文字体）中挑，NCC 只能按笔画粗细/衬线相关，于是选出 Baskerville（0.873）、Arial Narrow、Iowan、Times 等西文比例字体。
- **根因二（无 CJK 内置字体可推荐）**：系统宋体/明朝体虽多，但跨平台（Windows/Linux）不保证有；需要随仓库带一款开源 CJK 宋体/明朝体，保证「相似字体」列表里始终有可用的宋体类候选。
- **根因三（UI 无可视化）**：`#propMatches` 旧版只是 `.match-chip` 文字标签（`family XX%`），用户无法直观比较哪款字体更像原图，与截图里的“预览条 + 名称 + 百分比”卡片差距大。

### 14.2 改动
- **`app/font_sampler.py`**
  - `sample()` 调 `_match_fonts` 时传入 `cell_width`；`_match_fonts(..., cell_width=0.0)` 新增该入参。
  - 候选收集改为内部 `_collect(halfwidth)`：`halfwidth_cjk = (not has_cjk) and cell_width > 4` 时，只保留**能覆盖“中”字且覆盖 OCR 文本**的 CJK 字体（即中文/日文/韩文印刷体）；若主机没有任何 CJK 字体再回退西文池。CJK 文本仍走覆盖过滤；普通西文文本仍走 `LATIN_FONT_CANDIDATES`。
  - 半角等宽行打分后加偏置：`song/stson/simsun/fangsong/宋` +0.025，`mincho/明朝/myungjo/serif` +0.015，`arial unicode/nisc18030/lastresort` -0.06（保持“宋/明朝体 > 黑体 > Unicode 兜底”的排序）。
  - `_family_is_serif` 关键字补 `myungjo`。
- **内置字体 `app/fonts/`**：新增开源日文明朝体 **Zen Old Mincho Regular**（SIL OFL 1.1，`ZenOldMincho-Regular.ttf` 5.4 MB，含半角 ASCII 等宽字形）+ `OFL.txt` 许可。`app/text_overlay.py` 新增 `APP_FONT_DIR = app/fonts`，加入 `FONT_DIRS` 首位，并在 `_get_font_map()` 末尾 `setdefault` 合并（即使有 `fc-list` 也会包含；本机无 `fc-list`）。
- **`app/app.py` 新接口**
  - `GET /api/fonts/bundled`：列出 `app/fonts` 下的内置字体 `{name, url}`。
  - `GET /api/fonts/file/<filename>`：静态下发内置字体文件（供浏览器 `FontFace` 加载，画布预览与后端一致）。
  - `GET /api/font-preview?family=&text=&size=&color=&bg=`：用 PIL + `text_tool._load_font` 渲染 360×84 PNG（自动按宽度/高度缩字号、居中，未知字体走回退），`Cache-Control: public, max-age=86400`。
- **`app/static/js/workspace.js`**
  - `syncPropsToUI()` 中 `#propMatches` 改为「相似字体」卡片：每项 `<button class="match-card[ active]" onclick="chooseMatchFont(family)">`，内含 `<img class="match-preview" src="/api/font-preview?...&text=<替换文字或 OCR 前 24 字>">` + `.match-meta`（`.match-name` 字体名 + `.match-score` 百分比）；选中当前字体加 `.active`。
  - `loadFontOptions()` 末尾调用新增 `_loadBundledFonts()`：请求 `/api/fonts/bundled`，用 `FontFace(name, url)` 加载并 `document.fonts.add`，加载完成后 `renderPreview()`，使 Canvas 预览能直接画出 Zen Old Mincho。
- **`app/static/css/style.css`**：`.prop-matches` 改为 2 列网格、最大高 250px 可滚动；新增 `.match-card`（白底圆角边框、hover 强调色、`.active` 粉底）、`.match-preview`（100%×42px、`object-fit: contain`、浅灰底）、`.match-meta`（两端对齐）、`.match-name`（11px 加粗、单行省略）、`.match-score`（10px 灰色等宽数字）；保留旧 `.match-chip` 兼容。
- **`app/static/js/i18n.js` + `app/templates/index.html`**：`prop.matches` 文案由“识别字体 / Detected fonts”改为“相似字体 / Similar fonts”，模板默认文本同步。

### 14.3 实测识别结果（体检表原图）
- `130/90mmHg`（box `[317,694,490,726]`，`cell_width=18`，`fs=30`）：**Songti 0.872**、AppleMyungjo 0.863、ZenOldMincho-Regular 0.855、ヒラギノ明朝 ProN 0.846、AppleSDGothicNeo 0.788、ヒラギノ角ゴシック W1 0.774、AquaKana 0.768、ヒラギノ角ゴシック W2 0.760（旧：Baskerville 0.873 / Arial Narrow 0.823 / Iowan 0.822 / Times 0.809）。
- `169cm`（`cell_width=16.5`）：AppleMyungjo 0.854、ZenOldMincho-Regular 0.844、ヒラギノ明朝 ProN 0.843、Songti 0.811 …（前 8 全部为 CJK 字体，前 3 为明朝/宋体类）。
- `58kg`（`cell_width=17.0`）：ヒラギノ明朝 ProN 0.828、AppleMyungjo 0.766、Songti 0.745、ZenOldMincho-Regular 0.727 …（前 4 为明朝/宋体类）。
- 接口：`/api/fonts/bundled` → `[{name: ZenOldMincho-Regular, url: /api/fonts/file/ZenOldMincho-Regular.ttf}]`；字体文件 200 `font/ttf` 5,442,512 字节；`/api/font-preview?family=Songti&text=130/90mmHg` → 200 `image/png` 3387 字节、`max-age=86400`；未知字体也返回 200 PNG（回退字体）；`/api/fonts` 共 371 项且含 `ZenOldMincho-Regular`。预览图已目视确认 `130/90mmHg` 在 Songti 与 ZenOldMincho 下正常居中渲染。

### 14.4 验证与测试
- `node --check app/static/js/workspace.js` / `i18n.js` 通过。
- 新增测试：
  - `tests/test_font_state.py::test_halfwidth_line_matches_cjk_serif_faces`：用 Songti 渲染 `130/90mmHg` 走 `_match_fonts(cell_width=18)`，断言候选不含 Baskerville/Times/Georgia/Arial，首位为 Song/Mincho/Myungjo 类，且每个候选都能覆盖“中”字。
  - `tests/test_font_state.py::test_bundled_zen_old_mincho_is_registered`：`app/fonts/ZenOldMincho-Regular.ttf` 存在、`_get_font_map()` 含 `ZenOldMincho-Regular`、`_load_font` 可加载。
  - `tests/test_font_preview_api.py`（3 项）：`/api/fonts/bundled` 列表与文件下载、`/api/font-preview` 返回 PNG 与缓存头、未知字体不 500。
- 全量 `PYTHONPATH=app venv_app/bin/python -m pytest -q`：**89 passed**（基线 84 + 新增 5）。
- 已知/后续：AppleMyungjo 是韩文明朝体（覆盖汉字/ASCII 等宽），在 `130/90mmHg`/`169cm` 上分数接近 Songti；如只想推荐简体中文宋体，可再加“仅简体中文覆盖”过滤或权重。截图里的“思源宋体/华文仿宋/冬青黑体”是云服务给出的相似字体候选，不是识别原文唯一字体；我们的列表同理，按 NCC 相似度排序、点击即应用。

---

## 15. 第八轮：参照 tugaigai 的高保真 UI 效果图（2026-12-29，仅设计）

### 15.1 请求
- 用户：“继续参照 https://tugaigai.com/editor/?id=wAFubGFEVk 设计显示效果和界面的布局，现在页面一股 demo 味道；最好先设计出 UI 效果图。”

### 15.2 产出（均不在 `app/`，不影响现有功能与测试）
- `docs/ui-mockup/index.html`：1440×900 高保真可交互效果图（单文件 + 本地资源），支持 `?state=empty`（空状态）与 `?view=original`（原文字对照），窗口变小时整幅画板等比缩放。
- `docs/ui-mockup/mockup_editor.png`（编辑主界面）、`mockup_original.png`（原文字对照）、`mockup_empty.png`（空状态），均由 Edge 无头模式按 1440×900 导出。
- `docs/ui-mockup/assets/form_health_check.png`（复制自 `tests/assets`，用作演示图）、`assets/ZenOldMincho-Regular.ttf`（复制自 `app/fonts`，用于第二张相似字体卡片）。
- `docs/ui-mockup/DESIGN_NOTES.md`：版式尺寸、设计令牌、各区域要点、去 demo 味清单、与真实页面的 id/函数映射、待确认项。

### 15.3 设计要点
- 版式：顶栏 56 / 工具栏 72 / 列表 300 / 画布 728 / 属性 340；白底 + `#EEF0F3` 细线 + 画布 `#EDF0F3` 点阵；主色 `#E8557A` 只用于选中、主操作、滑块。
- 去 emoji：全部改统一 1.7px 线性 SVG；顶栏 `IOPaint ● ComfyUI ●` 收成「● 修复引擎就绪」；下载为黑底主按钮。
- 画布只显示选中识别框（玫红描边 + 4 角点 + 「已替换 ✓」小标签），选中区域用 `backdrop-filter: blur(7px)` 抹平原字再叠新字（宋体 12px `#3B4153`）；其余识别框 hover 才出现。
- 右侧：顶部替换卡片（原文字 / 替换 textarea / 修复模型 + 自动适配 / 应用替换）→ 字体（相似字体预览卡 + 搜索）→ 样式（颜色/大小/粗细/描边/字距/透明度，行式布局）→ 格式（B/I/U/S + 对齐 + 行高）→ 位置（X/Y/旋转）→ 识别状态。
- 空状态：画布居中图标块 + 「拖入图片，开始改字」+ 选择图片 + 3 条能力点；右侧提示卡 + 使用步骤 + 提示条。
- 效果图默认数据：选中 `130/90mmHg → 110/50mmHg`，列表 36 条，滚动定位到选中行（上方保留 4 整行）；字号显示 15px（自动适配后预览约 12px）。

### 15.4 下一步（待用户确认后实施）
- 按 `DESIGN_NOTES.md` 第 7 节分三步改 `app/templates/index.html` / `app/static/css/style.css` / `app/static/js/workspace.js`：① 顶栏+工具栏+列表+空状态；② 画布选中框与底部胶囊；③ 右侧属性面板重排（保留现有 id 与事件，不改后端）。
- 待确认：品牌名是否缩短；工具栏底部「快捷键/反馈」是否保留；粗细用滑块还是 5 段按钮；保存是否并入下载。

---

## 16. 第九轮：按效果图改造真实页面（2026-12-29）

### 16.1 请求
- 用户：“改造”——把第八轮 `docs/ui-mockup/` 的版式与视觉落到真实页面，保留现有元素 id、事件与后端 API。

### 16.2 改动文件（4 个，后端 `app/app.py`、`editor.js` 未动）
- `app/templates/index.html`（整体重写）：
  - 内联 SVG sprite（`i-type/i-brush/i-replace/i-layers/i-refresh/i-search/i-plus/i-minus/i-fit/i-eye/i-image/i-download/i-folder/i-undo/i-save/i-check/i-chev/i-al-left|center|right/i-upload`），去掉全部 emoji。
  - 顶栏：品牌（`.brand-mark` + `.logo`）、文件胶囊 `#topFilename`、引擎胶囊 `#statusBar.engine`（`#dotIopaint/#lblIopaint` 显示，ComfyUI 隐藏备用）、`#langSwitch`、`#btnUndo`、打开图片 `label[for=fileInput]`、`#btnSave`、黑底主按钮 `#btnDownload`（`onclick="saveAndDownload()"`）；会话相关按钮以 `.ws-edit-only` / `.ws-empty-only` + `body.has-session` 控制显隐。
  - 左 rail `#wsRail` 仅 4 个工具（文字/涂抹/替换/批量，`data-tool`），列表 `#wsReplacePane`（标题 + `#wsTextCount` + `#btnDetect/#detectBtnLabel`，滚动区 `#wsListScroll`，底部 `#btnAddTextBox2`）；`#panelMask/#panelBatch/#panelFindReplace` 子面板保留全部原 id。
  - 画布 `#canvasWrapper`：点阵背景、`.ruler`、`#dropZone` 新空态（`drop.title/sub/feat1-3`）、`#canvasStack` 三 canvas + `#textCursor`、底部 `#zoomControls`（`#viewSwitch.seg` 内 `#btnViewResult/#btnViewOriginal`，`.zoom` 内 `#imageInfo/#zoomLabel`）。
  - 右面板 `#wsProps`：`#propEmpty`（提示卡 + `#btnAddTextBox` + 三步引导）；`#propEditor` 重排为 替换卡片（`#propOriginal/#propMode/#propText/#propModel/#chkAutoFit/#btnApplyReplace` 含 `#btnApplyLabel`）→ 字体（`#propMatches` 卡片网格 + `#fontSearch` + `#fontFamily`）→ 样式（色块+hex、大小/粗细/描边/字距/透明度行式滑块 `#propFontSize/#propWeight/#propStrokeWidth/#propSpacing/#propOpacity` + `#propWeightVal` 等）→ 格式（`#fmtBold/Italic/Underline/Strike`、`#fmtAlignL/C/R`、`#propLineHeight`）→ 位置（`#propX/Y/Rotation`）→ 阴影（`#propShadowEnabled` + `#propShadowX/Y/Blur/Color` + 色块）→ 识别状态（`#propStateChips`）。末尾保留 `#fileInput2/#toast/#loadingOverlay/#loadingMsg`。
- `app/static/css/style.css`（整体重写，约 600 行）：新令牌（`--ink #181818`、`--line #eef0f3`、`--accent #e8557a` 等）、顶栏 56 / rail 72 / 列表 300 / 画布自适应 / 右面板 340；`.txt-item` 两行结构（原文 + `字体 · 字号` 元信息 + 右侧状态，选中 `inset 3px 0 0 var(--accent)`）；画布点阵 `::before` 提亮 + canvas 投影；识别框 `.bbox-overlay` 默认透明、hover 显示 `.bbox-label`，`.selected` 显示 `.bbox-tag` 与四角 `.bbox-handle`；底部 `.seg` + `.zoom` 胶囊；右面板 `.replace-card/.rep-input/.select-pill/.switch/.prop-matches/.match-card.active/.srow/.rng/.fmt-btn/.pos-field/.state-chip` 等；响应式断点 1280/1080/900。
- `app/static/js/workspace.js`：
  - 新增 `_listMeta(rg)`、`_tagHtml(rg)`、`_syncOverlayTags()`；`_refreshList()` 重写为两行卡片 + 计数 + 空状态 + 自动滚动到选中行；`_drawOverlays()` 每框输出 `.bbox-label/.bbox-tag/4×.bbox-handle`；`analyzeRegion` 成功后补 `_refreshList()`（让选中行及时显示字体·字号）。
  - `syncPropsToUI()` 补 `#propStrokeVal`、`#propWeight`、三个色块背景、滑块 `--p` 填充；相似字体预览 URL `size=48`；`_renderStateChips()` 增加 `best_family` 与 `px` 两个 chip。
  - `setMode` / `_applyViewMode` 改为 `_hideOverlays(WS.mode !== 'replace'); _syncOverlayTags(); renderPreview();`（不再在“原文字”视图隐藏识别框）。
  - 新增并导出 `saveAndDownload()`（未保存先 `saveImage()` 再 `downloadImage()`）；`onSessionReady` / `onSessionReset` 增删 `body.has-session`；`refreshI18n()` 补 `_syncOverlayTags()` 与空会话时 `#topFilename` 文案。
- `app/static/js/i18n.js`：中英双表去 emoji、改短文案；新增 `ws.engine*`、`ws.empty_title/desc`、`ws.tag_original/replaced/preview/new/pending`、`ws.add_textbox_short/tip`、`ws.detect_tip`、`ws.tool.*_tip`、`ws.save_tip/download_tip`、`ws.auto_fit_tip`、`drop.title/sub/feat1-3`、`prop.hint_short/redetect_font/reapply_tip/prop.style`、`guide.*` 等键。
- `docs/ui-mockup/`：第八轮效果图与设计说明随本轮一并入库（`docs/ui-mockup/assets/` 含演示图与 ZenOldMincho 字体副本）。

### 16.3 验证
- `PYTHONPATH=app venv_app/bin/python -m pytest -q`：**89 passed**。
- `node tests/js/test_workspace_view_preview.js`：`ALL VIEW-TOGGLE CHECKS PASSED`（41 项）；`node --check workspace.js / i18n.js` 通过。
- 真实浏览器（Edge 无头 + CDP 9333 驱动 `http://127.0.0.1:5001`）端到端：上传 → 识别 40 处 → 选中 `130/90mmHg`（Baskerville · 11px，5 张相似字体卡）→ 改字号/粗细 → 应用替换（toast「已替换文字」，标签「已替换」）→ 切换「原文字」视图（标签「原文字」、替换文字叠加）→ 切换英文；`events []` 无 JS 报错。截图存 `/tmp/ui-shots/app_*.png`。
- 已知：Flask 模板缓存——改模板后需重启 Flask 进程；OCR 把 `130/90mmHg` 识别成 `130/90mmllg`、字体首选 Baskerville 属上一轮既有识别精度问题，非本轮引入。

### 16.4 说明 / 后续
- 第八轮 4 个待确认项未逐条回复，按效果图默认落地：品牌保留「图片文字编辑器」、rail 仅 4 工具（无快捷键/反馈入口）、粗细用滑块（300–900，步进 100）、下载为黑底主按钮 + 保存幽灵按钮。
- 细节可继续打磨：英文下右面板部分长文案（`Original text …`、`LaMa (recommen…`）会截断；子面板沿用旧结构只做了标题/控件换肤。

---

## 17. 修复：切换选区时不再沿用上一个区域的替换文本（2026-12-29）

### 17.1 现象与根因
- 现象：替换并确认一个区域后，点选列表里其他区域，右侧「替换文字」输入框和画布预览仍带着上一个区域的替换文本（如 `110/50mmHg`），直接点「应用替换」就会把上个文本套到新区域；另外手动调过字号/位置后 `自动适配` 被关掉，切到其他区域仍是关闭状态。
- 根因：`#propText.dataset.touched` 是全局标记，只在新建文本框时清除，`showPropEditor()` 在 touched 存在时不再写入 OCR 文本；`chkAutoFit` 也未按区域恢复。

### 17.2 修复（仅 `app/static/js/workspace.js` + 前端测试）
- 新增 `_regionReplaceText(rg)`：已应用且记录了 `replacedText` 的区域返回确认时的替换文本，否则返回该区域自己的 OCR 文本；`showPropEditor()` 改用它。
- `selectRegion(id)`：记录 `prevId`，选区变化时清除 `dataset.touched` 并按 `_regionReplaceText(rg)` 写入 `#propText`；同时按 `rg.appliedAutoFit` 恢复 `#chkAutoFit`（未应用区域默认开启）。重复点选同一区域不重置输入框，保留未应用的编辑。
- `applyReplace()` 成功后记录 `rg.replacedText = text`、`rg.appliedAutoFit = autoFit`；`_applyNewTextBox()` 生成的新区域同样记录；`undoStep()` 无快照回退时清除这两个字段。
- `tests/js/test_workspace_view_preview.js` 新增 3b 组 10 项断言（stub `fetch` 走真实 `applyReplace`）：应用后切到其他区域显示自身 OCR、不残留上个替换文本、touched 清空、自动适配复位；切回已应用区域恢复其确认文本与自动适配状态；重复点选保留在编辑中的文本。

### 17.3 验证
- `node tests/js/test_workspace_view_preview.js`：`ALL VIEW-TOGGLE CHECKS PASSED`；`pytest -q`：89 passed。
- Edge 无头 + CDP 端到端：上传 → 选 `130/90mmHg` 输入 `110/50mmHg` 应用成功（`replacedText` 已记录）→ 切到 `医院健康体检表`：`propText` 为该区域自身 OCR、`leaked=false`、自动适配为开、预览显示在自身识别框 → 切回 `130/90mmHg` 恢复 `110/50mmHg`；`events []` 无 JS 报错（截图 `/tmp/ui-shots/app_after_switch.png`）。

---

## 18. 字体匹配与替换还原准确性修复（2026-12-29）

### 18.1 现象（用户反馈「字的匹配还是有问题 不准」）
- 同一张体检表照片（1280×1706）22 个文字区域，字体识别在 8 处不稳/错误：`体检时间…`、`籍贯`、`联系电话`、`身高`、`左一` 被黑体/日文 Gothic 抢走，`58kg`、`169cm` 落到 `ヒラギノ明朝 ProN` / `AppleMyungjo`，只有部分区域是 `Songti`；标题被误判 `strikethrough=True`（替换后画出删除线）。
- 替换渲染：`血压` 采样 `font_size=43`（实际 em≈34），替换字比原字高约 25%、且用宋体 Regular 字面，笔画明显更粗；数字行用 `130/90mmHg` 替换后 `37px` 偏大偏粗。
- 字体名 NFD/NFC：macOS `fc-list` 给出的 `ヒラギノ明朝 ProN` 键是 NFD，前端/JSON 回传 NFC 名时 `_find_font` 匹配不到，回退 `Arial Narrow Italic`（斜体）。

### 18.2 改动
- `app/text_overlay.py`
  - 新增 `_nfc()`；`_get_font_map()` 键统一 NFC（`setdefault`）；`_find_font()` 全部按 NFC 比较，修复 Mincho 等含浊音名的回退成斜体问题。
  - 支持按字重选字面：`_find_font/_load_font/_measure_ink/_fit_size/_fit_core_size/_max_size_in_height` 新增可选 `weight`；`<=350` 选 Light 字面、`>=600` 选 Bold/Black、其余 Regular。`add_text` 把 `weight` 透传到拟合与最终渲染，并在返回 `applied` 后由前端/后端共用。
  - `add_text` auto-fit 的增长上限由 `1.05×` 收到 `1.02×`（采样字号已按原字墨迹标定，不再靠放大填满 OCR 框）。
- `app/font_sampler.py`
  - `_slide_glyph_score()`：同一候选字体整行共用**一个**字号（取逐字 NCC 均值最大的字号），字形渲染模糊 σ 从 0.8 提到 1.6（近似扫描/拍照点扩散）；避免粗笔画黑体靠逐字挑小字号压过真实宋体。
  - `_match_fonts()` 先验：CJK 文本按 `weight` 区分标题/正文——宋体类 +0.06；中文黑体类粗体 +0.02、常规体 −0.05；日韩 Gothic −0.02/−0.06；日韩 Mincho/Myungjo −0.015；Arial Unicode/NISC −0.06。半角数字行（`cell_width>4`）宋体 +0.03、Mincho/Myungjo +0.01、Gothic −0.02。匹配用 `clean_alpha = alpha * text_pixel_mask`，排除已被 `_clean_text_mask` 去掉的表格线。
  - 新增 `_calibrate_font_size()`：用匹配到的字体实际渲染，按原字 `actual_text_h / actual_core_h / actual_text_w` 加权误差在初始字号 0.55–1.35× 内选最优 em（短 CJK 以墨高为主；长 CJK 以宽+核心高为主；半角 cell 行以核心高为主、忽略宽度）。`血压` 43→34、`体重` 43→35、`130/90mmHg` 30→36、`58kg` 29→36、`169cm` 30→36。
  - 新增 `_match_face_weight()`：按观测 alpha 覆盖密度与 Light/Regular/Bold 实际渲染密度比对选字面（密度说粗体但 Bold 字面明显过重时降回 Light/Regular）；`clean_alpha` 排除表格线后 `女/无/左一` 不再被误升 Bold。
  - 新增 `_refine_letter_spacing()`：纯 CJK 多字标签按 `(原字墨宽 − 渲染墨宽)/(字数−1)` 估计字距，`血 压`→约 15px，替换后保留表单标签的宽字距。
  - `_detect_decorations(mask, n_chars=None)`：下划线/删除线必须是「厚度 ≤ max(4, 12% 墨高) 的细带」且带内存在覆盖率 ≥0.82、连续长度 ≥65% 墨宽的单行横线；单字（`n_chars==1`）不判删除线。标题与 `女/无` 不再误判，真实下划线/删除线仍可检出。
- 验证（本机用户原图 `temp/30d957bd-…/source.png` 22 个区域）：标题 `STHeiti Medium`（700），其余 21 个区域全部 `Songti`（正文 300/Light，`is_serif=True`，`strikethrough=False`）。
- 端到端 `/api/replace-region`：`130/90mmHg→120/70mmHg`、`58kg→62kg`、`169cm→172cm`、`血压→脉搏`、`体重→腰围`、`身高→胸围`、`左一→右二`、`女→男`、标题与体检时间替换后字号/字重/衬线/字距与原字一致（对照图 `/tmp/ui-shots/e2e/*.png`）。
- 测试：`tests/test_font_state.py` 新增 9 项（NFC 键与 NFC 查询、Light/Regular/Bold 字面选择、密集 CJK/单字不误判删除线、真实删除线检出、Songti 合成样本匹配首选、字号标定回收、Light 字面判定、标签字距）；`pytest -q` **99 passed**；`node tests/js/test_workspace_view_preview.js` 全过。

---

## 19. 上传后自动转正（倾斜校正）（2026-12-29）

### 19.1 现象
- 用户上传的体检表是手机拍摄照片，整张纸相对画框倾斜约 1.4°：表格线斜着、自动识别框和文字基线跟着歪，替换后的文字也沿斜线排布，观感明显不对。
- 根因：上传只做了 EXIF 方向校正，没有对「拍摄倾斜」做几何校正；后续识别/采样/替换全部假设文档是横平竖直的。

### 19.2 改动
- 新增 `app/deskew.py`
  - `estimate_skew_angle(img, max_angle=12.0)`：灰度缩放长边到 1000 → `adaptiveThreshold` → `HoughLinesP`（`minLineLength≈0.22×短边`、`maxLineGap=8`、`theta=π/720`），角度归一到 `(-90, 90]`；`|ang|≤12` 归横线、`|ang±90|≤12` 归竖线（映射为同一符号）；按线长加权取中位数；横线优先（≥3 条且总长 ≥1.2×max(H,W)），横竖都强且相差 ≤1.0° 时取均值；证据不足或角度不现实返回 0.0。支持 RGB / 灰度输入。
  - `_rotate_expand()`：`getRotationMatrix2D` + `warpAffine(INTER_CUBIC, BORDER_REPLICATE)`，扩展画布保证不裁内容。
  - `deskew_image(img, min_angle=0.35, max_angle=10.0, max_passes=2)`：最多两遍「估计→旋转」，第二遍消除 Hough 量化残差；已正或不可靠原样返回 `(img, 0.0)`；超 `MAX_DESKEW_ANGLE` 视为误检不旋转。
- `app/app.py::upload()`：EXIF 校正后、存 `source.png` 前调用 `deskew_image`（numpy RGB），返回新增 `deskew_angle`（带符号角度，正值=逆时针转），`width/height` 为转正后的实际尺寸；转正异常只记 warning、不阻塞上传。
- `app/static/js/editor.js::handleFileSelect`：`deskew_angle` 绝对值 ≥0.1 时提示 `已自动转正（{v}°）✓`，否则仍是 `图片上传成功 ✓`；`S.imageW/H`、`imageInfo`、`onSessionReady` 均使用转正后的 `d.width/d.height`。
- `app/static/js/i18n.js`：新增 `msg.deskewed`（中：`已自动转正（{v}°）✓` / 英：`Auto-straightened ({v}°) ✓`）。

### 19.3 验证
- 算法：合成网格 +3°/-3°/+1.1°/-2.5°/+6°/0° 估计分别为 -2.99/+3.04/-1.0/+2.48/-6.02/0.0，转正后残余角 0.0；真实图 `/api/upload` 返回 `deskew_angle=-1.38`，尺寸 1706×1280 → 1322×1737（竖版扩展画布）。
- 端到端（Flask 5001 + IOPaint 8080）：上传原图 → 自动识别 44 个区域（localocr）识别框全部贴合转正后的文字与表格线（`/tmp/ui-shots/e2e/boxes_deskewed.png`）→ `/api/replace-region` 替换 `张三→李四`、`130/90mmHg→120/80mmHg`、`某市人民医院健康体检表→某市第二人民医院健康体检表`，字体/字号/字重匹配自然、基线水平（`/tmp/ui-shots/e2e/replace_cmp.png`、`result_small.png`）。
- 测试：新增 `tests/test_deskew.py` 14 项（已知倾角回收、平直/空白/小图返回 0、灰度输入、转正后残差、内容像素不丢失、已正图 no-op、超 10° 不转、`/api/upload` 返回角度/尺寸/落盘图已转正、平直图返回 0）；`pytest -q` **113 passed**；`node tests/js/test_workspace_view_preview.js` 全过。
- 说明：「查找替换」(`/api/replace-word`) 走各自的逐区域旋转纠正，未接入整图转正。

---

## 20. OCR 升级到 RapidOCR 3.10 + PP-OCRv6 medium（2026-12-30）

### 20.1 背景
- 原 `app/local_ocr.py` 用 `rapidocr-onnxruntime 1.4.4`，内置 PP-OCRv4（det 4.5 MB / rec 10.9 MB）。用户希望换用 ModelScope `RapidAI/RapidOCR` 的 **PP-OCRv6 medium**（det 62 MB / rec 76.6 MB，官方 W-Avg 83.2 vs v5_mobile 73.7，印刷中文 91.5 vs 86.0）。
- 旧包不支持 v6，需用新包 `rapidocr` 3.x（3.10.1 的 `default_models.yaml` 已内置 PP-OCRv6 tiny/small/medium 的 ONNX 路由与 SHA256）。

### 20.2 改动
- 模型文件（`models/` 已 gitignore，不入库；SHA256 与官方一致）：
  - `models/rapidocr/PP-OCRv6_det_medium.onnx`（59 MB，`92078b73…`）
  - `models/rapidocr/PP-OCRv6_rec_medium.onnx`（73 MB，`eef44482…`）
  - `models/rapidocr/ch_ppocr_mobile_v2.0_cls_mobile.onnx`（572 KB，`e47acedf…`，方向分类默认模型）
  - ONNX 识别模型已内嵌字典，无需 `ppocrv6_dict.txt`；文件名保持官方原名、平铺在 `model_root_dir`（rapidocr 3.x 按 `目录/URL 文件名` 查找）。
- `app/local_ocr.py`
  - 新增环境变量：`OCR_MODEL_DIR`（默认 `<project>/models/rapidocr`）、`OCR_VERSION`（默认 `PP-OCRv6`）、`OCR_MODEL_TYPE`（默认 `medium`）、`OCR_DET_MODEL_TYPE`/`OCR_REC_MODEL_TYPE`（单独覆盖）、`OCR_USE_CLS`（`false` 关方向分类）、`OCR_ENGINE=legacy`（强制旧引擎）。
  - 优先 `from rapidocr import RapidOCR` + `RapidOCR(params={...})`（`Global.model_root_dir/log_level/use_cls`、`Det/Rec.ocr_version/model_type` 传 `OCRVersion`/`ModelType` 枚举）；`_from_new_output()` 把 `RapidOCROutput(boxes,txts,scores)` 归一成旧的 `[[poly, text, score], …]`，`detect_lines/detect_words` 对外接口不变。
  - 新引擎初始化失败才回退 `rapidocr_onnxruntime`；旧包已从 `venv_app` 卸载。
- `requirements.txt`：补上 OCR 依赖 `rapidocr>=3.10`、`onnxruntime>=1.20`（此前漏列，按旧 requirements 安装会静默退化到纯 CV 框）。
- 清理：卸载 `rapidocr-onnxruntime 1.4.4`（连带旧 PP-OCRv4 模型）、删除 `venv_app/.../rapidocr/models/` 下重复的 v6 small 模型、删除 `output/edited_*.png` 与 `.pytest_cache`、临时下载目录 `/tmp/rap_test` 等；`temp/` 下历史会话（139 MB）保留未动。

### 20.3 验证（真实体检表，转正后 1322×1737）
- 新引擎：`rapidocr 3.10.1 (det=PP-OCRv6/medium, rec=PP-OCRv6/medium, cls=True)`，44 行文本；冷启 3.98 s / 热推理 3.35 s（旧 v4：冷 0.72 s / 热 0.73 s，约 4.6×）。
- 文本对比（44 行）：`心肺隔→心肺膈`（医学术语正确）、`划“/，→划“/”，`（补全右引号）等 3 处变准；`左一/右一→左-/右-` 2 处变差；其余为框配对差异或印章区噪声。
- 端到端：上传 → 自动转正 `-1.38°` → `/api/auto-detect` 4.96 s（旧约 2.0 s）、`method=localocr`、44 区域 → `/api/replace-region` 替换 `张三→李四`(Songti 33)、`130/90mmHg→120/80mmHg`(Baskerville 34)、标题 `第三→第二人民医院`(STHeiti Medium 45) 均正常。
- 测试：新增 `tests/test_local_ocr.py` 6 项（默认配置指向 `models/rapidocr`、环境变量覆盖、新引擎可用且旧包已卸载、输出归一化/空结果、无引擎时返回空）；`pytest -q` **119 passed**；`node tests/js/test_workspace_view_preview.js` 全过。Flask 已重启（5001）。
- 性能备注：medium 比 v4 慢约 2.6 s/张；如需更快可设 `OCR_MODEL_TYPE=small`（仍 PP-OCRv6）。

---

## 21. 字体匹配修复 + 替换文字按原墨迹框对齐（2026-12-30）

### 21.1 现象
- 截图（ModelScope 页面，566×558）标题 `RapidOCR` 替换后被判成 `Andale Mono`（等宽体），粗细、字宽都明显不像；体检表 44 个区域里 `性别/联系电话/无/2、本体检报告…` 等 CJK 标签被判成 `STHeiti Light` / `ヒラギノ角ゴシック`。
- 替换后的文字整体比原字**偏左上**：体检表实测 6 个区域新墨迹左边缘比原墨迹左移 9–14 px（`性别 -9 / 女 -14 / 姓名 -11 / 无 -14 / 体检时间 -6 / 30岁 -14`），垂直方向偏差仅 0–1 px。

### 21.2 根因
- 字体候选：`LATIN_FONT_CANDIDATES` 缺 SFNS/Geneva/Serif 等系统无衬线；名字比较用 `name.strip().lower()` 对 `"Helvetica Neue"` 这类带空格键匹配不到；粗体行（`weight>=600`）仍用 Regular 字面比对，逐字滑窗 NCC 对等宽体有偏好（Andale Mono 0.737 胜出）。
- 位置：`add_text` fit 模式以 OCR 框左上角为绘制原点、水平左对齐，而 OCR 框在墨迹左侧有 8–17 px padding（采样器实测 `bbox` 才是真实墨迹框），新字墨迹从框左边 +1~3 px 起画 → 整行左移一个 padding 宽度；垂直本来按框居中，所以只「偏左」，字宽略窄时观感像偏左上。

### 21.3 改动
- `app/font_sampler.py`
  - `LATIN_FONT_CANDIDATES` 扩充：Times/Georgia/Palatino/Baskerville/Garamond/Cambria 等衬线、Arial/Helvetica/Helvetica Neue/Verdana/Calibri/Avenir/Avenir Next/SFNS/SFNSRounded/Geneva/LucidaGrande/Seravek/PTSans/Futura/GillSans/Optima/DIN Alternate Bold 等无衬线、Hiragino Sans GB/STHeiti/Songti/PingFang SC 及等宽族；`_latin_candidates_lower` 改为去空格小写集合，`_collect` 里 `norm = name.replace(" ","").lower()` 归一。
  - 拉丁粗体行（`is_bold = weight>=600`）用 `_face_index(..., bold=is_bold)` 选 Bold 字面，并把 `"X Bold"` 这类映射键（去掉 `Bold` 后在候选集里）加入 `bold_extra`；非等宽场景排除 `_MONO_FONT_HINTS`（mono/courier/menlo/monaco/andale/consolas/inconsolata/lucida console），避免等宽体抢拉丁行。
  - CJK 与半角 CJK-ASCII 分支保持 `bold=False`（用 Bold 字面会把 `性别/联系电话/无` 等短标签误判成 STHeiti Light / 日文 Gothic）。
  - `_face_index` 的粗体评分：含 `bold` +4、black/heavy/w6/medium +3、其余 −2（`HelveticaNeue` 稳定选 Bold 而非 Medium）。
- `app/text_overlay.py::add_text` 新增参数 `ink_bbox=(x0,y0,x1,y1)`（原字墨迹框，图像坐标）
  - fit 模式下在旋转后、合成前取图层 `getbbox()`，平移整个图层使新墨迹对齐原墨迹：`align="left"` 对齐左边缘、`center` 对齐中心、`right` 对齐右边缘，垂直始终对齐墨迹中心；位移按框尺寸限幅（±max(8, 0.35×框宽) / ±max(6, 0.35×框高)），防止异常 bbox 把文字甩飞；返回 `ink_shift` 并记日志。手动模式（无 `fit_bbox`）不生效。
- `app/app.py`
  - `/api/replace-region`：校验采样器 `bbox` 合法且中心落在框附近后作为 `ink_bbox` 传给渲染，`applied.ink_bbox / applied.ink_shift` 回传前端。
  - `/api/replace-all` 同样传 `ink_bbox`；`/api/add-text` 支持可选 `ink_bbox` 入参透传。
- `app/static/js/workspace.js::renderPreview`：实时预览同步后端墨迹对齐——`baseX` 加上 `rg.sample.bbox[0] - rg.box[0]`（限幅 0–35% 框宽），否则应用前预览仍停在框左边。
- 测试：新增 `tests/test_ink_align.py` 5 项（有/无 ink_bbox、越界限幅、手动模式忽略、`/api/replace-region` 透传并右移），`pytest -q` **124 passed**；`node --check app/static/js/workspace.js` 通过。

### 21.4 验证
- 截图标题 `RapidOCR`：候选从 `Andale Mono 0.737` 变为 `DIN Alternate Bold 0.752 / SFNSRounded 0.747 / SFNS 0.746 / STHeiti Medium 0.744 / DIN Condensed Bold 0.742 / Geneva 0.731`（近似平局，DIN Alternate Bold 观感最接近原图粗无衬线；SFNS 为可变字体，PIL 不支持 `set_variation_by_name`，选中会画成 Regular 偏细，故未加先验）。
- 真实体检表回归（44 区域）：42 `Songti` + 1 `STHeiti Medium`（标题）+ 1 `Baskerville`（`130/90mmHg`，历史已知），CJK 标签不再误判。
- 墨迹对齐（体检表 6 区域，同文替换，以去字背景为参照测墨迹框）：
  - 左边缘偏差 `dL`：`-9/-14/-11/-14/-6/-14` → **`+1/+3/+2/+2/+4/+2`**；上边缘 `dT`：0~+1 → 0~-1；右边缘仍因替换字体略窄短 2~31 px（`体检时间：2026年1月1日` OCR 文本无空格，原图有空格，属预期）。
  - 截图标题：`dL` 由 -1 → +3（采样器 `bbox` 左缘 109 比真实墨迹 106 严 3 px），垂直 0。
- 端到端 Flask 5001 已重启并验证 `/api/upload`、`/api/replace-region`（`temp/b00dfacd-…`、`temp/1a58dd11-…`），对比图 `/tmp/ui-shots/e2e/{title_cmp2,xingbie_cmp,tijian_cmp}.png`。
- 已知残留：① 同文替换时新字宽度略窄（字体近似，最大 `30岁` 57 vs 70 px、`体检时间…` 273 vs 308 px）；② `130/90mmHg` 仍判 `Baskerville`；③ 前端字体卡片仍把 NCC 分数显示为百分比（建议改文案为「相似度」）。

---

## 22. 实时预览按原墨迹框对齐（2026-12-30）

### 22.1 现象
- 用户截图：选区「陕西安康」（box [336,369,489,419]，采样 ink bbox [346,378,479,409]）在「原图」视图下，粉色预览文字与原字**重影且整体偏左上**（按模板匹配把截图映射回原图坐标：预览墨迹左上角约 (340.6,371.8)，原字墨迹 (346,378)，即左移约 5.5 px、上移约 6 px，且字号偏大）。
- 根因：上一节只修了**后端最终渲染**的墨迹对齐，`workspace.js::renderPreview` 的实时预览仍是近似定位——水平只加了 `inkInset`（且依赖 sample.bbox 的粗略判断），垂直用 1.2em 行高块在 OCR 框内居中，字号 auto-fit 上限还是 1.05（后端已收到 1.02）；另外 `lineW` 存在 `measure()` 已按 effFs 测量又乘 `effRatio` 的双重缩放。预览叠在原图上对比时任何几像素误差都会被放大成「位置明显不对」。

### 22.2 改动（`app/static/js/workspace.js::renderPreview`）
- 预览改为**字母基线绘制**（`textBaseline='alphabetic'`），用 `measureText` 的 `actualBoundingBoxLeft/Right/Ascent/Descent` 计算整块文本的真实墨迹盒 `ink = {left,right,top,bottom,w}`（支持多行、字距、半角等宽 cell 网格）。
- 定位改为墨迹盒对齐，与后端 `text_overlay ink_bbox` 一致：
  - 有合法 `rg.sample.bbox`（中心在框附近、范围不越界）时：左对齐 → 墨迹左缘 = bbox[0]；居中/右对齐按中心/右缘；垂直始终让墨迹中心 = 原墨迹中心。
  - 无 bbox 回退：墨迹左缘贴 OCR 框左边、垂直在框内居中（镜像后端无 ink_bbox 的行为）。
  - 手动定位（auto-fit 关）：以 props.x/y 为墨迹左上角。
- auto-fit 字号增长上限 1.05 → 1.02，与后端 `add_text` 一致。
- 挤压（squeeze）锚点改为墨迹左/中/右缘；旋转中心、下划线/删除线（改为基线下方 0.12em / 基线以上 0.30em）、阴影 pass 均随新原点调整；`lineW` 改为直接按最终字号测量（修掉双重缩放）。
- `app/templates/index.html`：`workspace.js?v=20261230-ink` 避免浏览器继续用缓存旧脚本。
- 测试：新增 `tests/js/test_preview_ink_align.js`（10 项：基线绘制、墨迹左缘/中心对齐原 bbox、无 bbox 回退、居中对齐、旋转+下划线+删除线+阴影不报错），`node tests/js/test_workspace_view_preview.js` 全过；`pytest -q` 124 passed。

### 22.3 验证
- 用户会话 `temp/4745880e-…`（1322×1737，含「陕西安康」）：后端 `/api/replace-region` 最终渲染 dL=+1 px、dT=0、字高 31 vs 原 30（宽 127 vs 132）；预览按 JS 公式算得墨迹左缘 = 346·sc、墨迹中心 = 393.5·sc（与 bbox 完全一致）。
- 说明：Edge 无头在本机沙箱内无法启动，未能真实截图复测；按 `measureText` 墨迹度量推导 + Node 单测验证。Flask 5001 已重启（任务 mNh0t4）。

---

## 23. 识别时的转圈提示（2026-12-30）

- 现象：图片打开后自动开始 OCR（PP-OCRv6 medium 约 4–5 s），画布期间无任何忙碌反馈，看起来像卡住。
- 改动：
  - `app/static/js/workspace.js::detectText`：开始识别时 `showLoading(t('ws.recognizing'))`（复用全局 `#loadingOverlay` 的旋转 spinner 遮罩），拿到结果并建好区域后、`selectRegion` 之前先 `hideLoading()`，避免把首区域的「正在分析字体样式…」遮罩提前关掉；异常时同样关闭；按钮文案仍切到「识别中…」并禁用。
  - `app/static/js/i18n.js`：新增 `ws.recognizing`（中：`正在识别中…` / 英：`Recognizing text…`）。
  - `app/templates/index.html`：`i18n.js?v=20261230-loading`、`workspace.js?v=20261230-loading`。
  - `tests/js/test_preview_ink_align.js` 增补 3 项：`detectText` 调用 `showLoading('ws.recognizing')`、识别结束后遮罩关闭、区域正常填充（13 项全过）。

---

## 24. 数字+字母混排行（半角等宽）检测修复（2026-12-30）

### 24.1 现象
- 用户截图 `130/90mmHg` 行（体检表血压）。替换结果字形明显比原字粗大、变宽（原字高 23–24 px 的瘦长半角宋体数字，替换成 `Baskerville` 后 m/H 撑开、整行被压挤），与「识别位置/字体」的老问题同源。
- 实测该区域：`cell_width 0.0`，最佳字体 `Baskerville 0.744`（Songti 只排 0.730），字体落到西文比例衬线。

### 24.2 根因
- 该行原图为**半角等宽宋体 ASCII**：每个字符占 17 px 格栅，墨迹宽 170 px / 10 字 = 17。
- `FontSampler._estimate_cell_width` 旧判据串有问题：
  1. 先用**列投影 runs** 要求 `len(runs) ≥ 3`：扫描模糊下字间只剩 1 px 缝，clean 后全并成一段 → 提前 `return 0.0`。
  2. 之后取高字左缘间隔 `gaps = [16,16,18,18,17,35,35]`（`mH` 粘连成一个连通域 → `35` = 2 格），再算 `median=25.5` 与 `spread/cell=0.52 > 0.42` → 判为比例字体。
  3. 于是 `cell_width=0`，`_match_fonts` 的 `halfwidth_cjk` 分支（依赖 `cell_width > 4`）不启用，没有 Songti 先验，落到 Baskerville。
- 同类行 `169cm`/`58kg` 因未被粘连侥幸通过，但 `130/90mmHg` 必挂。

### 24.3 改动（`app/font_sampler.py::_estimate_cell_width`）
- 删掉「列投影 runs 数量」前置门槛，直接走连通域字形框（`area ≥ 12, bh ≥ 5`）；`body_h` 取字高 p90，`tall = bh ≥ 0.72·body_h`。
- 间隔序列改为**整数倍格栅拟合**：候选 cell 为每个 gap 的 `g/k`（k=1..4，且 `0.35·body_h ≤ c ≤ 2.4·body_h`），
  - 要求至少 **2 个单格 gap**（防止整行近似全粘连时把 2 倍格当一格）；
  - 每个 gap 取 `k=round(g/c)`，误差 `|g-k·c|/c` 需 **max ≤ 0.18 且 mean ≤ 0.09**；
  - 以 `mean + 0.5·max` 选最优，cell 用 `mean(g/k)` 精修（多格 gap 平均掉 ±1 px 舍入）。
- `_is_halfwidth_line` 的 `ink_w/n` 35% 交叉校验保持不变。
- 未改字体匹配/渲染端：`cell_width` 一旦正确输出，`_match_fonts` 的 `halfwidth_cjk` 分支自动生效（宋体先验 +0.03、只保留 CJK 字体候选），渲染走 `_draw_cell_line` 格栅（`cell_width=17.14`）。
- 说明：旧判据（median ± spread）对 1px 缝敏感是系统性缺陷，不是阈值松紧问题；新判据对比例字体（Times/Baskerville/Arial/Georgia/Charter）在清晰与模糊+膨胀样本上仍全部拒绝（`0.0`）。

### 24.4 验证
- 真实会话 `temp/7d46c959-…`（1322×1737）：
  - `130/90mmHg`：`cell 17.14`、`font_size 36→37`、最佳 `Songti 0.76`（原 Baskerville 0.744）；`applied cell_width=17.14, ink_shift=[10,2]`。
  - `169cm`：`cell 16.0`、`Songti 0.78`；`58kg`：`cell 17.33`、`Songti 0.701`。
  - 端到端替换（改字为 `135/85mmHg` / `170cm` / `60kg`）对比图 `/tmp/cmp_diff3.png`：墨迹框 `x=[344,510] y=[704,734]` vs 原 `[343,512][704,735]`，数字高度 23–24、格宽 16–17 吻合；`169cm→170cm` 宽 77 vs 85（同为 5 字，末位 m 略窄，属字体近似）。
  - 整表回归（`/api/auto-detect` 44 框 + `/api/analyze-text` 分批）：只有这 3 个纯 ASCII 行为半角等宽，其余 41 个中文框 `cell_width=0`、`Songti` 不受影响。
- 字体匹配不再落到 Baskerville；`sample()` 返回 `cell_width`、`applied.cell_width` 均正确。

### 24.5 测试
- `tests/test_font_state.py` 新增：
  - `test_cell_width_detects_merged_blurred_monospace_line`（Menlo 26px + 高斯 0.6 + 3px 膨胀 → 旧算法 0、新算法 ≈15.7）；
  - `test_cell_width_blurred_proportional_stays_rejected`（Times/Baskerville/Arial 同条件仍 0）。
- `pytest -q` **126 passed**。
- 已知残留：`58kg` 的 `g` 降部会让 `body_h` 偏大（32）但 `cell` 仍检出 17.33，正常；`130/90mmHg` 采样 `text` 字段仍为 `None`（OCR 走 `ocr_hint`），不影响。
