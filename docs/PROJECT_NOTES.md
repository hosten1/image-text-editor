# 图片文字编辑器 — 项目全量操作记录（会话交接文档）

> 目的：任何一个新会话读完这份文档，就能知道这个项目从哪来、本机怎么跑、已经改过什么、还剩什么待办、以及关键的设计取舍。
> 最后更新：2026-12-25 16:52（GMT+8）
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
| 测试 | `source venv_app/bin/activate && python -m pytest -q` → 38 passed |
| 本地 SD 模型 | 软链接 `models/iopaint_cache/stable_diffusion/v1-5-pruned-emaonly.safetensors` → `/Users/lym/Documents/luoyongmeng/works/stable-diffusion-webui/models/Stable-diffusion/v1-5-pruned-emaonly.safetensors` |
| 最近提交 | `3896bb1`（画面修复）← `fc12de1`（本地 OCR / 遮罩 / 字体匹配 / SD1.5）← `8aa5da3`（macOS 适配 + 汉化 + 语言切换） |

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
