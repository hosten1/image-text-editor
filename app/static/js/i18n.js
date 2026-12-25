/* ============================================================
   Image Text Editor — i18n (简体中文 / English)
   Usage:
     t('key', {name: 'x'})           → translated string
     setLang('zh' | 'en')            → switch language (persists)
     applyI18n(root)                 → translate [data-i18n*] elements
   HTML attributes:
     data-i18n="key"                 → textContent
     data-i18n-html="key"            → innerHTML (trusted strings only)
     data-i18n-placeholder="key"     → placeholder attribute
     data-i18n-title="key"           → title attribute
     data-i18n-aria-label="key"      → aria-label attribute
   ============================================================ */

(function (global) {
  'use strict';

  const STRINGS = {
    zh: {
      'app.title': '图片文字编辑器',
      'app.logo': '🖼 图片文字编辑器',
      'app.subtitle': '智能修复 · 擦除文字 · 重新排版',
      'status.check': '⟳ 状态检测',
      'step.upload': '上传图片',
      'step.mask': '涂抹遮罩',
      'step.inpaint': '修复背景',
      'step.text': '添加文字',
      'step.save': '保存图片',
      'step.batch': '批量处理',
      'step.findreplace': '查找替换',
      'drop.drag': '将图片拖到此处',
      'drop.or': '或',
      'drop.choose': '选择图片',
      'drop.hint': 'PNG · JPG · WEBP · BMP · TIFF（最大 50 MB）',
      'zoom.out': '缩小',
      'zoom.in': '放大',
      'zoom.fit': '适应窗口',

      'p1.title': '步骤 1 — 上传图片',
      'p1.hint': '上传一张包含需要擦除并替换文字的图片。',
      'p1.open': '📂 打开图片…',
      'p1.next': '下一步：涂抹遮罩 →',

      'p2.title': '步骤 2 — 涂抹遮罩',
      'p2.hint_html': '涂抹要<strong>擦除</strong>的文字区域；也可以点击<strong>自动识别</strong>，让 AI 帮你找出文字。',
      'p2.autodetect': '🔍 自动识别文字',
      'p2.or_manual': '或手动涂抹',
      'tool.brush': '画笔',
      'tool.eraser': '橡皮擦',
      'tool.undo': '撤销',
      'tool.redo': '重做',
      'tool.clear': '清空遮罩',
      'p2.brush_size': '画笔大小',
      'p2.mask_opacity': '遮罩不透明度',
      'p2.show_mask': '显示遮罩层',
      'btn.prev': '← 上一步',
      'p2.next': '下一步：修复背景 →',

      'p3.title': '步骤 3 — 修复背景',
      'p3.hint': 'AI 会填充被遮罩的区域，重建背景。',
      'p3.engine': '引擎',
      'p3.model': '模型',
      'model.lama': 'LaMa — 快速且自然（推荐）',
      'model.mat': 'MAT — 复杂背景',
      'model.zits': 'ZITS — 精细细节',
      'model.sd': 'SD Inpainting — Stable Diffusion 重绘',
      'model.sd_local': 'SD 1.5（本地模型）',
      'p3.prompt': '正向提示词',
      'p3.prompt_ph': '无缝衔接的装饰背景，高细节…',
      'p3.neg_prompt': '负向提示词',
      'p3.neg_ph': '文字、水印、模糊…',
      'p3.running': '运行中…',
      'p3.inpaint': '✨ 开始修复',
      'p3.next': '下一步：添加文字 →',

      'p4.title': '步骤 4 — 添加文字',
      'p4.hint': '点击画布定位文字位置，然后设置样式并应用。',
      'p4.sample_label': '原始文字参考：',
      'p4.reapply': '↺ 重新应用采样样式',
      'p4.content': '文字内容',
      'p4.content_ph': '在这里输入文字…',
      'p4.font_size': '字号',
      'p4.color': '颜色',
      'p4.font': '字体',
      'font.default': '系统默认',
      'p4.load_fonts': '加载字体',
      'p4.stroke_w': '描边宽度',
      'p4.stroke_color': '描边颜色',
      'p4.opacity': '不透明度',
      'p4.position': '位置（点击画布设置）',
      'p4.autofit': '📐 自动适配遮罩区域大小（自动缩放字号）',
      'p4.apply': '✓ 应用文字',
      'p4.ai_reset': '🤖 重置为 AI 自动排版',
      'p4.undo': '↩ 撤销上次文字',
      'p4.next': '下一步：保存图片 →',

      'p5.title': '步骤 5 — 保存图片',
      'p5.hint_html': '将最终图片保存到 <code>output/</code>，或直接下载。',
      'p5.filename': '文件名',
      'p5.compare': '效果对比',
      'p5.final': '最终效果',
      'p5.original': '原图',
      'p5.inpainted': '修复后',
      'p5.save': '💾 保存到 output/',
      'p5.download': '⬇ 下载图片',
      'p5.restart': '🔄 重新开始',

      'batch.title': '⚡ 批量文字替换',
      'batch.hint_html': '自动处理文件夹中的<strong>所有图片</strong>——识别文字、擦除文字，并按原字体和原位置重新渲染替换文字。',
      'batch.folder': '源文件夹',
      'batch.scan': '扫描',
      'batch.repl': '替换文字',
      'batch.repl_chip': '应用到所有识别到的文字',
      'batch.repl_ph': '输入要填入每个识别区域的文字…',
      'batch.per_region': '按区域单独设置',
      'batch.optional': '可选',
      'batch.hide': '隐藏',
      'batch.show': '显示',
      'batch.font_size_ov': '字号覆盖',
      'batch.px_optional': 'px，可选',
      'batch.auto': '自动',
      'batch.color_ov': '颜色覆盖',
      'batch.auto_detect': '自动识别',
      'batch.model': '修复模型',
      'model.lama_short': 'LaMa（推荐）',
      'batch.prompt': '修复提示词',
      'batch.prompt_ph': '无缝背景…',
      'batch.processing': '处理中…',
      'batch.run': '🚀 开始批量替换',
      'batch.view_log': '📋 查看日志',
      'batch.found_images': '在 <code>{folder}</code> 中找到 <strong>{n}</strong> 张图片',
      'batch.sending': '正在发送到服务器…',
      'batch.processing_long': '正在处理…可能需要几分钟',
      'batch.done': '完成 ✓',
      'batch.error': '出错',
      'batch.stat_success': '成功',
      'batch.stat_no_text': '无文字',
      'batch.stat_failed': '失败',
      'batch.regions': '→ {out}（{n}/{total} 个区域）',
      'batch.log_path': '日志：',

      'fr.title': '🔤 查找并替换文字',
      'fr.hint': '上传图片，输入要查找的文字和替换后的文字。AI 会自动定位文字，无需涂抹遮罩。',
      'fr.drop_hint': 'PNG · JPG · WEBP · BMP · TIFF',
      'fr.change': '✕ 更换图片',
      'fr.preview_alt': '预览',
      'fr.pairs': '查找 → 替换 对照',
      'fr.add_pair': '＋ 添加一组',
      'fr.model': '修复模型',
      'model.mat_doc': 'MAT — 文档（默认）',
      'model.lama_fast': 'LaMa — 快速且自然',
      'fr.font': '指定字体',
      'fr.font_ph': '例如 Arial',
      'fr.autorotate': '自动校正旋转 / 倾斜的图片',
      'fr.run': '🔤 开始查找替换',
      'fr.result_title': '处理结果',
      'fr.result_alt': '结果',
      'fr.download': '⬇ 下载结果',
      'fr.again': '🔄 换一张图片继续替换',
      'fr.find_ph': '查找…',
      'fr.replace_ph': '替换为…',
      'fr.delete_pair': '删除这一组',
      'fr.not_found': '未找到：',

      'modal.title': '新文字要写什么？',
      'modal.hint_html': '原始文字已由 AI 视觉识别。请在下方输入<strong>替换文字</strong>，它会以相同的字体和颜色自动适配并填入遮罩区域。',
      'modal.orig_label': '原始文字（Groq OCR 识别）',
      'modal.new_label': '填入遮罩区域的新文字',
      'modal.new_ph': '输入修正后的文字或替换文字…',
      'modal.skip': '跳过（不添加文字）',
      'modal.place': '✨ 将文字填入遮罩区域',

      'ar.title': '自动识别到的文字区域',
      'ar.hint_before': 'AI 共识别到',
      'ar.hint_after': '处文字区域。可为每个区域分别输入替换文字，或使用全局替换应用到全部区域。',
      'ar.global': '全局替换',
      'ar.global_chip': '应用到所有未单独设置的区域',
      'ar.global_ph': '输入替换文字…',
      'ar.model': '修复模型',
      'ar.font_size': '字号覆盖',
      'ar.font_size_chip': 'px，留空 = 自动',
      'ar.auto': '自动',
      'ar.color': '颜色覆盖',
      'ar.color_chip': '留空 = 从图片自动识别',
      'ar.color_auto': '从原图自动识别颜色',
      'ar.cancel': '取消',
      'ar.apply': '✓ 应用替换',
      'ar.region_ph': '替换文字…',

      'loading.default': '处理中…',

      'msg.upload_first': '请先上传图片。',
      'msg.choose_image': '请选择图片文件。',
      'msg.uploading': '正在上传…',
      'msg.upload_failed': '上传失败',
      'msg.upload_ok': '图片上传成功 ✓',
      'msg.no_image': '尚未加载图片。',
      'msg.paint_mask_first': '请先在文字上涂抹遮罩。',
      'msg.inpainting': '正在修复背景…可能需要 10–60 秒',
      'msg.inpaint_failed': '修复失败',
      'msg.inpaint_ok': '背景修复完成 ✓',
      'msg.no_sample': '暂无可用的 AI 采样，请先执行背景修复。',
      'msg.retypesetting': '正在按 AI 样式重新排版…',
      'msg.reset_ai_ok': '已重置为 AI 自动排版 ✓',
      'msg.no_text_to_compose': '没有可合成的文字',
      'msg.compose_failed': '合成失败',
      'msg.modal_fallback': '页面中未找到弹窗元素，改用浏览器原生输入框。请强制刷新（Ctrl+Shift+R / Cmd+Shift+R）加载新界面。',
      'msg.prompt_original': '原始文字（识别结果）：{orig}',
      'msg.prompt_question': '新文字要写什么？它会自动填入遮罩区域。',
      'msg.none': '（无）',
      'msg.placing_text': '正在放置文字…',
      'msg.text_placed': '文字已放置 ✓',
      'msg.no_text_recognized': '（未识别到文字）',
      'msg.enter_replacement': '请先输入替换文字。',
      'msg.placing': '⏳ 正在放置…',
      'msg.text_placed_named': '文字“{text}”已放置 ✓',
      'msg.no_sample_data': '暂无采样数据，请先涂抹遮罩并执行背景修复。',
      'msg.sample_applied': '已应用采样样式：{font}',
      'msg.enter_text': '请先输入文字。',
      'msg.autofit_text': '正在按遮罩区域自动适配文字…',
      'msg.applying_text': '正在应用文字…',
      'msg.text_applied': '文字已应用 ✓',
      'msg.text_overlay_failed': '文字叠加失败',
      'msg.undoing': '正在撤销…',
      'msg.undo_ok': '已撤销上次文字',
      'msg.fonts_loaded': '已加载 {n} 个字体',
      'msg.fonts_failed': '字体加载失败：{e}',
      'msg.saving': '正在保存…',
      'msg.save_failed': '保存失败',
      'msg.saved_to': '✓ 已保存到 <code>output/{name}</code>',
      'msg.save_ok': '图片已保存 ✓',
      'msg.confirm_restart': '确定要重新开始吗？当前会话将被清空。',
      'msg.scan_failed': '扫描失败',
      'msg.no_images': '未找到可处理的图片。',
      'msg.scan_error': '扫描出错：{e}',
      'msg.batch_failed': '批量处理失败',
      'msg.batch_done': '批量处理完成：成功 {ok}/{total}',
      'msg.no_log': '暂无批量处理记录。',
      'msg.log_failed': '日志读取失败：{e}',
      'msg.detecting': '⏳ 正在识别…',
      'msg.detect_failed': '识别失败',
      'msg.no_text_detected': '⚠ 未检测到文字——请尝试手动涂抹遮罩。',
      'msg.detected_regions': '🔍 通过 <em>{method}</em> 识别到 <strong>{n}</strong> 处文字区域。',
      'msg.replace_btn': '替换…',
      'msg.detect_ok': '已识别到 {n} 处文字区域 ✓',
      'msg.enter_region_text': '请至少为一个区域输入替换文字。',
      'msg.auto_replacing': '正在修复背景并渲染替换文字…',
      'msg.auto_replace_failed': '自动替换失败',
      'msg.replaced_regions': '已替换 {n} 处区域 ✓',
      'msg.add_find_word': '请至少添加一个要查找的词。',
      'msg.finding_replacing': '正在查找并替换文字…',
      'msg.replaced_words': '✓ 已替换 {n} 处文字',
      'msg.no_match': '未找到匹配文字。识别到的词：{words}',
      'msg.replace_failed': '替换失败',
      'msg.network_error': '网络错误：{e}',

      'sample.detected_style': '检测到的样式：',
      'sample.bold': '粗体',
      'sample.italic': '斜体',
      'sample.serif': '衬线体',
      'sample.sans': '无衬线体',
      'sample.region': '区域 {w}×{h}px',
      'sample.groq': '🤖 Groq 识别结果：',
      'sample.confidence': '置信度：{v}',
      'sample.ocr': 'OCR 文字：',
      'sample.position': '位置：({x}, {y}) · 尺寸 {w}×{h}px',
      'sample.best_font': '最佳匹配字体：',
    },

    en: {
      'app.title': 'Image Text Editor',
      'app.logo': '🖼 Image Text Editor',
      'app.subtitle': 'Smart inpainting · Erase text · Re-typeset',
      'status.check': '⟳ Check status',
      'step.upload': 'Upload',
      'step.mask': 'Mask',
      'step.inpaint': 'Inpaint',
      'step.text': 'Add Text',
      'step.save': 'Save',
      'step.batch': 'Batch',
      'step.findreplace': 'Find & Replace',
      'drop.drag': 'Drag an image here',
      'drop.or': 'or',
      'drop.choose': 'Choose Image',
      'drop.hint': 'PNG · JPG · WEBP · BMP · TIFF (max 50 MB)',
      'zoom.out': 'Zoom out',
      'zoom.in': 'Zoom in',
      'zoom.fit': 'Fit to window',

      'p1.title': 'Step 1 — Upload Image',
      'p1.hint': 'Upload an image containing text you want to erase and replace.',
      'p1.open': '📂 Open image…',
      'p1.next': 'Next: Paint mask →',

      'p2.title': 'Step 2 — Paint Mask',
      'p2.hint_html': 'Paint over the text you want to <strong>erase</strong>; or click <strong>Auto-detect</strong> and let AI find the text for you.',
      'p2.autodetect': '🔍 Auto-detect text',
      'p2.or_manual': 'or paint manually',
      'tool.brush': 'Brush',
      'tool.eraser': 'Eraser',
      'tool.undo': 'Undo',
      'tool.redo': 'Redo',
      'tool.clear': 'Clear mask',
      'p2.brush_size': 'Brush size',
      'p2.mask_opacity': 'Mask opacity',
      'p2.show_mask': 'Show mask layer',
      'btn.prev': '← Back',
      'p2.next': 'Next: Inpaint background →',

      'p3.title': 'Step 3 — Inpaint Background',
      'p3.hint': 'AI fills the masked area and rebuilds the background.',
      'p3.engine': 'Engine',
      'p3.model': 'Model',
      'model.lama': 'LaMa — Fast and natural (recommended)',
      'model.mat': 'MAT — Complex backgrounds',
      'model.zits': 'ZITS — Fine details',
      'model.sd': 'SD Inpainting — Stable Diffusion redraw',
      'model.sd_local': 'SD 1.5 (local model)',
      'p3.prompt': 'Positive prompt',
      'p3.prompt_ph': 'Seamless decorative background, high detail…',
      'p3.neg_prompt': 'Negative prompt',
      'p3.neg_ph': 'text, watermark, blurry…',
      'p3.running': 'Running…',
      'p3.inpaint': '✨ Start Inpainting',
      'p3.next': 'Next: Add text →',

      'p4.title': 'Step 4 — Add Text',
      'p4.hint': 'Click the canvas to position the text, then adjust the style and apply.',
      'p4.sample_label': 'Original text reference:',
      'p4.reapply': '↺ Re-apply sampled style',
      'p4.content': 'Text content',
      'p4.content_ph': 'Type your text here…',
      'p4.font_size': 'Font size',
      'p4.color': 'Color',
      'p4.font': 'Font',
      'font.default': 'System default',
      'p4.load_fonts': 'Load fonts',
      'p4.stroke_w': 'Stroke width',
      'p4.stroke_color': 'Stroke color',
      'p4.opacity': 'Opacity',
      'p4.position': 'Position (click canvas to set)',
      'p4.autofit': '📐 Auto-fit masked area (auto-scale font size)',
      'p4.apply': '✓ Apply Text',
      'p4.ai_reset': '🤖 Reset to AI auto layout',
      'p4.undo': '↩ Undo last text',
      'p4.next': 'Next: Save image →',

      'p5.title': 'Step 5 — Save Image',
      'p5.hint_html': 'Save the final image to <code>output/</code>, or download it directly.',
      'p5.filename': 'Filename',
      'p5.compare': 'Compare',
      'p5.final': 'Final',
      'p5.original': 'Original',
      'p5.inpainted': 'Inpainted',
      'p5.save': '💾 Save to output/',
      'p5.download': '⬇ Download image',
      'p5.restart': '🔄 Start over',

      'batch.title': '⚡ Batch Text Replacement',
      'batch.hint_html': 'Automatically process <strong>all images</strong> in a folder — detect text, erase it, and re-render the replacement in the original font and position.',
      'batch.folder': 'Source folder',
      'batch.scan': 'Scan',
      'batch.repl': 'Replacement text',
      'batch.repl_chip': 'Applies to all detected text',
      'batch.repl_ph': 'Text to fill in each detected region…',
      'batch.per_region': 'Per-region overrides',
      'batch.optional': 'Optional',
      'batch.hide': 'Hide',
      'batch.show': 'Show',
      'batch.font_size_ov': 'Font size override',
      'batch.px_optional': 'px, optional',
      'batch.auto': 'Auto',
      'batch.color_ov': 'Color override',
      'batch.auto_detect': 'Auto-detect',
      'batch.model': 'Inpainting model',
      'model.lama_short': 'LaMa (recommended)',
      'batch.prompt': 'Inpaint prompt',
      'batch.prompt_ph': 'Seamless background…',
      'batch.processing': 'Processing…',
      'batch.run': '🚀 Start Batch Replace',
      'batch.view_log': '📋 View log',
      'batch.found_images': 'Found <strong>{n}</strong> images in <code>{folder}</code>',
      'batch.sending': 'Sending to server…',
      'batch.processing_long': 'Processing… this may take a few minutes',
      'batch.done': 'Done ✓',
      'batch.error': 'Error',
      'batch.stat_success': 'succeeded',
      'batch.stat_no_text': 'no text',
      'batch.stat_failed': 'failed',
      'batch.regions': '→ {out} ({n}/{total} regions)',
      'batch.log_path': 'Log:',

      'fr.title': '🔤 Find & Replace Text',
      'fr.hint': 'Upload an image, enter the text to find and its replacement. AI locates the text automatically — no mask needed.',
      'fr.drop_hint': 'PNG · JPG · WEBP · BMP · TIFF',
      'fr.change': '✕ Change image',
      'fr.preview_alt': 'Preview',
      'fr.pairs': 'Find → Replace pairs',
      'fr.add_pair': '＋ Add pair',
      'fr.model': 'Inpainting model',
      'model.mat_doc': 'MAT — Documents (default)',
      'model.lama_fast': 'LaMa — Fast and natural',
      'fr.font': 'Font override',
      'fr.font_ph': 'e.g. Arial',
      'fr.autorotate': 'Auto-correct rotated / skewed images',
      'fr.run': '🔤 Find & Replace',
      'fr.result_title': 'Result',
      'fr.result_alt': 'Result',
      'fr.download': '⬇ Download result',
      'fr.again': '🔄 Replace in another image',
      'fr.find_ph': 'Find…',
      'fr.replace_ph': 'Replace with…',
      'fr.delete_pair': 'Delete this pair',
      'fr.not_found': 'Not found:',

      'modal.title': 'What should the new text say?',
      'modal.hint_html': 'The original text was recognized by AI vision. Enter the <strong>replacement text</strong> below; it will be auto-fitted into the masked area with the same font and color.',
      'modal.orig_label': 'Original text (Groq OCR)',
      'modal.new_label': 'New text for the masked area',
      'modal.new_ph': 'Enter corrected or replacement text…',
      'modal.skip': "Skip (don't add text)",
      'modal.place': '✨ Place Text into Masked Area',

      'ar.title': 'Detected Text Regions',
      'ar.hint_before': 'AI detected',
      'ar.hint_after': 'text regions. Enter replacement text for each region, or use the global replacement for all of them.',
      'ar.global': 'Global replacement',
      'ar.global_chip': 'Applies to regions without custom text',
      'ar.global_ph': 'Enter replacement text…',
      'ar.model': 'Inpainting model',
      'ar.font_size': 'Font size override',
      'ar.font_size_chip': 'px, blank = auto',
      'ar.auto': 'Auto',
      'ar.color': 'Color override',
      'ar.color_chip': 'blank = auto-detect from image',
      'ar.color_auto': 'Auto-detect color from image',
      'ar.cancel': 'Cancel',
      'ar.apply': '✓ Apply Replacements',
      'ar.region_ph': 'Replacement text…',

      'loading.default': 'Processing…',

      'msg.upload_first': 'Please upload an image first.',
      'msg.choose_image': 'Please choose an image file.',
      'msg.uploading': 'Uploading…',
      'msg.upload_failed': 'Upload failed',
      'msg.upload_ok': 'Image uploaded ✓',
      'msg.no_image': 'No image loaded yet.',
      'msg.paint_mask_first': 'Please paint a mask over the text first.',
      'msg.inpainting': 'Inpainting… may take 10–60 seconds',
      'msg.inpaint_failed': 'Inpainting failed',
      'msg.inpaint_ok': 'Background inpainted ✓',
      'msg.no_sample': 'No AI sample available — run inpainting first.',
      'msg.retypesetting': 'Re-laying out with AI style…',
      'msg.reset_ai_ok': 'Reset to AI auto layout ✓',
      'msg.no_text_to_compose': 'No text to composite',
      'msg.compose_failed': 'Compositing failed',
      'msg.modal_fallback': 'Modal elements not found in the page; falling back to the native browser prompt. Please force-refresh (Ctrl+Shift+R / Cmd+Shift+R) to load the new UI.',
      'msg.prompt_original': 'Original text (OCR): {orig}',
      'msg.prompt_question': 'What should the new text say? It will be placed into the masked area.',
      'msg.none': '(none)',
      'msg.placing_text': 'Placing text…',
      'msg.text_placed': 'Text placed ✓',
      'msg.no_text_recognized': '(no text recognized)',
      'msg.enter_replacement': 'Please enter the replacement text first.',
      'msg.placing': '⏳ Placing…',
      'msg.text_placed_named': 'Text "{text}" placed ✓',
      'msg.no_sample_data': 'No sample data yet — paint a mask and run inpainting first.',
      'msg.sample_applied': 'Sampled style applied: {font}',
      'msg.enter_text': 'Please enter some text first.',
      'msg.autofit_text': 'Auto-fitting text to the masked area…',
      'msg.applying_text': 'Applying text…',
      'msg.text_applied': 'Text applied ✓',
      'msg.text_overlay_failed': 'Text overlay failed',
      'msg.undoing': 'Undoing…',
      'msg.undo_ok': 'Last text undone',
      'msg.fonts_loaded': 'Loaded {n} fonts',
      'msg.fonts_failed': 'Failed to load fonts: {e}',
      'msg.saving': 'Saving…',
      'msg.save_failed': 'Save failed',
      'msg.saved_to': '✓ Saved to <code>output/{name}</code>',
      'msg.save_ok': 'Image saved ✓',
      'msg.confirm_restart': 'Start over? The current session will be cleared.',
      'msg.scan_failed': 'Scan failed',
      'msg.no_images': 'No processable images found.',
      'msg.scan_error': 'Scan error: {e}',
      'msg.batch_failed': 'Batch processing failed',
      'msg.batch_done': 'Batch done: {ok}/{total} succeeded',
      'msg.no_log': 'No batch runs yet.',
      'msg.log_failed': 'Failed to read log: {e}',
      'msg.detecting': '⏳ Detecting…',
      'msg.detect_failed': 'Detection failed',
      'msg.no_text_detected': '⚠ No text detected — try painting the mask manually.',
      'msg.detected_regions': '🔍 Detected <strong>{n}</strong> text regions via <em>{method}</em>.',
      'msg.replace_btn': 'Replace…',
      'msg.detect_ok': 'Detected {n} text regions ✓',
      'msg.enter_region_text': 'Please enter replacement text for at least one region.',
      'msg.auto_replacing': 'Inpainting background and rendering replacement text…',
      'msg.auto_replace_failed': 'Auto-replace failed',
      'msg.replaced_regions': 'Replaced {n} regions ✓',
      'msg.add_find_word': 'Please add at least one word to find.',
      'msg.finding_replacing': 'Finding and replacing text…',
      'msg.replaced_words': '✓ Replaced {n} occurrences',
      'msg.no_match': 'No matching text found. Recognized words: {words}',
      'msg.replace_failed': 'Replace failed',
      'msg.network_error': 'Network error: {e}',

      'sample.detected_style': 'Detected style:',
      'sample.bold': 'Bold',
      'sample.italic': 'Italic',
      'sample.serif': 'Serif',
      'sample.sans': 'Sans-serif',
      'sample.region': 'Region {w}×{h}px',
      'sample.groq': '🤖 Groq result:',
      'sample.confidence': 'Confidence: {v}',
      'sample.ocr': 'OCR text:',
      'sample.position': 'Position: ({x}, {y}) · Size {w}×{h}px',
      'sample.best_font': 'Best matching font:',
    },
  };

  const STORAGE_KEY = 'ite_lang';
  const listeners = [];

  function detectInitialLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === 'zh' || saved === 'en') return saved;
    } catch (_) { /* ignore */ }
    // Default to Chinese to match the original UI; users can switch to EN
    // with the header toggle (the choice is remembered).
    return 'zh';
  }

  let current = detectInitialLang();

  function t(key, vars) {
    const table = STRINGS[current] || STRINGS.zh;
    let s = table[key];
    if (s === undefined) s = STRINGS.zh[key];
    if (s === undefined) return key;
    if (vars) {
      for (const k of Object.keys(vars)) {
        s = s.replace(new RegExp('\\{' + k + '\\}', 'g'), String(vars[k]));
      }
    }
    return s;
  }

  function getLang() { return current; }

  function applyI18n(root) {
    const scope = root || document;
    scope.querySelectorAll('[data-i18n]').forEach(el => {
      el.textContent = t(el.dataset.i18n);
    });
    scope.querySelectorAll('[data-i18n-html]').forEach(el => {
      el.innerHTML = t(el.dataset.i18nHtml);
    });
    scope.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      el.setAttribute('placeholder', t(el.dataset.i18nPlaceholder));
    });
    scope.querySelectorAll('[data-i18n-title]').forEach(el => {
      el.setAttribute('title', t(el.dataset.i18nTitle));
    });
    scope.querySelectorAll('[data-i18n-aria-label]').forEach(el => {
      el.setAttribute('aria-label', t(el.dataset.i18nAriaLabel));
    });
    scope.querySelectorAll('[data-i18n-alt]').forEach(el => {
      el.setAttribute('alt', t(el.dataset.i18nAlt));
    });
    if (scope === document) {
      document.documentElement.lang = current === 'zh' ? 'zh-CN' : 'en';
      document.querySelectorAll('.lang-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.lang === current);
      });
    }
  }

  function setLang(lang) {
    if (lang !== 'zh' && lang !== 'en') return;
    current = lang;
    try { localStorage.setItem(STORAGE_KEY, lang); } catch (_) { /* ignore */ }
    // Cookie lets the Flask backend localize its error messages too.
    document.cookie = 'lang=' + lang + '; path=/; max-age=31536000; SameSite=Lax';
    applyI18n();
    listeners.forEach(fn => {
      try { fn(lang); } catch (e) { console.error(e); }
    });
  }

  function onLangChange(fn) {
    if (typeof fn === 'function') listeners.push(fn);
  }

  global.t = t;
  global.getLang = getLang;
  global.setLang = setLang;
  global.applyI18n = applyI18n;
  global.onLangChange = onLangChange;

  // Apply as soon as the DOM is ready (before editor.js runs its own init).
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => applyI18n(), { once: true });
  } else {
    applyI18n();
  }
})(window);
