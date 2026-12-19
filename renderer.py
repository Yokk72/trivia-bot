import datetime
import html as html_lib
from jinja2 import Template
from playwright.sync_api import sync_playwright

LANG_LABELS = {
    "ja": "日本語版", "en": "英語版", "fr": "フランス語版",
    "de": "ドイツ語版", "es": "スペイン語版", "it": "イタリア語版"
}


def apply_highlights(text: str, phrases: list[str]) -> str:
    escaped = html_lib.escape(text)
    for p in phrases:
        if not p or len(p) < 2:
            continue
        esc_p = html_lib.escape(p)
        if esc_p in escaped:
            escaped = escaped.replace(esc_p, f'<span class="hl">{esc_p}</span>', 1)
    return escaped


def _format_source_lines(cand: dict) -> tuple[str, str]:
    lang_label = LANG_LABELS.get(cand["effective_lang"], f"{cand['effective_lang']}語版")
    wiki_line = f"Wikipedia（{lang_label}）「{cand['effective_title']}」"

    parts = []
    if cand.get("image_artist"):
        parts.append(cand["image_artist"])
    parts.append(cand.get("image_source_site") or "Wikimedia Commons")
    if cand.get("image_license"):
        parts.append(cand["image_license"])
    prefix = "参考画像 " if cand.get("is_external_image") else "画像 "
    img_line = prefix + " / ".join(parts)
    return wiki_line, img_line


def build_render_data(bundle, selected_candidates: list[dict], now_jst: datetime.datetime) -> dict:
    cand_map = {c["candidate_id"]: c for c in selected_candidates}
    fallback_list = list(selected_candidates)

    date_str = now_jst.strftime("%Y.%m.%d")
    tomorrow_jst = now_jst + datetime.timedelta(days=1)
    tomorrow_str = tomorrow_jst.strftime("%Y.%m.%d")

    rendered_articles = []
    for i, art in enumerate(bundle.articles):
        cand = cand_map.get(art.selected_candidate_id) or fallback_list[i % len(fallback_list)]

        blocks = []
        for p in art.intro_paragraphs:
            blocks.append({"type": "paragraph", "html": apply_highlights(p.text, p.highlighted_phrases)})
        if art.subhead:
            blocks.append({"type": "subhead", "text": art.subhead})
        for p in art.detail_paragraphs:
            blocks.append({"type": "paragraph", "html": apply_highlights(p.text, p.highlighted_phrases)})

        source_wiki, source_image = _format_source_lines(cand)

        rendered_articles.append({
            "category": art.category,
            "title": art.title,
            "keyfact_col1": art.keyfact_col1,
            "keyfact_col2": art.keyfact_col2,
            "image_url": cand["image_url"],
            "url": cand["effective_url"],
            "qid": cand.get("qid", ""),
            "caption": art.caption,
            "body_blocks": blocks,
            "source_wiki": source_wiki,
            "source_image": source_image,
        })

    return {
        "date_str": date_str,
        "tomorrow_str": tomorrow_str,
        "articles": rendered_articles,
        "tomorrow_preview": bundle.tomorrow_titles,
    }


def render_png_from_data(render_data: dict, out_path: str):
    with open("template.html", "r", encoding="utf-8") as f:
        tpl_str = f.read()

    html_out = Template(tpl_str).render(**render_data)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1800, "height": 2800}, device_scale_factor=1)
        page.set_content(html_out, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.evaluate("""
        () => Promise.all(
            Array.from(document.images).map(img =>
                img.complete ? Promise.resolve() : new Promise(res => { img.onload = res; img.onerror = res; })
            )
        )
        """)

        layout_stats = page.evaluate("""
        () => {
            const root = document.documentElement;
            const pageEl = document.querySelector('.newspaper-page');
            const topLeft = document.querySelector('.top-left-col');
            const topRight = document.querySelector('.top-right-content');
            const topImg = document.querySelector('.top-fig img');
            const topHeader = document.querySelector('.top-left-col .article-header');
            const topCap = document.querySelector('.top-fig .caption');

            function fitTitles() {
                document.querySelectorAll('.article-title').forEach(el => {
                    const isTop = !!el.closest('.top-article');
                    const baseFs = isTop ? 46 : 40;
                    const minFs = isTop ? 34 : 30;
                    el.style.fontSize = baseFs + 'px';
                    const textLen = el.textContent.trim().length;
                    if (textLen <= 16) {
                        for (let fs = baseFs; fs >= minFs; fs -= 1) {
                            el.style.fontSize = fs + 'px';
                            const lh = parseFloat(window.getComputedStyle(el).lineHeight);
                            if (el.getBoundingClientRect().height <= lh * 1.55) break;
                        }
                    }
                });
            }

            function optimizeTopRow() {
                // リセット
                topImg.style.height = 'auto';
                topImg.classList.remove('auto-crop');

                // 1) まず切り抜きなしで左幅 42%〜56% を探索して左右下端のズレを最小化
                let bestPct = 50;
                let bestDiff = Infinity;
                for (let pct = 42; pct <= 56; pct += 2) {
                    root.style.setProperty('--top-left-pct', pct + '%');
                    fitTitles();
                    const leftH = topLeft.getBoundingClientRect().height;
                    const rightH = topRight.getBoundingClientRect().height;
                    const diff = Math.abs(leftH - rightH);
                    if (diff < bestDiff) {
                        bestDiff = diff;
                        bestPct = pct;
                    }
                }
                root.style.setProperty('--top-left-pct', bestPct + '%');
                fitTitles();

                // 2) それでも左側（写真）が右側本文より 45px 以上飛び出す場合（縦長写真等）は、
                //    右側本文の下端に合わせて写真を自然トリミングし、右側の巨大な余白を根絶
                const leftH = topLeft.getBoundingClientRect().height;
                const rightH = topRight.getBoundingClientRect().height;
                let cropped = false;
                if (leftH - rightH > 45) {
                    root.style.setProperty('--top-left-pct', '50%');
                    fitTitles();
                    const updatedRightH = topRight.getBoundingClientRect().height;
                    const headerH = topHeader.getBoundingClientRect().height + 10;
                    const capH = topCap.getBoundingClientRect().height + 6;
                    const targetImgH = Math.max(280, Math.round(updatedRightH - headerH - capH));
                    topImg.style.height = targetImgH + 'px';
                    topImg.classList.add('auto-crop');
                    cropped = true;
                    bestPct = 50;
                }
                const finalDiff = Math.round(Math.abs(topLeft.getBoundingClientRect().height - topRight.getBoundingClientRect().height));
                return { bestPct, bestDiff: finalDiff, cropped };
            }

            function optimizeBottomRow() {
                const bodyFs = parseFloat(window.getComputedStyle(document.querySelector('.body-text')).fontSize) || 22.5;
                document.querySelectorAll('.bottom-article-dynamic').forEach(article => {
                    article.classList.remove('mode-c');
                    article.classList.add('mode-a');

                    const img = article.querySelector('.fig-left img');
                    img.style.height = 'auto';
                    img.classList.remove('auto-crop');

                    const aspect = (img && img.naturalHeight) ? (img.naturalWidth / img.naturalHeight) : 1.33;
                    let figPct = 44;
                    if (aspect < 0.85) {
                        figPct = 38;
                        // 極端に縦長な写真は高さを抑えて回り込みバランスを維持
                        img.style.height = '260px';
                        img.classList.add('auto-crop');
                    } else if (aspect < 1.1) {
                        figPct = 41;
                    } else if (aspect > 1.7) {
                        figPct = 47;
                        img.style.height = '210px';
                        img.classList.add('auto-crop');
                    }
                    article.style.setProperty('--fig-w', figPct + '%');

                    const style = window.getComputedStyle(article);
                    const padL = parseFloat(style.paddingLeft) || 0;
                    const padR = parseFloat(style.paddingRight) || 0;
                    const boxWidth = article.clientWidth - padL - padR;
                    const imgWidth = boxWidth * (figPct / 100);
                    const kfEl = article.querySelector('.keyfact-vertical');
                    const kfWidth = kfEl ? kfEl.offsetWidth : 84;
                    const available = boxWidth - imgWidth - kfWidth - 26;

                    if (available < bodyFs * 8.0) {
                        article.classList.remove('mode-a');
                        article.classList.add('mode-c');
                    }
                });
            }

            // 1. 縦横比 2:3（約1.50）に最も近いページ幅を探索
            let bestWidth = 1480;
            let bestRatioErr = Infinity;
            for (const w of [1400, 1440, 1480, 1520, 1560]) {
                root.style.setProperty('--page-width', w + 'px');
                optimizeTopRow();
                optimizeBottomRow();
                const ratio = pageEl.scrollHeight / w;
                const err = Math.abs(ratio - 1.50);
                if (err < bestRatioErr) {
                    bestRatioErr = err;
                    bestWidth = w;
                }
            }
            root.style.setProperty('--page-width', bestWidth + 'px');
            const topInfo = optimizeTopRow();
            optimizeBottomRow();

            // 2. 左下出典欄の高さ上限（全体の12.5%）制御
            const sourcesEl = document.querySelector('.sources-box');
            if (sourcesEl) {
                for (let sfs = 15.5; sfs >= 12.5; sfs -= 0.5) {
                    root.style.setProperty('--sources-size', sfs + 'px');
                    if (sourcesEl.getBoundingClientRect().height <= pageEl.scrollHeight * 0.125) break;
                }
            }

            // 3. 右下「明日の雑学3選」フォントサイズ最大化
            const previewItems = Array.from(document.querySelectorAll('.preview-item'));
            let finalPreviewFs = 32;
            if (previewItems.length) {
                for (let fs = 44; fs >= 22; fs -= 1) {
                    root.style.setProperty('--preview-font-size', fs + 'px');
                    const fits = previewItems.every(el => el.scrollWidth <= el.clientWidth + 1);
                    if (fits) {
                        finalPreviewFs = fs;
                        break;
                    }
                }
            }

            return {
                width: pageEl.offsetWidth,
                height: pageEl.offsetHeight,
                ratio: +(pageEl.offsetHeight / pageEl.offsetWidth).toFixed(2),
                topLeftPct: topInfo.bestPct,
                topDiffPx: topInfo.bestDiff,
                topCropped: topInfo.cropped,
                previewFs: finalPreviewFs
            };
        }
        """)

        print(f"[INFO] Auto-Layout最適化結果: {layout_stats}")
        page.locator(".newspaper-page").screenshot(path=out_path, type="png")
        browser.close()
