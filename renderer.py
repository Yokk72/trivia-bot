import datetime
import html as html_lib
from jinja2 import Template
from playwright.sync_api import sync_playwright

LANG_LABELS = {
    "ja": "日本語版", "en": "英語版", "fr": "フランス語版",
    "de": "ドイツ語版", "es": "スペイン語版", "it": "イタリア語版"
}
WEEKDAYS_SHORT = ["月", "火", "水", "木", "金", "土", "日"]


def apply_highlights(text: str, phrases: list[str]) -> str:
    escaped = html_lib.escape(text)
    for p in phrases:
        if not p or len(p) < 2:
            continue
        esc_p = html_lib.escape(p)
        if esc_p in escaped:
            escaped = escaped.replace(esc_p, f'<span class="hl">{esc_p}</span>', 1)
    return escaped


def _format_source_lines(cand: dict, used_illustration: bool = False) -> tuple[str, str]:
    lang_label = LANG_LABELS.get(cand["effective_lang"], f"{cand['effective_lang']}語版")
    wiki_line = f"Wikipedia（{lang_label}）「{cand['effective_title']}」"

    if used_illustration:
        return wiki_line, "イラスト: AI生成"

    if not cand.get("image_url"):
        return wiki_line, ""

    parts = []
    artist = (cand.get("image_artist") or "").strip()
    if artist and artist.lower() != "unknown author":
        parts.append(artist)
    parts.append(cand.get("image_source_site") or "Wikimedia Commons")
    if cand.get("image_license"):
        parts.append(cand["image_license"])
    prefix = "関連画像:" if cand.get("image_source_kind") == "related" else "画像:"
    return wiki_line, prefix + " / ".join(parts)


def build_render_data(bundle, main_candidates: list[dict], mini_candidate: dict | None, now_jst: datetime.datetime) -> dict:
    cand_map = {c["candidate_id"]: c for c in main_candidates}
    fallback_list = list(main_candidates)

    date_str = f"{now_jst.strftime('%Y.%m.%d')}（{WEEKDAYS_SHORT[now_jst.weekday()]}）"
    tomorrow_jst = now_jst + datetime.timedelta(days=1)
    tomorrow_str = f"{tomorrow_jst.strftime('%Y.%m.%d')}（{WEEKDAYS_SHORT[tomorrow_jst.weekday()]}）"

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

        gen_uri = cand.get("generated_image_data_uri", "")
        used_illus = bool(gen_uri)
        final_img_url = gen_uri if used_illus else cand.get("image_url", "")
        caption = (art.caption or "").strip()
        if used_illus and "イラスト" not in caption:
            caption = f"{caption}（イラスト）"
        elif not used_illus:
            caption = caption.replace("（イラスト）", "").strip()

        source_wiki, source_image = _format_source_lines(cand, used_illustration=used_illus)
        rendered_articles.append({
            "category": art.category,
            "title": art.title,
            "keyfact_col1": art.keyfact_col1,
            "keyfact_col2": art.keyfact_col2,
            "image_url": final_img_url,
            "image_aspect": 1.0 if used_illus else float(cand.get("image_aspect") or 1.33),
            "is_ai_illustration": used_illus,
            "url": cand["effective_url"],
            "qid": cand.get("qid", ""),
            "caption": caption,
            "body_blocks": blocks,
            "source_wiki": source_wiki,
            "source_image": source_image,
        })

    # 実写真優先かつ最も横長な記事が確実に上段01（インデックス0）へ来るよう並び替えを保証
    if len(rendered_articles) >= 2:
        best_top_idx = max(
            range(len(rendered_articles)),
            key=lambda idx: (
                0 if rendered_articles[idx]["is_ai_illustration"] else (1 if rendered_articles[idx]["image_url"] else -1),
                rendered_articles[idx]["image_aspect"],
            ),
        )
        if best_top_idx != 0:
            rendered_articles[0], rendered_articles[best_top_idx] = (
                rendered_articles[best_top_idx],
                rendered_articles[0],
            )

    mini_data = None
    if mini_candidate and getattr(bundle, "mini_trivia", None):
        m = bundle.mini_trivia
        mini_gen_uri = mini_candidate.get("generated_image_data_uri", "")
        mini_used_illus = bool(mini_gen_uri)
        mini_final_img = mini_gen_uri if mini_used_illus else mini_candidate.get("image_url", "")

        raw_cap = (m.image_caption or "").strip().strip("()（）")
        if mini_used_illus and raw_cap and "イラスト" not in raw_cap:
            raw_cap = f"{raw_cap}・イラスト"
        formatted_cap = f"（{raw_cap}）" if raw_cap else ""

        mw, mi = _format_source_lines(mini_candidate, used_illustration=mini_used_illus)
        mini_data = {
            "title": m.title,
            "text": m.text,
            "image_url": mini_final_img,
            "is_ai_illustration": mini_used_illus,
            "image_caption": formatted_cap,
            "url": mini_candidate.get("effective_url", ""),
            "qid": mini_candidate.get("qid", ""),
            "source_wiki": mw,
            "source_image": mi,
        }

    return {
        "date_str": date_str,
        "tomorrow_str": tomorrow_str,
        "articles": rendered_articles,
        "mini_trivia": mini_data,
        "tomorrow_preview": bundle.tomorrow_preview_titles,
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
            const topLeftCol = document.querySelector('.top-left-col');
            const topRight = document.querySelector('.top-right-content');
            const topFig = document.querySelector('.top-fig');
            const topImg = document.querySelector('.top-fig img');
            const topHeader = document.querySelector('.top-left-col .article-header');
            const topCap = document.querySelector('.top-fig .caption');

            function fitTitles() {
                document.querySelectorAll('.article-title').forEach(el => {
                    const isTop = !!el.closest('.top-article');
                    const baseFs = isTop ? 46 : 40;
                    const minFs = isTop ? 34 : 30;
                    el.style.fontSize = baseFs + 'px';
                    if (el.textContent.trim().length <= 16) {
                        for (let fs = baseFs; fs >= minFs; fs -= 1) {
                            el.style.fontSize = fs + 'px';
                            const lh = parseFloat(window.getComputedStyle(el).lineHeight);
                            if (el.getBoundingClientRect().height <= lh * 1.55) break;
                        }
                    }
                });
            }

            function fitCaptionsKeepFontSize() {
                document.querySelectorAll('.caption').forEach(el => {
                    el.style.whiteSpace = 'nowrap';
                    el.style.letterSpacing = '0em';
                    if (el.scrollWidth <= el.clientWidth + 1) return;
                    let fitted = false;
                    for (let ls = -0.01; ls >= -0.07; ls -= 0.01) {
                        el.style.letterSpacing = ls.toFixed(2) + 'em';
                        if (el.scrollWidth <= el.clientWidth + 1) {
                            fitted = true;
                            break;
                        }
                    }
                    if (!fitted) {
                        el.style.letterSpacing = '0em';
                        el.style.whiteSpace = 'normal';
                    }
                });
            }

            function getTopRightRealHeight() {
                // align-self: start + display: flow-root に加え、子要素の最下端からも安全に実高さを算出
                const rect = topRight.getBoundingClientRect();
                let maxBottom = rect.top;
                Array.from(topRight.children).forEach(ch => {
                    const b = ch.getBoundingClientRect().bottom;
                    if (b > maxBottom) maxBottom = b;
                });
                return Math.max(rect.height, maxBottom - rect.top);
            }

            function optimizeTopRow() {
                if (topImg) {
                    topImg.style.height = 'auto';
                    topImg.style.width = '100%';
                    topImg.style.maxWidth = '100%';
                    topImg.classList.remove('auto-crop', 'fit-height-contain');
                }
                if (topFig) {
                    topFig.classList.remove('is-height-fitted');
                }

                // 1) 通常モード（幅100%・切り抜きなし）で左右の実高さ差が最小になる比率を探索
                let bestPct = 50, bestDiff = Infinity;
                for (let pct = 38; pct <= 60; pct += 2) {
                    root.style.setProperty('--top-left-pct', pct + '%');
                    fitTitles();
                    const naturalLeftH = topHeader.getBoundingClientRect().height + 10 + (topFig ? topFig.getBoundingClientRect().height : 0);
                    const rightH = getTopRightRealHeight();
                    const diff = Math.abs(naturalLeftH - rightH);
                    if (diff < bestDiff) {
                        bestDiff = diff;
                        bestPct = pct;
                    }
                }
                root.style.setProperty('--top-left-pct', bestPct + '%');
                fitTitles();

                let heightFitted = false;
                if (topImg && topFig) {
                    const naturalLeftH = topHeader.getBoundingClientRect().height + 10 + topFig.getBoundingClientRect().height;
                    const rightH = getTopRightRealHeight();

                    // 2) 案A：それでも写真側が24px以上高い場合（縦長画像等）は切り抜きせず比率維持で高さフィット縮小
                    if (naturalLeftH - rightH > 24) {
                        const aspect = (topImg.naturalHeight && topImg.naturalWidth)
                            ? (topImg.naturalWidth / topImg.naturalHeight)
                            : 1.0;
                        let fitBestPct = 44;
                        let fitBestScore = -Infinity;
                        let fitBestTargetH = 260;

                        for (let pct = 36; pct <= 48; pct += 2) {
                            root.style.setProperty('--top-left-pct', pct + '%');
                            fitTitles();
                            const rH = getTopRightRealHeight();
                            const hH = topHeader.getBoundingClientRect().height;
                            const cH = topCap ? topCap.getBoundingClientRect().height : 0;
                            const availH = Math.max(200, Math.floor(rH - hH - cH - 18));
                            const leftW = topLeftCol ? topLeftCol.getBoundingClientRect().width : 560;
                            const scaledW = Math.min(leftW, availH * aspect);
                            const fillRatio = leftW > 0 ? (scaledW / leftW) : 1;
                            const score = availH * Math.pow(Math.max(0.25, fillRatio), 0.65);
                            if (score > fitBestScore) {
                                fitBestScore = score;
                                fitBestPct = pct;
                                fitBestTargetH = availH;
                            }
                        }

                        root.style.setProperty('--top-left-pct', fitBestPct + '%');
                        fitTitles();
                        topImg.style.width = 'auto';
                        topImg.style.maxWidth = '100%';
                        topImg.style.height = fitBestTargetH + 'px';
                        topImg.classList.add('fit-height-contain');
                        topFig.classList.add('is-height-fitted');
                        bestPct = fitBestPct;
                        heightFitted = true;
                    }
                }
                return {
                    pct: bestPct,
                    heightFitted: heightFitted,
                    leftH: Math.round(topHeader.getBoundingClientRect().height + 10 + (topFig ? topFig.getBoundingClientRect().height : 0)),
                    rightH: Math.round(getTopRightRealHeight())
                };
            }

            function optimizeBottomRow() {
                const bodyFs = parseFloat(window.getComputedStyle(document.querySelector('.body-text')).fontSize) || 22.5;
                document.querySelectorAll('.bottom-article-dynamic').forEach(article => {
                    article.classList.remove('mode-c');
                    article.classList.add('mode-a');
                    const img = article.querySelector('.fig-left img');
                    let figPct = 44;

                    if (img) {
                        img.style.height = 'auto';
                        img.classList.remove('auto-crop');
                        const aspect = img.naturalHeight ? (img.naturalWidth / img.naturalHeight) : 1.33;
                        if (img.classList.contains('ai-illustration-img')) {
                            figPct = 44;
                            img.style.height = '235px';
                            img.classList.add('auto-crop');
                        } else if (aspect < 0.85) {
                            figPct = 38;
                            img.style.height = '260px';
                            img.classList.add('auto-crop');
                        } else if (aspect < 1.1) {
                            figPct = 41;
                        } else if (aspect > 1.7) {
                            figPct = 47;
                            img.style.height = '210px';
                            img.classList.add('auto-crop');
                        }
                    }
                    article.style.setProperty('--fig-w', figPct + '%');

                    const style = window.getComputedStyle(article);
                    const boxWidth = article.clientWidth - (parseFloat(style.paddingLeft) || 0) - (parseFloat(style.paddingRight) || 0);
                    const kfWidth = (article.querySelector('.keyfact-vertical') || {}).offsetWidth || 84;
                    if (boxWidth - boxWidth * (figPct / 100) - kfWidth - 26 < bodyFs * 8.0) {
                        article.classList.remove('mode-a');
                        article.classList.add('mode-c');
                    }
                });
            }

            let bestWidth = 1480, bestRatioErr = Infinity;
            for (const w of [1400, 1440, 1480, 1520, 1560]) {
                root.style.setProperty('--page-width', w + 'px');
                optimizeTopRow();
                optimizeBottomRow();
                const err = Math.abs((pageEl.scrollHeight / w) - 1.50);
                if (err < bestRatioErr) { bestRatioErr = err; bestWidth = w; }
            }
            root.style.setProperty('--page-width', bestWidth + 'px');
            const topResult = optimizeTopRow();
            optimizeBottomRow();
            fitCaptionsKeepFontSize();

            const previewItems = Array.from(document.querySelectorAll('.preview-item'));
            let finalPreviewFs = 32;
            if (previewItems.length) {
                for (let fs = 40; fs >= 22; fs -= 1) {
                    root.style.setProperty('--preview-font-size', fs + 'px');
                    if (previewItems.every(el => el.scrollWidth <= el.clientWidth + 1)) {
                        finalPreviewFs = fs;
                        break;
                    }
                }
            }

            return {
                width: pageEl.offsetWidth,
                height: pageEl.offsetHeight,
                ratio: +(pageEl.offsetHeight / pageEl.offsetWidth).toFixed(2),
                topLeftPct: topResult.pct,
                topHeightFitted: topResult.heightFitted,
                topLeftH: topResult.leftH,
                topRightH: topResult.rightH,
                previewFs: finalPreviewFs
            };
        }
        """)

        print(f"[INFO] Auto-Layout最適化結果: {layout_stats}", flush=True)
        page.locator(".newspaper-page").screenshot(path=out_path, type="png")
        browser.close()
