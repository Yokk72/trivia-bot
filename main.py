import datetime
import html as html_lib
import json
import os
import random
import sys
import time
from zoneinfo import ZoneInfo

import gspread
import requests
from google import genai
from google.genai import types
from google.oauth2.service_account import Credentials
from jinja2 import Template
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field

JST = ZoneInfo("Asia/Tokyo")
HEADERS = {
    "User-Agent": "TriviaMorningBot/4.3 (https://github.com/; contact@example.com)"
}
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
RENDER_DATA_PATH = os.path.join("output", "latest_render_data.json")

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
]

BAD_IMAGE_KEYWORDS = (
    ".svg", ".gif", "icon", "logo", "flag_of", "coat_of_arms",
    "locator_map", "pictogram", "commons-logo", "question_book", "ambox"
)


# ==========================================
# Pydantic スキーマ（採点用・記事生成用）
# ==========================================
class CandidateScore(BaseModel):
    candidate_id: int = Field(description="候補のID")
    category: str = Field(description="指定された15カテゴリのいずれか1つ")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的エピソードが中心か")
    surprise_score: int = Field(ge=0, le=35, description="意外性・奇妙さ・驚き（0〜35点）")
    fun_score: int = Field(ge=0, le=25, description="題材・エピソードの面白さ（0〜25点）")
    rarity_score: int = Field(ge=0, le=20, description="珍しさ・知名度の低さ（0〜20点）")
    depth_score: int = Field(ge=0, le=20, description="背景・経緯・説明内容の充実度（0〜20点）")


class ScoringResult(BaseModel):
    scores: list[CandidateScore]


class BodyBlock(BaseModel):
    type: str = Field(description="'paragraph' または 'subhead'")
    text: str = Field(description="小見出しの場合は見出し文言、段落の場合はプレーンテキスト")
    highlighted_phrases: list[str] = Field(
        default_factory=list,
        description="段落内で黄色マーカー強調（#EAD47F）する重要語句（記事全体で3〜5個目安、原文と完全一致）"
    )


class ArticleDraft(BaseModel):
    selected_candidate_id: int = Field(description="元となった候補のcandidate_id（必ず入力と一致させる）")
    category: str = Field(description="指定された15カテゴリのいずれか1つ")
    title: str = Field(description="原則1行に収まる簡潔な日本語タイトル（10〜18文字目安）")
    keyfact_col1: str = Field(description="縦書きキーファクト右列（前振り・状況、10〜16文字程度）")
    keyfact_col2: str = Field(description="縦書きキーファクト左列（驚き・意外な事実・結論、10〜16文字程度）")
    body_blocks: list[BodyBlock] = Field(
        description="本文段落（だ・である調、合計340〜450文字、中心390文字）。冒頭の小見出しは原則省略"
    )
    caption: str = Field(description="掲載画像の簡潔なキャプション（1行目安）")
    source_line: str = Field(
        description="出典表記（例：Wikipedia（日本語版）「記事名」／画像：Wikimedia Commons または Wikipedia（英語版）「Article Title」／画像：Wikimedia Commons）"
    )


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    tomorrow_titles: list[str] = Field(
        min_length=3, max_length=3, description="明日の雑学3選の簡潔な題名（各18文字以内）"
    )


# ==========================================
# Gemini 共通呼び出し
# ==========================================
def call_gemini_structured(prompt: str, schema, temperature: float = 0.4):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_err = None
    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=temperature,
                ),
            )
            return response.parsed
        except Exception as e:
            print(f"[WARN] モデル {model_name} 呼び出し失敗: {e}")
            last_err = e
    raise RuntimeError(f"Gemini APIの呼び出しに失敗しました: {last_err}")


# ==========================================
# Google Sheets 台帳
# ==========================================
def get_sheets_client():
    sa_json_str = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
    sa_info = json.loads(sa_json_str)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(sa_info, scopes=scopes)
    return gspread.authorize(creds)


def init_and_read_ledger(spreadsheet_id: str):
    used_titles = set()
    used_urls = set()
    recent_categories = []
    history_ws = None
    schedule_ws = None

    try:
        gc = get_sheets_client()
        sh = gc.open_by_key(spreadsheet_id)
        existing_titles = [ws.title for ws in sh.worksheets()]

        if "配信履歴" not in existing_titles:
            history_ws = sh.add_worksheet(title="配信履歴", rows=500, cols=8)
            history_ws.append_row(["配信日(JST)", "カテゴリ", "タイトル", "記事URL", "画像URL"])
        else:
            history_ws = sh.worksheet("配信履歴")

        if "配信予定" not in existing_titles:
            schedule_ws = sh.add_worksheet(title="配信予定", rows=200, cols=5)
            schedule_ws.append_row(["配信予定日(JST)", "カテゴリ", "タイトル", "記事URL", "状態"])
        else:
            schedule_ws = sh.worksheet("配信予定")

        rows = history_ws.get_all_values()[1:]
        for r in rows:
            if len(r) >= 4:
                if r[1]:
                    recent_categories.append(r[1])
                if r[2]:
                    used_titles.add(r[2])
                if r[3]:
                    used_urls.add(r[3])
    except Exception as e:
        print(f"[WARN] 台帳読み込み/初期化スキップ: {e}")

    return history_ws, schedule_ws, used_titles, used_urls, recent_categories[-21:]


# ==========================================
# Step 1: 多言語Wikipedia軽量バッチ取得（計50件前後）
# ==========================================
def is_valid_thumbnail(thumb_obj: dict) -> bool:
    if not thumb_obj:
        return False
    src = thumb_obj.get("source", "")
    if not src:
        return False
    lower_src = src.lower()
    if any(bad in lower_src for bad in BAD_IMAGE_KEYWORDS):
        return False

    w = thumb_obj.get("width", 0)
    h = thumb_obj.get("height", 0)
    if w and h:
        if w < 200 or h < 150:
            return False
        aspect = w / h
        if aspect < 0.45 or aspect > 2.5:
            return False
    return True


def fetch_candidates_for_lang(lang: str, used_urls: set, target_count: int, max_attempts: int = 12) -> list[dict]:
    results = []
    seen_urls = set()
    min_extract_len = 100 if lang == "ja" else 200
    api_url = f"https://{lang}.wikipedia.org/w/api.php"

    for _ in range(max_attempts):
        if len(results) >= target_count:
            break
        try:
            resp = requests.get(
                api_url,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "random",
                    "grnnamespace": 0,
                    "grnlimit": 20,
                    "prop": "pageimages|extracts|info",
                    "pithumbsize": 800,
                    "explaintext": 1,
                    "exintro": 1,
                    "exchars": 600,
                    "inprop": "url",
                },
                headers=HEADERS,
                timeout=15,
            )
            if resp.status_code == 429:
                print(f"[WARN] {lang}.wikipedia 429制限のため3秒待機します...")
                time.sleep(3)
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for _, page in pages.items():
                title = page.get("title", "")
                url = page.get("fullurl", "")
                thumb_obj = page.get("thumbnail", {})
                extract = (page.get("extract") or "").strip()

                if not title or not url or len(extract) < min_extract_len:
                    continue
                if url in used_urls or url in seen_urls:
                    continue
                if not is_valid_thumbnail(thumb_obj):
                    continue

                lower_title = title.lower()
                if any(ng in lower_title for ng in ("一覧", "曖昧さ回避", "list of ", "(disambiguation)")):
                    continue
                if "曖昧さ回避" in extract or "may refer to:" in extract.lower():
                    continue

                seen_urls.add(url)
                results.append({
                    "lang": lang,
                    "title": title,
                    "url": url,
                    "image_url": thumb_obj["source"],
                    "extract": extract[:600],
                })
                if len(results) >= target_count:
                    break
        except Exception as e:
            print(f"[WARN] {lang}.wikipedia API取得エラー: {e}")
            time.sleep(2)
        time.sleep(1.5)

    return results


def fetch_multilingual_candidates(used_urls: set, ja_target: int = 25, en_target: int = 25) -> list[dict]:
    ja_cands = fetch_candidates_for_lang("ja", used_urls, target_count=ja_target)
    en_cands = fetch_candidates_for_lang("en", used_urls, target_count=en_target)
    combined = ja_cands + en_cands
    for idx, c in enumerate(combined, 1):
        c["candidate_id"] = idx
    print(f"[INFO] 候補取得完了: 日本語 {len(ja_cands)}件 + 英語 {len(en_cands)}件 = 計 {len(combined)}件")
    return combined


# ==========================================
# Step 2: 4軸一括採点（Gemini）＋ 厳密選出（Python）
# ==========================================
def score_candidates_with_gemini(candidates: list[dict]) -> list[CandidateScore]:
    lines = []
    for c in candidates:
        lines.append(
            f"[ID:{c['candidate_id']}] ({c['lang']}) {c['title']}\n"
            f"抜粋: {c['extract'][:320]}"
        )

    prompt = (
        "あなたは雑学新聞の編集デスクです。以下のWikipedia記事候補をすべて4軸で公平に採点してください。\n"
        "【4軸評価基準（計100点）】\n"
        "- surprise_score (0-35): 意外性・奇妙さ・驚き（常識との差、初見の驚き）\n"
        "- fun_score (0-25): 題材・エピソードそのものの面白さ（人に話したくなる価値）\n"
        "- rarity_score (0-20): 珍しさ・知名度の低さ（定番雑学は低め、日本の読者にとっての新鮮さ）\n"
        "- depth_score (0-20): 背景・経緯・説明内容の充実度（単なる定義や駅名・地名紹介は低め）\n"
        "【カテゴリ（15種から必ず1つ選択）】\n"
        + " / ".join(CATEGORIES) + "\n"
        "【is_true_story】\n"
        "歴史上の珍事件・奇妙な裁判・珍発明・変わった人物や動物の実話・具体的エピソードが中心なら true、単なる事物や定義の説明なら false。\n\n"
        + "\n\n".join(lines)
    )

    result = call_gemini_structured(prompt, ScoringResult, temperature=0.2)
    return result.scores


def select_three_candidates(
    candidates: list[dict],
    scores: list[CandidateScore],
    recent_categories: list[str]
) -> list[dict]:
    cand_map = {c["candidate_id"]: c for c in candidates}
    recent_set = set(recent_categories[-9:])

    scored_pool = []
    for s in scores:
        if s.candidate_id not in cand_map:
            continue
        total = s.surprise_score + s.fun_score + s.rarity_score + s.depth_score
        cat = s.category if s.category in CATEGORIES else "奇妙な事物・珍現象"
        item = dict(cand_map[s.candidate_id])
        item.update({
            "category": cat,
            "is_true_story": s.is_true_story,
            "total_score": total,
            "is_fresh_cat": cat not in recent_set,
        })
        scored_pool.append(item)

    if len(scored_pool) < 3:
        raise RuntimeError("採点済み候補が3件未満のため選出できませんでした。")

    # 得点降順（同点時は直近未使用カテゴリを優先）
    scored_pool.sort(key=lambda x: (x["total_score"], x["is_fresh_cat"]), reverse=True)

    # 1) 得点上位2件を選出（異なるカテゴリ、かつ最低1件は実話・珍事件になるよう調整）
    top2 = []
    used_cats = set()
    for item in scored_pool:
        if len(top2) == 2:
            break
        if item["category"] in used_cats:
            continue
        # 2件目を選ぶ際、1件目が実話でなければ2件目は実話を優先
        if len(top2) == 1 and not top2[0]["is_true_story"] and not item["is_true_story"]:
            continue
        top2.append(item)
        used_cats.add(item["category"])

    # フォールバック（実話制約で2件揃わなかった場合）
    if len(top2) < 2:
        for item in scored_pool:
            if len(top2) == 2:
                break
            if item not in top2 and item["category"] not in used_cats:
                top2.append(item)
                used_cats.add(item["category"])

    # 2) 残り1件を完全ランダム選出（異なるカテゴリ＋実話合計2件以上を満たす適格プールから）
    selected_ids = {x["candidate_id"] for x in top2}
    true_story_count = sum(1 for x in top2 if x["is_true_story"])
    need_true_story = true_story_count < 2

    eligible = [
        x for x in scored_pool
        if x["candidate_id"] not in selected_ids
        and x["category"] not in used_cats
        and (not need_true_story or x["is_true_story"])
    ]
    if not eligible:
        eligible = [
            x for x in scored_pool
            if x["candidate_id"] not in selected_ids and x["category"] not in used_cats
        ]
    if not eligible:
        eligible = [x for x in scored_pool if x["candidate_id"] not in selected_ids]

    random_pick = random.choice(eligible)
    selected = top2 + [random_pick]

    for rank, s in enumerate(selected, 1):
        mode = "得点枠" if rank <= 2 else "ランダム枠"
        print(
            f"[INFO] 選出{rank} ({mode}): ID={s['candidate_id']} [{s['lang']}] "
            f"{s['title']} | {s['category']} | 実話={s['is_true_story']} | 得点={s['total_score']}"
        )
    return selected


# ==========================================
# Step 3: 確定3件の詳細本文取得＋日本語版存在確認
# ==========================================
def fetch_full_extract(lang: str, title: str, max_chars: int = 3500) -> tuple[str, str]:
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    try:
        resp = requests.get(
            api_url,
            params={
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "extracts|info",
                "explaintext": 1,
                "exchars": max_chars,
                "inprop": "url",
                "redirects": 1,
            },
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for _, page in pages.items():
            return (page.get("extract") or "").strip(), page.get("fullurl", "")
    except Exception as e:
        print(f"[WARN] 詳細本文取得エラー ({lang}:{title}): {e}")
    return "", ""


def check_japanese_langlink(en_title: str) -> str | None:
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "titles": en_title,
                "prop": "langlinks",
                "lllang": "ja",
                "redirects": 1,
            },
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for _, page in pages.items():
            lls = page.get("langlinks", [])
            if lls:
                return lls[0].get("*") or lls[0].get("title")
    except Exception as e:
        print(f"[WARN] langlinks確認エラー ({en_title}): {e}")
    return None


def enrich_selected_candidates(selected: list[dict]) -> list[dict]:
    enriched = []
    for c in selected:
        item = dict(c)
        if item["lang"] == "en":
            ja_title = check_japanese_langlink(item["title"])
            time.sleep(1.0)
            if ja_title:
                ja_extract, ja_url = fetch_full_extract("ja", ja_title, max_chars=3500)
                time.sleep(1.0)
                if len(ja_extract) >= 250:
                    print(f"[INFO] 日本語版記事を確認・優先採用: {item['title']} -> {ja_title}")
                    item["effective_lang"] = "ja"
                    item["effective_title"] = ja_title
                    item["effective_url"] = ja_url or item["url"]
                    item["full_text"] = ja_extract
                    enriched.append(item)
                    continue
            # 日本語版がない、または極端に短い場合は英語版詳細本文を使用
            en_extract, en_url = fetch_full_extract("en", item["title"], max_chars=4500)
            time.sleep(1.0)
            item["effective_lang"] = "en"
            item["effective_title"] = item["title"]
            item["effective_url"] = en_url or item["url"]
            item["full_text"] = en_extract or item["extract"]
        else:
            ja_extract, ja_url = fetch_full_extract("ja", item["title"], max_chars=3500)
            time.sleep(1.0)
            item["effective_lang"] = "ja"
            item["effective_title"] = item["title"]
            item["effective_url"] = ja_url or item["url"]
            item["full_text"] = ja_extract or item["extract"]

        enriched.append(item)
    return enriched


# ==========================================
# 原稿生成（Gemini）
# ==========================================
def generate_bundle_with_gemini(selected_candidates: list[dict]) -> TriviaBundle:
    cand_blocks = []
    for idx, c in enumerate(selected_candidates, 1):
        lang_label = "日本語版" if c["effective_lang"] == "ja" else "英語版"
        cand_blocks.append(
            f"=== 記事{idx}（candidate_id: {c['candidate_id']}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"URL: {c['effective_url']}\n"
            f"本文資料:\n{c['full_text']}\n"
        )

    prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の編集者です。\n"
        "以下の確定済み3件の資料から、それぞれ1本ずつ新聞原稿を作成してください。\n\n"
        "【厳守ルール】\n"
        "1. 各記事の `selected_candidate_id` は、対応する資料の `candidate_id` を必ずそのまま返すこと。\n"
        "2. 文体は引き締まった「だ・である」調の平易な日本語とする。\n"
        "3. タイトルは原則1行に収まる簡潔さ（10〜18文字目安）。\n"
        "4. 本文段落の合計文字数は1記事あたり340〜450文字（中心目安390文字）とし、3記事間の文字数差を60文字以内に揃えること。\n"
        "5. 冒頭の小見出しは原則省略して本文から書き始め、途中の小見出しは内容整理に役立つ箇所のみ1〜2個に絞ること。\n"
        "6. 末尾は資料で確認できる事実に基づいた自然な締め（オチ・後日談・印象的な事実）で終えること。事実の誇張・創作は禁止。\n"
        "7. 英語版資料は自然な日本語に翻訳・要約し、`source_line` に「Wikipedia（英語版）「原文記事名」／画像：Wikimedia Commons」のように言語版を明記すること。\n"
        "8. 縦書きキーファクトは右列（col1）に前振り・状況、左列（col2）に驚き・意外な事実・結論を簡潔に配置すること。\n\n"
        + "\n".join(cand_blocks)
    )

    return call_gemini_structured(prompt, TriviaBundle, temperature=0.5)


# ==========================================
# HTML / PNG 描画（Playwright）
# ==========================================
def apply_highlights(text: str, phrases: list[str]) -> str:
    escaped = html_lib.escape(text)
    for p in phrases:
        if not p or len(p) < 2:
            continue
        esc_p = html_lib.escape(p)
        if esc_p in escaped:
            escaped = escaped.replace(esc_p, f'<span class="hl">{esc_p}</span>', 1)
    return escaped


def build_render_data(bundle: TriviaBundle, selected_candidates: list[dict], now_jst: datetime.datetime) -> dict:
    cand_map = {c["candidate_id"]: c for c in selected_candidates}
    fallback_list = list(selected_candidates)

    weekday_jp = ["月", "火", "水", "木", "金", "土", "日"][now_jst.weekday()]
    date_str = now_jst.strftime(f"%Y.%m.%d（{weekday_jp}）")

    tomorrow_jst = now_jst + datetime.timedelta(days=1)
    tm_weekday_jp = ["月", "火", "水", "木", "金", "土", "日"][tomorrow_jst.weekday()]
    tomorrow_str = tomorrow_jst.strftime(f"%Y.%m.%d（{tm_weekday_jp}）")

    rendered_articles = []
    for i, art in enumerate(bundle.articles):
        cand = cand_map.get(art.selected_candidate_id) or fallback_list[i % len(fallback_list)]

        blocks = []
        for b in art.body_blocks:
            if b.type == "subhead":
                blocks.append({"type": "subhead", "text": b.text})
            else:
                blocks.append({"type": "paragraph", "html": apply_highlights(b.text, b.highlighted_phrases)})

        rendered_articles.append({
            "category": art.category,
            "title": art.title,
            "keyfact_col1": art.keyfact_col1,
            "keyfact_col2": art.keyfact_col2,
            "image_url": cand["image_url"],
            "url": cand["effective_url"],
            "caption": art.caption,
            "body_blocks": blocks,
            "source_line": art.source_line,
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
        page = browser.new_page(viewport={"width": 1800, "height": 2600}, device_scale_factor=1)
        page.set_content(html_out, wait_until="networkidle")
        page.evaluate("document.fonts.ready")

        # 下段02・03：有効本文幅が全角8.5字未満のときのみ方式Cへ切替
        page.evaluate("""
        () => {
            document.querySelectorAll('.bottom-article-dynamic').forEach(article => {
                const style = window.getComputedStyle(article);
                const padL = parseFloat(style.paddingLeft) || 0;
                const padR = parseFloat(style.paddingRight) || 0;
                const boxWidth = article.clientWidth - padL - padR;
                const imgWidth = boxWidth * 0.44;
                const kfEl = article.querySelector('.keyfact-vertical');
                const kfWidth = kfEl ? kfEl.offsetWidth : 90;
                const available = boxWidth - imgWidth - kfWidth - 30;
                if (available < 23.5 * 8.5) {
                    article.classList.remove('mode-a');
                    article.classList.add('mode-c');
                }
            });
        }
        """)

        page.locator(".newspaper-page").screenshot(path=out_path, type="png")
        browser.close()


# ==========================================
# LINE配信・台帳記録
# ==========================================
def send_line_broadcast_image(image_url: str):
    token = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    payload = {
        "messages": [
            {
                "type": "image",
                "originalContentUrl": image_url,
                "previewImageUrl": image_url,
            }
        ]
    }
    resp = requests.post(
        "https://api.line.me/v2/bot/message/broadcast",
        headers=headers,
        json=payload,
        timeout=20,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"LINE Broadcast送信失敗 ({resp.status_code}): {resp.text}")
    print(f"[INFO] LINE Broadcast画像配信に成功しました: {image_url}")


def record_to_ledger(history_ws, schedule_ws, now_jst: datetime.datetime, rendered_articles: list[dict], tomorrow_titles: list[str]):
    date_only = now_jst.strftime("%Y-%m-%d")
    tomorrow_only = (now_jst + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        if history_ws is not None:
            for art in rendered_articles:
                history_ws.append_row([
                    date_only,
                    art["category"],
                    art["title"],
                    art["url"],  # 実URLを保存して重複除外を正常化
                    art["image_url"],
                ])
        if schedule_ws is not None:
            for t in tomorrow_titles:
                schedule_ws.append_row([
                    tomorrow_only,
                    "予約",
                    t,
                    "",
                    "予約済み",
                ])
        print("[INFO] スプレッドシート台帳へ記録しました。")
    except Exception as e:
        print(f"[WARN] 台帳への記録に失敗しました: {e}")


# ==========================================
# エントリーポイント
# ==========================================
def main():
    os.makedirs("output", exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] == "--send-line":
        with open("output/latest_filename.txt", "r", encoding="utf-8") as f:
            filename = f.read().strip()
        repo = os.environ["GITHUB_REPOSITORY"]
        branch = os.environ.get("GITHUB_REF_NAME", "main")
        raw_image_url = f"https://raw.githubusercontent.com/{repo}/{branch}/output/{filename}"
        send_line_broadcast_image(raw_image_url)
        return

    if len(sys.argv) > 1 and sys.argv[1] == "--render-only":
        if not os.path.exists(RENDER_DATA_PATH):
            raise FileNotFoundError(f"{RENDER_DATA_PATH} が見つかりません。先に通常実行を行ってください。")
        with open(RENDER_DATA_PATH, "r", encoding="utf-8") as f:
            render_data = json.load(f)
        out_path = os.path.join("output", "preview_render.png")
        render_png_from_data(render_data, out_path)
        print(f"[INFO] 描画のみ再実行完了: {out_path}")
        return

    now_jst = datetime.datetime.now(JST)
    spreadsheet_id = os.environ["SPREADSHEET_ID"]

    history_ws, schedule_ws, used_titles, used_urls, recent_cats = init_and_read_ledger(spreadsheet_id)

    # Step 1: 多言語Wikipediaから計50件前後を軽量取得
    candidates = fetch_multilingual_candidates(used_urls=used_urls, ja_target=25, en_target=25)
    if len(candidates) < 3:
        raise RuntimeError("条件を満たすWikipedia候補が3件以上取得できませんでした。")

    # Step 2: 4軸一括採点 ＋ 得点上位2件＋ランダム1件の選出
    scores = score_candidates_with_gemini(candidates)
    selected = select_three_candidates(candidates, scores, recent_cats)

    # Step 3: 確定3件のみ詳細本文取得 ＋ 英語記事の日本語版確認
    enriched = enrich_selected_candidates(selected)

    # 原稿生成
    bundle = generate_bundle_with_gemini(enriched)

    # 描画データ構築＆JSON保存（--render-only 用）
    render_data = build_render_data(bundle, enriched, now_jst)
    with open(RENDER_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(render_data, f, ensure_ascii=False, indent=2)

    filename = f"trivia_{now_jst.strftime('%Y%m%d_%H%M%S')}.png"
    out_path = os.path.join("output", filename)
    render_png_from_data(render_data, out_path)

    with open("output/latest_filename.txt", "w", encoding="utf-8") as f:
        f.write(filename)

    record_to_ledger(history_ws, schedule_ws, now_jst, render_data["articles"], bundle.tomorrow_titles)
    print(f"[INFO] 画像生成完了: {out_path}")


if __name__ == "__main__":
    main()
