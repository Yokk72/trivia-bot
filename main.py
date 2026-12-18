import datetime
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
    "User-Agent": "TriviaMorningBot/4.2 (https://github.com/; contact@example.com)"
}

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
]


class BodyBlock(BaseModel):
    type: str = Field(description="'paragraph' または 'subhead'")
    text: str = Field(description="小見出しの場合は見出し文言、段落の場合はプレーンテキスト")
    highlighted_phrases: list[str] = Field(
        default_factory=list,
        description="段落内で黄色マーカー強調（#EAD47F）する重要語句（3〜5個目安、原文と完全一致する部分文字列）"
    )


class ArticleDraft(BaseModel):
    category: str = Field(description="指定された15カテゴリのいずれか1つ")
    title: str = Field(description="興味を引く日本語タイトル（15〜30文字程度）")
    keyfact_col1: str = Field(description="縦書きキーファクト右列（前振り・状況、14〜18文字程度）")
    keyfact_col2: str = Field(description="縦書きキーファクト左列（驚き・意外な事実・締め、14〜18文字程度）")
    body_blocks: list[BodyBlock] = Field(description="本文段落（合計300〜450文字程度）と途中の小見出し")
    caption: str = Field(description="掲載画像の簡潔なキャプション（1行目安）")
    source_line: str = Field(description="出典表記（例：Wikipedia（日本語版）「記事名」／画像：Wikimedia Commons）")


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    tomorrow_titles: list[str] = Field(min_length=3, max_length=3, description="明日の雑学3選の簡潔な題名（各25文字以内）")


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


def fetch_wikipedia_candidates_with_images(used_urls: set, target_count: int = 6):
    candidates = []
    seen_in_run = set()
    attempts = 0

    while len(candidates) < target_count and attempts < 15:
        attempts += 1
        try:
            resp = requests.get(
                "https://ja.wikipedia.org/w/api.php",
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
                    "inprop": "url",
                },
                headers=HEADERS,
                timeout=15,
            )
            if resp.status_code == 429:
                print("[WARN] Wikipedia 429制限のため3秒待機します...")
                time.sleep(3)
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for _, page in pages.items():
                title = page.get("title", "")
                url = page.get("fullurl", "")
                thumb = page.get("thumbnail", {}).get("source", "")
                extract = page.get("extract", "")

                if not title or not url or not thumb or len(extract) < 120:
                    continue
                if url in used_urls or title in seen_in_run:
                    continue
                if "一覧" in title or "曖昧さ回避" in extract:
                    continue

                seen_in_run.add(title)
                candidates.append({
                    "title": title,
                    "url": url,
                    "image_url": thumb,
                    "extract": extract[:1800],
                })
                if len(candidates) >= target_count:
                    break
        except Exception as e:
            print(f"[WARN] Wikipedia API取得エラー: {e}")
            time.sleep(2)
        time.sleep(1.5)

    return candidates


def pick_preferred_categories(recent_categories: list[str]) -> list[str]:
    recent_set = set(recent_categories[-9:])
    unused = [c for c in CATEGORIES if c not in recent_set]
    pool = unused if len(unused) >= 3 else CATEGORIES[:]
    return random.sample(pool, 3)


def generate_bundle_with_gemini(candidates: list[dict], preferred_cats: list[str], used_titles: set) -> TriviaBundle:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    cand_text = []
    for idx, c in enumerate(candidates, 1):
        cand_text.append(
            f"--- 候補{idx} ---\n"
            f"記事名: {c['title']}\n"
            f"URL: {c['url']}\n"
            f"画像URL: {c['image_url']}\n"
            f"本文抜粋: {c['extract']}\n"
        )

    prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の編集者です。\n"
        "以下のWikipedia記事候補（実画像URL付き）の中から、珍しさ・意外性・面白さ・読み応えに優れた3件を選び、"
        "異なる3カテゴリ（優先カテゴリ: " + "、".join(preferred_cats) + "）を割り当てて新聞原稿を作成してください。\n"
        "※事実を捏造・誇張せず、提供された本文抜粋の範囲内の事実に基づいて書いてください。\n"
        "※各記事の本文段落の合計文字数は300〜450文字程度を目安にし、3記事の長さを概ね揃えてください。\n"
        "※過去の既出タイトルとは重複させないでください（既出数: " + str(len(used_titles)) + "件）。\n\n"
        + "\n".join(cand_text)
    )

    models_to_try = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    last_err = None
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TriviaBundle,
                    temperature=0.6,
                ),
            )
            return response.parsed
        except Exception as e:
            print(f"[WARN] モデル {model_name} 呼び出し失敗: {e}")
            last_err = e

    raise RuntimeError(f"Gemini APIの呼び出しに失敗しました: {last_err}")


def apply_highlights(text: str, phrases: list[str]) -> str:
    import html as html_lib
    escaped = html_lib.escape(text)
    for p in phrases:
        if not p or len(p) < 2:
            continue
        esc_p = html_lib.escape(p)
        if esc_p in escaped:
            escaped = escaped.replace(esc_p, f'<span class="hl">{esc_p}</span>', 1)
    return escaped


def render_newspaper_png(bundle: TriviaBundle, candidates: list[dict], now_jst: datetime.datetime, out_path: str):
    with open("template.html", "r", encoding="utf-8") as f:
        tpl_str = f.read()

    url_to_img = {c["url"]: c["image_url"] for c in candidates}
    fallback_imgs = [c["image_url"] for c in candidates]

    weekday_jp = ["月", "火", "水", "木", "金", "土", "日"][now_jst.weekday()]
    date_str = now_jst.strftime(f"%Y.%m.%d（{weekday_jp}）")

    tomorrow_jst = now_jst + datetime.timedelta(days=1)
    tm_weekday_jp = ["月", "火", "水", "木", "金", "土", "日"][tomorrow_jst.weekday()]
    tomorrow_str = tomorrow_jst.strftime(f"%Y.%m.%d（{tm_weekday_jp}）")

    rendered_articles = []
    for i, art in enumerate(bundle.articles):
        img_url = fallback_imgs[i % len(fallback_imgs)]
        for c in candidates:
            if c["title"] in art.source_line or c["url"] in art.source_line:
                img_url = url_to_img[c["url"]]
                break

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
            "image_url": img_url,
            "caption": art.caption,
            "body_blocks": blocks,
            "source_line": art.source_line,
        })

    html_out = Template(tpl_str).render(
        date_str=date_str,
        articles=rendered_articles,
        tomorrow_str=tomorrow_str,
        tomorrow_preview=bundle.tomorrow_titles,
    )

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1800, "height": 2560}, device_scale_factor=1)
        page.set_content(html_out, wait_until="networkidle")
        page.evaluate("document.fonts.ready")

        page.evaluate("""
        () => {
            document.querySelectorAll('.bottom-article-dynamic').forEach(article => {
                const boxWidth = article.clientWidth - 60;
                const imgWidth = boxWidth * 0.44;
                const kfEl = article.querySelector('.keyfact-vertical');
                const kfWidth = kfEl ? kfEl.offsetWidth : 90;
                const available = boxWidth - imgWidth - kfWidth - 34;
                if (available < 23.5 * 12) {
                    article.classList.remove('mode-a');
                    article.classList.add('mode-c');
                }
            });
        }
        """)

        page.locator(".newspaper-page").screenshot(path=out_path, type="png")
        browser.close()

    return rendered_articles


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
                    art["source_line"],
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


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--send-line":
        with open("output/latest_filename.txt", "r", encoding="utf-8") as f:
            filename = f.read().strip()
        repo = os.environ["GITHUB_REPOSITORY"]
        branch = os.environ.get("GITHUB_REF_NAME", "main")
        raw_image_url = f"https://raw.githubusercontent.com/{repo}/{branch}/output/{filename}"
        send_line_broadcast_image(raw_image_url)
        return

    now_jst = datetime.datetime.now(JST)
    spreadsheet_id = os.environ["SPREADSHEET_ID"]

    history_ws, schedule_ws, used_titles, used_urls, recent_cats = init_and_read_ledger(spreadsheet_id)
    candidates = fetch_wikipedia_candidates_with_images(used_urls=used_urls, target_count=6)
    if len(candidates) < 3:
        raise RuntimeError("画像付きのWikipedia候補が3件以上取得できませんでした。")

    preferred_cats = pick_preferred_categories(recent_cats)
    bundle = generate_bundle_with_gemini(candidates, preferred_cats, used_titles)

    os.makedirs("output", exist_ok=True)
    filename = f"trivia_{now_jst.strftime('%Y%m%d_%H%M%S')}.png"
    out_path = os.path.join("output", filename)

    rendered_articles = render_newspaper_png(bundle, candidates, now_jst, out_path)

    with open("output/latest_filename.txt", "w", encoding="utf-8") as f:
        f.write(filename)

    record_to_ledger(history_ws, schedule_ws, now_jst, rendered_articles, bundle.tomorrow_titles)
    print(f"[INFO] 画像生成完了: {out_path}")


if __name__ == "__main__":
    main()
