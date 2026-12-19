import os
import random
import re
import time

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

HEADERS = {
    "User-Agent": "TriviaMorningBot/5.0 (https://github.com/; contact@example.com)"
}
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
]

RANDOM_REGIONS = ["欧州", "北米", "中南米", "東アジア", "東南アジア", "南アジア", "中東", "アフリカ", "オセアニア", "北欧"]
RANDOM_ERAS = ["古代〜中世", "15〜17世紀", "18世紀", "19世紀", "20世紀前半", "20世紀後半", "21世紀"]
RANDOM_LANGS = ["en", "ja", "fr", "de", "es", "it"]
RANDOM_ANGLES = [
    "奇妙な裁判・制度・行政の逸話", "偶然や手違いから生まれた出来事",
    "奇妙な発明・実験・失敗談", "動物や植物にまつわる実話",
    "珍しい競技・祭り・風習", "記録や建築・道具にまつわる意外な物語"
]

BAD_IMAGE_KEYWORDS = (
    ".svg", ".gif", ".ogv", ".webm", ".pdf", ".tif", ".tiff",
    "icon", "logo", "flag_of", "coat_of_arms", "locator_map",
    "pictogram", "commons-logo", "question_book", "ambox",
    "wikiquote", "wikisource", "wiktionary", "edit-clear", "crystal_clear",
    "padlock", "stub", "disambig", "symbol", "nuvola"
)


# ==========================================
# Pydantic スキーマ（4軸10点満点評価）
# ==========================================
class CandidateItem(BaseModel):
    candidate_id: int
    discovery_mode: str = Field(description="'normal' / 'random' / 'random_relaxed'")
    lang: str = Field(description="Wikipedia言語コード（例: ja, en, fr, de, es, it）")
    wiki_title: str = Field(description="該当言語版Wikipediaの正確な記事タイトル")
    ja_title_hint: str = Field(default="", description="日本語版Wikipedia記事名の候補（分かれば）")
    summary_ja: str = Field(description="中心となる面白い事実やエピソードの簡潔な日本語要約（120〜180文字）")
    category: str = Field(description="指定15カテゴリのいずれか1つ")
    region: str = Field(description="主な舞台地域（日本/欧州/北米/アジア/中南米/アフリカ/中東/オセアニア/世界共通 など）")
    era: str = Field(description="主な時代（古代/中世/近世/19世紀/20世紀前半/20世紀後半/現代/通時代 など）")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的な出来事や逸話が中心か")
    surprise_10: float = Field(ge=0, le=10, description="意外性・奇妙さ・驚き（10点満点）")
    fun_10: float = Field(ge=0, le=10, description="題材やエピソードそのものの面白さ（10点満点）")
    rarity_10: float = Field(ge=0, le=10, description="珍しさ・知名度の低さ（10点満点。定番雑学は低く）")
    depth_10: float = Field(ge=0, le=10, description="背景・経緯・説明内容の充実度（10点満点）")


class CandidatePool(BaseModel):
    candidates: list[CandidateItem]


def _get_client():
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _call_gemini_with_search(prompt: str, temperature: float = 0.75) -> str:
    """Google検索グラウンディングを有効にして能動探索を実行"""
    client = _get_client()
    last_err = None
    for model_name in MODELS_TO_TRY:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=temperature,
                ),
            )
            if resp.text:
                return resp.text
        except Exception as e:
            print(f"[WARN] Google検索付き生成失敗 ({model_name}): {e}")
            last_err = e
    raise RuntimeError(f"Google検索探索に失敗しました: {last_err}")


def _call_gemini_structured(prompt: str, schema, temperature: float = 0.2):
    client = _get_client()
    last_err = None
    for model_name in MODELS_TO_TRY:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=temperature,
                ),
            )
            return resp.parsed
        except Exception as e:
            print(f"[WARN] 構造化生成失敗 ({model_name}): {e}")
            last_err = e
    raise RuntimeError(f"構造化生成に失敗しました: {last_err}")


# ==========================================
# Step 1 & 2: 通常探索6件 ＋ ランダム探索3件（分離検索）→ 4軸10点評価
# ==========================================
def discover_and_score_candidates(used_titles: set, recent_categories: list[str]) -> list[dict]:
    recent_cat_str = "、".join(recent_categories[-9:]) if recent_categories else "なし"
    used_sample = "、".join(list(used_titles)[-50:]) if used_titles else "なし"

    # (A) 通常探索：6件（別コールに分離してGoogle検索の精度とエピソード品質を高める）
    normal_angles = random.sample(RANDOM_ANGLES, 3)
    normal_prompt = (
        "あなたは世界各国の珍しい実話・珍事件・意外な雑学を発掘する専門リサーチャーです。\n"
        "Google検索を使い、Wikipedia（日本語版・英語版・その他言語版）に実在する記事の中から、"
        "「読んだ人が思わず誰かに話したくなる」**通常探索候補を6件**調べて報告してください。\n\n"
        "【重視する基準】\n"
        "- 6件中4件以上は、具体的な時期・場所・人物・経緯・オチ（後日談や意外な結果）がある「実話・珍事件・奇妙な裁判/行政/商業/発明/動物の逸話」にすること。\n"
        "- 残り1〜2件は、単なる図鑑説明ではなく具体的なエピソードや意外な仕組みがある純粋雑学（科学・数学・道具・文化・動植物など）にする。\n"
        "- 一般によく知られた定番雑学（エミュー戦争、テネレの木、シュヴァルの理想宮、ヴェクサシオン、ネイピアの骨など超頻出ネタ）や、単なる地名・施設紹介・用語定義は避ける。\n"
        f"- 今回の探索ヒント（参考）：{' / '.join(normal_angles)}\n"
        f"- 既出と実質重複させないこと：{used_sample}\n"
        f"- 直近の配信カテゴリ（なるべく分散）：{recent_cat_str}\n"
        "- Wiktionaryは使用禁止。必ずWikipediaに実在する正確な記事名（該当言語版）を確認して明記すること。\n\n"
        "各候補について「区分: normal」「Wikipedia言語コード」「正確な記事名」「日本語版記事名候補（分かれば）」「中心となる面白い出来事・オチの要約（150字）」「地域・時代」を記載してください。"
    )

    # (B) ランダム探索：2件 ＋ ランダム探索＋初期評価緩和：1件（計3件）
    rand_seeds = []
    for mode in ("random", "random", "random_relaxed"):
        rand_seeds.append({
            "mode": mode,
            "category": random.choice(CATEGORIES),
            "region": random.choice(RANDOM_REGIONS),
            "era": random.choice(RANDOM_ERAS),
            "lang": random.choice(RANDOM_LANGS),
            "angle": random.choice(RANDOM_ANGLES),
        })

    random_prompt = (
        "あなたはAIの好みや定番に偏らない珍しい雑学を掘り起こすリサーチャーです。\n"
        "Google検索を使い、以下で無作為に指定された3つの条件それぞれについて、"
        "Wikipediaに実在する記事を**1件ずつ（計3件）**探して報告してください。\n\n"
        f"1. ランダム探索1（区分: random）\n"
        f"   条件：カテゴリ「{rand_seeds[0]['category']}」／地域「{rand_seeds[0]['region']}」／時代「{rand_seeds[0]['era']}」／言語版「{rand_seeds[0]['lang']}」／切り口「{rand_seeds[0]['angle']}」\n"
        f"2. ランダム探索2（区分: random）\n"
        f"   条件：カテゴリ「{rand_seeds[1]['category']}」／地域「{rand_seeds[1]['region']}」／時代「{rand_seeds[1]['era']}」／言語版「{rand_seeds[1]['lang']}」／切り口「{rand_seeds[1]['angle']}」\n"
        f"3. ランダム探索＋初期評価緩和（区分: random_relaxed）\n"
        f"   条件：カテゴリ「{rand_seeds[2]['category']}」／地域「{rand_seeds[2]['region']}」／時代「{rand_seeds[2]['era']}」／言語版「{rand_seeds[2]['lang']}」\n"
        "   ※3件目は一見地味でも背景や経緯を調べると意外な面白さがある題材を歓迎する。\n\n"
        "【必須条件】\n"
        "- 全3件、必ずWikipediaに実在する正確な記事名（該当言語版）を確認すること。Wiktionaryは使わない。\n"
        f"- 既出と重複させないこと：{used_sample}\n\n"
        "各候補について「区分」「Wikipedia言語コード」「正確な記事名」「日本語版記事名候補（分かれば）」「中心となる面白い事実の要約（150字）」「地域・時代」を記載してください。"
    )

    research_parts = []
    try:
        print("[INFO] Step 1a: 通常探索（6件）をGoogle検索で実行中...")
        research_parts.append("=== 通常探索6件 ===\n" + _call_gemini_with_search(normal_prompt))
    except Exception as e:
        print(f"[WARN] 通常探索エラー: {e}")

    try:
        print("[INFO] Step 1b: ランダム探索（2件＋緩和1件）をGoogle検索で実行中...")
        research_parts.append("=== ランダム探索3件 ===\n" + _call_gemini_with_search(random_prompt))
    except Exception as e:
        print(f"[WARN] ランダム探索エラー: {e}")

    if not research_parts:
        raise RuntimeError("候補探索のGoogle検索がすべて失敗しました。")

    combined_research = "\n\n".join(research_parts)

    score_prompt = (
        "以下の調査メモから最大9件（重複は統合）のWikipedia雑学候補を抽出し、\n"
        "各候補を4項目（各10点満点）で厳正かつ差がつくように採点してください。\n\n"
        "【4軸評価基準（各0.0〜10.0点）】\n"
        "- surprise_10（重み35%）: 意外性・奇妙さ・驚き（常識とのギャップ、初見の衝撃）\n"
        "- fun_10（重み25%）: 題材・エピソードそのものの面白さ（人に話したくなる度合い）\n"
        "- rarity_10（重み20%）: 珍しさ・知名度の低さ（有名すぎる定番雑学は大きく減点）\n"
        "- depth_10（重み20%）: 背景・経緯・結果・オチの充実度（単なる施設・用語説明は低評価）\n\n"
        "【厳守事項】\n"
        "- 日本語版Wikipediaの有無・画像の有無・作りやすさで評価点を変えないこと。\n"
        "- カテゴリは必ず以下の15種から中心内容に最も合う1つを選ぶこと：\n"
        + " / ".join(CATEGORIES) + "\n\n"
        "【調査メモ】\n" + combined_research
    )

    print("[INFO] Step 2: 候補（最大9件）を4軸10点満点→100点換算で評価中...")
    pool = _call_gemini_structured(score_prompt, CandidatePool, temperature=0.2)

    candidates = []
    seen_keys = set()
    for c in pool.candidates[:9]:
        key = (c.lang.lower().strip(), c.wiki_title.strip().lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)

        total_100 = round(
            c.surprise_10 * 3.5 + c.fun_10 * 2.5 + c.rarity_10 * 2.0 + c.depth_10 * 2.0, 2
        )
        cat = c.category if c.category in CATEGORIES else "奇妙な事物・珍現象"
        candidates.append({
            "candidate_id": len(candidates) + 1,
            "discovery_mode": c.discovery_mode,
            "lang": c.lang.lower().strip() or "ja",
            "wiki_title": c.wiki_title.strip(),
            "ja_title_hint": c.ja_title_hint.strip(),
            "summary_ja": c.summary_ja,
            "category": cat,
            "region": c.region.strip() or "不明",
            "era": c.era.strip() or "不明",
            "is_true_story": c.is_true_story,
            "total_score": total_100,
        })

    print(f"[INFO] 初期評価完了: {len(candidates)}件")
    return candidates


# ==========================================
# Step 3: 確定予定3題のみ詳細調査（Wikipedia本文・Q-ID・日本語版確認・実画像＆クレジット）
# ==========================================
def _clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", "", raw)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:60]


def _is_valid_image_meta(url: str, width: int, height: int) -> bool:
    if not url:
        return False
    lower = url.lower()
    if any(bad in lower for bad in BAD_IMAGE_KEYWORDS):
        return False
    if width and height:
        if width < 260 or height < 180:
            return False
        aspect = width / height
        if aspect < 0.42 or aspect > 2.5:
            return False
    return True


def _fetch_image_credit_from_filename(lang: str, file_title: str) -> dict | None:
    """Wikimedia Commons / Wikipedia の imageinfo からURL・解像度・撮影者・ライセンスを取得"""
    for api_base in ("https://commons.wikimedia.org/w/api.php", f"https://{lang}.wikipedia.org/w/api.php"):
        try:
            resp = requests.get(
                api_base,
                params={
                    "action": "query",
                    "format": "json",
                    "titles": file_title if file_title.startswith("File:") else f"File:{file_title}",
                    "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata",
                    "iiurlwidth": 1000,
                },
                headers=HEADERS,
                timeout=12,
            )
            if resp.status_code == 429:
                time.sleep(2)
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for pid, page in pages.items():
                if str(pid) == "-1":
                    continue
                infos = page.get("imageinfo", [])
                if not infos:
                    continue
                info = infos[0]
                thumb_url = info.get("thumburl") or info.get("url", "")
                w = info.get("thumbwidth") or info.get("width", 0)
                h = info.get("thumbheight") or info.get("height", 0)
                if not _is_valid_image_meta(thumb_url, w, h):
                    return None
                meta = info.get("extmetadata", {})
                artist = _clean_html_text(meta.get("Artist", {}).get("value", ""))
                lic = _clean_html_text(meta.get("LicenseShortName", {}).get("value", ""))
                return {
                    "url": thumb_url,
                    "artist": artist,
                    "license": lic,
                    "file_title": file_title,
                }
        except Exception:
            continue
    return None


def _find_best_article_image(lang: str, title: str, page_obj: dict) -> dict | None:
    """1) pageimage を優先確認 → 2) 不適なら記事内の images から実写真を探索"""
    page_image_name = page_obj.get("pageimage")
    thumb_obj = page_obj.get("thumbnail", {})

    if page_image_name and _is_valid_image_meta(
        thumb_obj.get("source", ""), thumb_obj.get("width", 0), thumb_obj.get("height", 0)
    ):
        credit = _fetch_image_credit_from_filename(lang, page_image_name)
        if credit:
            return credit
        return {"url": thumb_obj["source"], "artist": "", "license": "", "file_title": page_image_name}

    # 記事内画像リストから実写真を探す（最大5枚までチェック）
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "images",
                "imlimit": 15,
            },
            headers=HEADERS,
            timeout=12,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        img_titles = []
        for _, p in pages.items():
            for im in p.get("images", []):
                t = im.get("title", "")
                if t and not any(bad in t.lower() for bad in BAD_IMAGE_KEYWORDS):
                    img_titles.append(t)

        for t in img_titles[:5]:
            # ファイル名の言語プレフィックス（ファイル: 等）を File: に正規化
            clean_name = t.split(":", 1)[-1]
            credit = _fetch_image_credit_from_filename(lang, f"File:{clean_name}")
            if credit:
                return credit
            time.sleep(0.5)
    except Exception as e:
        print(f"[WARN] 記事内画像探索エラー ({lang}:{title}): {e}")

    return None


def _fetch_wiki_article(lang: str, title: str) -> dict | None:
    """本文（最大7000字）・URL・Q-ID・pageimage・日本語版langlinkを1回で取得"""
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    try:
        resp = requests.get(
            api_url,
            params={
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "extracts|pageimages|info|langlinks|pageprops",
                "explaintext": 1,
                "exchars": 7000,
                "pithumbsize": 1000,
                "piprop": "thumbnail|name",
                "inprop": "url",
                "lllang": "ja",
                "ppprop": "wikibase_item",
                "redirects": 1,
            },
            headers=HEADERS,
            timeout=15,
        )
        if resp.status_code == 429:
            time.sleep(3)
            return None
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if str(pid) == "-1" or "missing" in page:
                return None
            lls = page.get("langlinks") or []
            ja_title = (lls[0].get("*") or lls[0].get("title")) if lls else None
            return {
                "lang": lang,
                "title": page.get("title", title),
                "url": page.get("fullurl", ""),
                "extract": (page.get("extract") or "").strip(),
                "qid": page.get("pageprops", {}).get("wikibase_item", ""),
                "ja_title": ja_title,
                "raw_page": page,
            }
    except Exception as e:
        print(f"[WARN] Wikipedia取得失敗 ({lang}:{title}): {e}")
    return None


def _search_wiki_title(lang: str, query: str) -> str | None:
    if not query:
        return None
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={"action": "query", "format": "json", "list": "search", "srsearch": query, "srlimit": 1},
            headers=HEADERS,
            timeout=12,
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
        if hits:
            return hits[0]["title"]
    except Exception:
        pass
    return None


def verify_and_enrich_candidate(cand: dict, used_urls: set, used_qids: set) -> dict | None:
    """採用予定候補の詳細調査（日本語版優先確認・Q-ID重複照合・本文確認・実画像＆クレジット取得）"""
    lang = cand["lang"]
    title = cand["wiki_title"]

    article = _fetch_wiki_article(lang, title)
    time.sleep(0.8)
    if not article:
        resolved = _search_wiki_title(lang, title)
        if resolved:
            article = _fetch_wiki_article(lang, resolved)
            time.sleep(0.8)
    if not article:
        return None

    # Q-ID による同一題材重複防止
    qid = article.get("qid", "")
    if qid and qid in used_qids:
        print(f"[INFO] Q-ID重複により除外: {title} ({qid})")
        return None

    effective = article
    secondary_article = None

    # 外国語版の場合、日本語版の存在確認を必須実施（第3-5項）
    if lang != "ja":
        ja_candidate_title = article.get("ja_title") or cand.get("ja_title_hint")
        if ja_candidate_title:
            ja_art = _fetch_wiki_article("ja", ja_candidate_title)
            time.sleep(0.8)
            # Q-IDが一致（またはlanglinks由来）かつ十分な本文があれば日本語版を優先採用
            if ja_art and len(ja_art["extract"]) >= 300:
                if not qid or not ja_art.get("qid") or ja_art["qid"] == qid:
                    print(f"[INFO] 日本語版Wikipediaを確認・優先採用: {title} -> {ja_art['title']}")
                    secondary_article = article
                    effective = ja_art
                    qid = ja_art.get("qid") or qid

    if not effective["url"] or effective["url"] in used_urls:
        return None
    if len(effective["extract"]) < 260:
        return None

    # 実画像探索（優先記事 → 見つからなければ外国語元記事も確認）
    img_info = _find_best_article_image(effective["lang"], effective["title"], effective["raw_page"])
    if not img_info and secondary_article:
        img_info = _find_best_article_image(secondary_article["lang"], secondary_article["title"], secondary_article["raw_page"])
    if not img_info:
        print(f"[INFO] 適切な実画像が見つからないため保留: {effective['title']}")
        return None

    enriched = dict(cand)
    enriched.update({
        "effective_lang": effective["lang"],
        "effective_title": effective["title"],
        "effective_url": effective["url"],
        "qid": qid,
        "full_text": effective["extract"],
        "image_url": img_info["url"],
        "image_artist": img_info.get("artist", ""),
        "image_license": img_info.get("license", ""),
    })
    return enriched


def _fallback_random_wiki_candidates(used_urls: set, used_qids: set, needed: int, used_cats: set) -> list[dict]:
    """万が一9件の候補集合から3件確定できなかった場合の安全網（配信停止防止）"""
    print(f"[WARN] 候補不足のためWikipediaランダムAPIから安全網補完を実行（必要数: {needed}）")
    results = []
    for lang in ("ja", "en"):
        if len(results) >= needed:
            break
        for _ in range(5):
            if len(results) >= needed:
                break
            try:
                resp = requests.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={
                        "action": "query", "format": "json", "generator": "random",
                        "grnnamespace": 0, "grnlimit": 15,
                        "prop": "pageimages|extracts|info|pageprops",
                        "pithumbsize": 900, "explaintext": 1, "exintro": 1,
                        "inprop": "url", "ppprop": "wikibase_item",
                    },
                    headers=HEADERS,
                    timeout=15,
                )
                resp.raise_for_status()
                pages = resp.json().get("query", {}).get("pages", {})
                for _, p in pages.items():
                    t = p.get("title", "")
                    u = p.get("fullurl", "")
                    ex = (p.get("extract") or "").strip()
                    if not t or not u or u in used_urls or len(ex) < 180:
                        continue
                    if any(ng in t.lower() for ng in ("一覧", "曖昧さ回避", "list of ")):
                        continue
                    cand = {
                        "candidate_id": 90 + len(results),
                        "discovery_mode": "fallback",
                        "lang": lang,
                        "wiki_title": t,
                        "ja_title_hint": "",
                        "summary_ja": ex[:160],
                        "category": next((c for c in CATEGORIES if c not in used_cats), "奇妙な事物・珍現象"),
                        "region": "不明",
                        "era": "不明",
                        "is_true_story": False,
                        "total_score": 50.0,
                    }
                    verified = verify_and_enrich_candidate(cand, used_urls, used_qids)
                    if verified:
                        verified["selection_slot"] = "安全網補完"
                        results.append(verified)
                        used_cats.add(verified["category"])
                        used_urls.add(verified["effective_url"])
                        if len(results) >= needed:
                            break
            except Exception:
                pass
            time.sleep(1.2)
    return results


def select_and_verify_three(
    candidates: list[dict],
    used_urls: set,
    used_qids: set,
    recent_categories: list[str]
) -> list[dict]:
    """上位2題＋Python乱数1題を選定（異なる3カテゴリ・原則2題以上実話・地域偏り回避・不適格時は代替補充）"""
    recent_set = set(recent_categories[-9:])
    pool = sorted(
        candidates,
        key=lambda x: (x["total_score"], x["category"] not in recent_set),
        reverse=True,
    )

    verified: list[dict] = []
    tried_ids: set[int] = set()
    used_cats: set[str] = set()
    used_regions: list[str] = []
    local_urls = set(used_urls)
    local_qids = set(used_qids)

    def _try_verify(cand: dict, slot_name: str) -> bool:
        tried_ids.add(cand["candidate_id"])
        res = verify_and_enrich_candidate(cand, local_urls, local_qids)
        if res:
            res["selection_slot"] = slot_name
            verified.append(res)
            used_cats.add(res["category"])
            used_regions.append(res["region"])
            local_urls.add(res["effective_url"])
            if res.get("qid"):
                local_qids.add(res["qid"])
            return True
        return False

    # 1) 得点枠（上位2題）
    for strict_true_story in (True, False):
        if len(verified) >= 2:
            break
        for cand in pool:
            if len(verified) >= 2:
                break
            if cand["candidate_id"] in tried_ids or cand["category"] in used_cats:
                continue
            if strict_true_story and len(verified) == 1 and not verified[0]["is_true_story"] and not cand["is_true_story"]:
                continue
            _try_verify(cand, "得点枠")

    # 2) ランダム枠（残り適格候補からPythonの完全乱数で1題抽選、不適格時のみ再抽選）
    while len(verified) < 3:
        need_true = sum(1 for v in verified if v["is_true_story"]) < 2
        same_region = used_regions[0] if (len(used_regions) == 2 and used_regions[0] == used_regions[1]) else None

        # 条件を段階的に満たす適格プールを構築
        filter_tiers = [
            lambda c: c["category"] not in used_cats and (not need_true or c["is_true_story"]) and (not same_region or c["region"] != same_region),
            lambda c: c["category"] not in used_cats and (not need_true or c["is_true_story"]),
            lambda c: c["category"] not in used_cats,
            lambda c: True,
        ]
        eligible = []
        for cond in filter_tiers:
            eligible = [c for c in pool if c["candidate_id"] not in tried_ids and cond(c)]
            if eligible:
                break
        if not eligible:
            break

        picked = random.choice(eligible)
        _try_verify(picked, "ランダム枠")

    # 万が一3件未満なら安全網補完
    if len(verified) < 3:
        verified.extend(_fallback_random_wiki_candidates(local_urls, local_qids, 3 - len(verified), used_cats))

    if len(verified) < 3:
        raise RuntimeError(f"詳細調査を通過した候補が3件未満でした（確定: {len(verified)}件）。")

    for i, v in enumerate(verified, 1):
        print(
            f"[INFO] 確定{i} ({v['selection_slot']}): [{v['effective_lang']}] {v['effective_title']} "
            f"| {v['category']} | 地域={v['region']} | 実話={v['is_true_story']} | 得点={v['total_score']} | QID={v.get('qid','')}"
        )
    return verified
