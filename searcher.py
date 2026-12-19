import os
import random
import re
import sys
import time

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Actionsログで時刻が1行ずつリアルタイム表示されるよう行バッファリングを有効化
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

HEADERS = {
    "User-Agent": "TriviaMorningBot/5.6 (https://github.com/; contact@example.com)"
}
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
RETRYABLE_GEMINI_ERRORS = (
    "429", "500", "502", "503", "504",
    "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"
)

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
]

# 「肋骨レコード」系のマイナー裏文化・珍技術・日用品を混ぜるための日替わり切り口プール
DISCOVERY_ANGLES = [
    "禁制・地下文化・DIYメディア・奇妙な表現手法（例：ソ連の肋骨レコードのような裏文化・代替技術の逸話）",
    "忘れられた珍発明・失敗作・日用品や食品の意外すぎる誕生秘話",
    "奇妙な法律・裁判・行政ルール・商売や広告が引き起こした実話",
    "動物・昆虫・植物が関わった意外な歴史的事件や不思議な生態",
    "建築・音楽・美術・出版・スポーツにまつわる常識外れな記録や珍事",
    "科学・医学・数学・言語・地図の意外な発見や勘違いから生まれた出来事",
    "世界各国の珍しい祭り・風習・伝統行事・生活の知恵",
]

BAD_IMAGE_KEYWORDS = (
    ".svg", ".gif", ".ogv", ".webm", ".pdf", ".tif", ".tiff",
    "icon", "logo", "flag_of", "coat_of_arms", "locator_map",
    "pictogram", "commons-logo", "question_book", "ambox",
    "wikiquote", "wikisource", "wiktionary", "edit-clear", "crystal_clear",
    "padlock", "stub", "disambig", "symbol", "nuvola"
)

BORING_TITLE_KEYWORDS = (
    "一覧", "曖昧さ回避", "list of ", "(disambiguation)", "駅", "市町村",
    "の行政区画", "の町丁", "中学校", "高等学校", "小学校", "の選手一覧",
    "district", "municipality", "railway station", "county,"
)


class SearchTarget(BaseModel):
    lang: str = Field(description="Wikipedia言語コード（ja または en を中心に、必要なら fr/de/es）")
    suggested_title: str = Field(description="該当言語版Wikipediaに実在する正確な記事名")
    search_query: str = Field(description="記事名で直接ヒットしない場合のWikipedia検索用キーワード（2〜4語）")


class SearchPlan(BaseModel):
    targets: list[SearchTarget] = Field(min_length=11, max_length=15)


class CandidateScore(BaseModel):
    candidate_id: int
    category: str = Field(description="指定15カテゴリのいずれか1つ")
    region: str = Field(description="主な舞台地域")
    era: str = Field(description="主な時代")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的な出来事や逸話が中心か")
    is_plain_geo_or_bio: bool = Field(
        description="単なる市町村・行政区・施設・駅の紹介、または特筆すべき珍事件のない普通の人物伝なら true"
    )
    surprise_10: float = Field(ge=0, le=10)
    fun_10: float = Field(ge=0, le=10)
    rarity_10: float = Field(ge=0, le=10)
    depth_10: float = Field(ge=0, le=10, description="400字以上の長文記事にできる背景・経緯の充実度（ひとことで終わる豆知識は2〜5点）")
    image_search_queries: list[str] = Field(
        min_length=2, max_length=3,
        description="Wikipedia記事に画像がない場合に外部（Commons / Openverse）で写真を探すための具体的な英語検索語2〜3個"
    )


class ScoringPool(BaseModel):
    scores: list[CandidateScore]


# ==========================================
# 共通リトライヘルパー（タイムアウト設定＋高速バックオフ）
# ==========================================
def _make_client(timeout_ms: int = 75_000):
    api_key = os.environ["GEMINI_API_KEY"]
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    except Exception:
        return genai.Client(api_key=api_key)


def _call_gemini_structured(prompt: str, schema, temperature: float = 0.4):
    client = _make_client(timeout_ms=75_000)
    last_err = None
    backoff_seconds = [3, 8, 15]

    for round_idx in range(2):
        for model_name in MODELS_TO_TRY:
            for attempt, wait_sec in enumerate(backoff_seconds, start=1):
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
                    if resp.parsed is not None:
                        return resp.parsed
                    raise RuntimeError("response.parsed が None でした")
                except Exception as e:
                    err_str = str(e)
                    print(f"[WARN] 構造化生成失敗 (round {round_idx + 1} / {model_name} / 試行{attempt}): {e}", flush=True)
                    last_err = e
                    if any(code in err_str for code in RETRYABLE_GEMINI_ERRORS):
                        sleep_for = wait_sec + random.uniform(0.3, 1.2)
                        print(f"[INFO] 一時エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                        time.sleep(sleep_for)
                        continue
                    break
        if round_idx == 0:
            print("[INFO] 全モデルで失敗したため、15秒待機してもう1周リトライします...", flush=True)
            time.sleep(15)

    raise RuntimeError(f"Gemini API構造化生成に失敗しました: {last_err}")


def _wiki_get_json(url: str, params: dict, timeout: int = 12) -> dict | None:
    for attempt, wait_sec in enumerate((1.5, 4, 8), start=1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                print(f"[WARN] Wikimedia API {resp.status_code} (試行{attempt}) -> {wait_sec}秒待機", flush=True)
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < 3:
                time.sleep(wait_sec)
                continue
            print(f"[WARN] Wikimedia API取得失敗 ({url}): {e}", flush=True)
    return None


def _clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", "", raw)
    text = re.sub(r"\s+", " ", text).strip()
    half = len(text) // 2
    if half >= 4 and text[:half].strip() == text[half:].strip():
        text = text[:half].strip()
    return text[:80]


def _is_boring_title(title: str) -> bool:
    lt = title.lower()
    return any(ng in lt for ng in BORING_TITLE_KEYWORDS)


# ==========================================
# Step 1: 候補抽出・冒頭確認
# ==========================================
def _fetch_wiki_intro(lang: str, title: str) -> dict | None:
    data = _wiki_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {
            "action": "query", "format": "json", "titles": title,
            "prop": "extracts|info", "explaintext": 1, "exintro": 1,
            "exchars": 650, "inprop": "url", "redirects": 1,
        },
        timeout=10,
    )
    if not data:
        return None
    for pid, p in data.get("query", {}).get("pages", {}).items():
        if str(pid) == "-1" or "missing" in p:
            continue
        extract = (p.get("extract") or "").strip()
        t, u = p.get("title", ""), p.get("fullurl", "")
        if not t or not u or _is_boring_title(t):
            continue
        if "曖昧さ回避" in extract or "may refer to:" in extract.lower():
            continue
        return {"lang": lang, "wiki_title": t, "url": u, "extract": extract}
    return None


def _search_wiki_and_get_intro(lang: str, suggested_title: str, query: str, seen_urls: set) -> dict | None:
    min_len = 80 if lang == "ja" else 130
    if suggested_title:
        hit = _fetch_wiki_intro(lang, suggested_title)
        time.sleep(0.15)
        if hit and hit["url"] not in seen_urls and len(hit["extract"]) >= min_len:
            return hit
    if query:
        data = _wiki_get_json(
            f"https://{lang}.wikipedia.org/w/api.php",
            {"action": "query", "format": "json", "list": "search", "srsearch": query, "srnamespace": 0, "srlimit": 3},
            timeout=10,
        )
        if data:
            for item in data.get("query", {}).get("search", []):
                if _is_boring_title(item["title"]):
                    continue
                hit = _fetch_wiki_intro(lang, item["title"])
                time.sleep(0.15)
                if hit and hit["url"] not in seen_urls and len(hit["extract"]) >= min_len:
                    return hit
    return None


def _looks_like_plain_geo_or_bio_extract(extract: str) -> bool:
    head = extract[:140].lower()
    ng_patterns = (
        "にある市", "にある町", "にある村", "の行政区", "に位置する", "の駅である",
        "is a village in", "is a town in", "is a city in", "is a municipality in",
        "is a commune in", "is a district in", "is a railway station",
        "was a politician", "is a footballer", "was an american politician",
        "日本の政治家", "日本の実業家", "日本のサッカー選手", "日本の野球選手",
    )
    return any(p in head for p in ng_patterns)


def _fetch_true_random_wiki(lang: str, seen_urls: set, relaxed: bool = False, require_image: bool = False) -> dict | None:
    min_len = (90 if relaxed else 200) if lang == "ja" else (150 if relaxed else 320)
    for _ in range(5):
        params = {
            "action": "query", "format": "json", "generator": "random",
            "grnnamespace": 0, "grnlimit": 20, "prop": "extracts|info|pageimages",
            "explaintext": 1, "exintro": 1, "exchars": 650, "inprop": "url",
            "pithumbsize": 800,
        }
        data = _wiki_get_json(f"https://{lang}.wikipedia.org/w/api.php", params, timeout=10)
        if data:
            valid = []
            for _, p in data.get("query", {}).get("pages", {}).items():
                t, u, ex = p.get("title", ""), p.get("fullurl", ""), (p.get("extract") or "").strip()
                if not t or not u or u in seen_urls or len(ex) < min_len:
                    continue
                if _is_boring_title(t) or _looks_like_plain_geo_or_bio_extract(ex):
                    continue
                if "曖昧さ回避" in ex or "may refer to:" in ex.lower():
                    continue
                if require_image:
                    thumb = p.get("thumbnail", {})
                    if not _is_valid_image_meta(thumb.get("source", ""), thumb.get("width", 0), thumb.get("height", 0)):
                        continue
                valid.append({"lang": lang, "wiki_title": t, "url": u, "extract": ex})
            if valid:
                return random.choice(valid)
        time.sleep(0.4)
    return None


def discover_and_score_candidates(
    used_titles: set,
    used_urls: set,
    recent_categories: list[str],
    target_count: int = 10,
) -> list[dict]:
    recent_cat_str = "、".join(recent_categories[-9:]) if recent_categories else "なし"
    used_sample = "、".join(list(used_titles)[-60:]) if used_titles else "なし"

    # 要件3：「肋骨レコード」系のマイナー裏文化・珍技術・日用品を毎回確実に混ぜる
    picked_angles = random.sample(DISCOVERY_ANGLES, 4)
    if DISCOVERY_ANGLES[0] not in picked_angles and random.random() < 0.6:
        picked_angles[0] = DISCOVERY_ANGLES[0]

    plan_prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の凄腕リサーチャーです。\n"
        "読んだ人が思わず誰かに話したくなる、最高に面白くて珍しいWikipedia記事を**13件**（日本語版7件・英語版6件程度）ピックアップしてください。\n\n"
        "【本日の重点切り口（これらをバランスよく混ぜること）】\n"
        + "\n".join(f"- {ang}" for ang in picked_angles) + "\n\n"
        "【内訳と方針】\n"
        "- 10〜11件：本編3記事向け。ネットの定番奇譚リストの使い回しに偏らず、**マイナーな裏文化・珍技術・日用品の歴史・奇妙な制度や商売・実話**を幅広く掘り起こすこと。\n"
        "- 2〜3件：ちょこっと雑学向け。長文にはしにくいが「ひとことで『へぇ〜』と驚く短い豆知識・語源・単位・動植物の不思議な性質」。\n"
        "- Wikipedia本文に「〜とも言われている」「〜という説がある」等の面白い仮説・伝承がある題材も歓迎する。\n"
        "- **絶対に避ける題材**：単なる市町村・行政区・駅・商業施設の紹介、珍事件のない一般的な人物伝。\n"
        "- 必ず該当言語版Wikipediaに実在する正確な記事名（`suggested_title`）と検索語（`search_query`）を出すこと。\n"
        f"- 既出と重複させないこと：{used_sample}\n"
        f"- 直近の配信カテゴリ：{recent_cat_str}\n"
    )

    print(f"[INFO] 候補探索を開始します（目標プール数: {target_count}件）...", flush=True)
    plan = _call_gemini_structured(plan_prompt, SearchPlan, temperature=0.88)
    normal_candidates = []
    seen_urls = set(used_urls)

    for tgt in plan.targets:
        if len(normal_candidates) >= max(6, target_count - 2):
            break
        lang = tgt.lang.lower().strip()
        if lang not in ("ja", "en", "fr", "de", "es", "it"):
            lang = "en"
        hit = _search_wiki_and_get_intro(lang, tgt.suggested_title.strip(), tgt.search_query.strip(), seen_urls)
        if hit:
            seen_urls.add(hit["url"])
            hit["discovery_mode"] = "normal"
            normal_candidates.append(hit)

    random_candidates = []
    for mode, relaxed in (("random", False), ("random_relaxed", True)):
        hit = _fetch_true_random_wiki(random.choice(["ja", "en"]), seen_urls, relaxed=relaxed)
        if hit:
            seen_urls.add(hit["url"])
            hit["discovery_mode"] = mode
            random_candidates.append(hit)

    raw_candidates = (normal_candidates + random_candidates)[:target_count]
    print(f"[INFO] 実在確認済み候補: 通常 {len(normal_candidates)}件 + ランダム {len(random_candidates)}件 = 計 {len(raw_candidates)}件", flush=True)
    if not raw_candidates:
        return []

    for idx, c in enumerate(raw_candidates, 1):
        c["candidate_id"] = idx

    cand_lines = [
        f"[ID:{c['candidate_id']}] ({c['lang']} / {c['discovery_mode']}) {c['wiki_title']}\n冒頭要約: {c['extract'][:400]}"
        for c in raw_candidates
    ]
    score_prompt = (
        "以下のWikipedia実在記事候補について、4項目（各0〜10点）で厳正に採点し、属性と外部画像検索クエリを返してください。\n"
        "・surprise_10 (35%): 意外性・奇妙さ・驚き\n"
        "・fun_10 (25%): エピソード・豆知識そのものの面白さ\n"
        "・rarity_10 (20%): 珍しさ・知名度の低さ（マイナーな裏文化・珍技術・日用品の逸話は高評価、超定番ネタはやや控えめ）\n"
        "・depth_10 (20%): 400字以上の長文にできる背景・経緯の充実度（ひとことで終わる短い豆知識は2〜5点、単なる地名・普通の経歴は0〜2点）\n"
        "・is_plain_geo_or_bio: 単なる市町村・施設・駅、普通の人物伝なら true\n"
        "・image_search_queries: 本文内容に基づき、外部（Commons/Openverse）で関連写真を探す具体的な英語検索語2〜3個\n"
        "・カテゴリ（15種から選択）: " + " / ".join(CATEGORIES) + "\n\n"
        + "\n\n".join(cand_lines)
    )
    time.sleep(1.5)
    scoring = _call_gemini_structured(score_prompt, ScoringPool, temperature=0.2)
    score_map = {s.candidate_id: s for s in scoring.scores}

    evaluated = []
    for c in raw_candidates:
        s = score_map.get(c["candidate_id"])
        if not s:
            continue
        total_100 = round(s.surprise_10 * 3.5 + s.fun_10 * 2.5 + s.rarity_10 * 2.0 + s.depth_10 * 2.0, 2)
        item = dict(c)
        item.update({
            "category": s.category if s.category in CATEGORIES else "奇妙な事物・珍現象",
            "region": s.region.strip() or "不明",
            "era": s.era.strip() or "不明",
            "is_true_story": s.is_true_story,
            "is_plain_geo_or_bio": s.is_plain_geo_or_bio,
            "surprise_10": s.surprise_10,
            "fun_10": s.fun_10,
            "depth_10": s.depth_10,
            "image_search_queries": s.image_search_queries,
            "total_score": total_100,
        })
        evaluated.append(item)

    filtered = [x for x in evaluated if not x["is_plain_geo_or_bio"]]
    return filtered if len(filtered) >= 4 else evaluated


# ==========================================
# 3段階画像探索
# ==========================================
def _is_valid_image_meta(url: str, width: int, height: int) -> bool:
    if not url or any(bad in url.lower() for bad in BAD_IMAGE_KEYWORDS):
        return False
    if width and height:
        if width < 200 or height < 140 or (width / height) < 0.35 or (width / height) > 3.2:
            return False
    return True


def _check_image_url_accessible(url: str) -> bool:
    try:
        r = requests.head(url, headers=HEADERS, timeout=6, allow_redirects=True)
        if r.status_code == 200 and "image" in r.headers.get("Content-Type", "").lower():
            return True
        r2 = requests.get(url, headers={**HEADERS, "Range": "bytes=0-1023"}, timeout=6, stream=True)
        ok = r2.status_code in (200, 206) and "image" in r2.headers.get("Content-Type", "").lower()
        r2.close()
        return ok
    except Exception:
        return False


def _fetch_image_credit_from_filename(lang: str, file_title: str) -> dict | None:
    clean_file = file_title if file_title.startswith("File:") else f"File:{file_title}"
    for api_base in ("https://commons.wikimedia.org/w/api.php", f"https://{lang}.wikipedia.org/w/api.php"):
        data = _wiki_get_json(
            api_base,
            {
                "action": "query", "format": "json", "titles": clean_file,
                "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": 1000,
            },
            timeout=10,
        )
        if not data:
            continue
        for pid, page in data.get("query", {}).get("pages", {}).items():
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
            return {
                "url": thumb_url, "width": w or 800, "height": h or 600,
                "artist": _clean_html_text(meta.get("Artist", {}).get("value", "")),
                "license": _clean_html_text(meta.get("LicenseShortName", {}).get("value", "")),
                "description": _clean_html_text(meta.get("ImageDescription", {}).get("value", "")),
                "file_title": file_title, "source_site": "Wikimedia Commons", "is_external": False,
            }
    return None


def _find_wiki_article_image(lang: str, title: str, page_obj: dict) -> dict | None:
    page_image_name = page_obj.get("pageimage")
    thumb_obj = page_obj.get("thumbnail", {})
    if page_image_name and _is_valid_image_meta(thumb_obj.get("source", ""), thumb_obj.get("width", 0), thumb_obj.get("height", 0)):
        credit = _fetch_image_credit_from_filename(lang, page_image_name)
        if credit:
            return credit
        return {
            "url": thumb_obj["source"], "width": thumb_obj.get("width", 800), "height": thumb_obj.get("height", 600),
            "artist": "", "license": "", "description": "", "file_title": page_image_name,
            "source_site": "Wikimedia Commons", "is_external": False,
        }

    data = _wiki_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {"action": "query", "format": "json", "titles": title, "prop": "images", "imlimit": 40},
        timeout=10,
    )
    if data:
        filtered_titles = []
        for _, p in data.get("query", {}).get("pages", {}).items():
            for im in p.get("images", []):
                t = im.get("title", "")
                if t and not any(bad in t.lower() for bad in BAD_IMAGE_KEYWORDS):
                    filtered_titles.append(t)
        for t in filtered_titles[:6]:
            credit = _fetch_image_credit_from_filename(lang, f"File:{t.split(':', 1)[-1]}")
            if credit:
                return credit
    return None


def _search_commons_external_image(queries: list[str]) -> dict | None:
    for q in queries[:2]:
        if not q:
            continue
        data = _wiki_get_json(
            "https://commons.wikimedia.org/w/api.php",
            {
                "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
                "gsrsearch": q, "gsrlimit": 10, "prop": "imageinfo",
                "iiprop": "url|size|extmetadata", "iiurlwidth": 1000,
            },
            timeout=10,
        )
        if not data:
            continue
        for _, page in data.get("query", {}).get("pages", {}).items():
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            thumb_url = info.get("thumburl") or info.get("url", "")
            w = info.get("thumbwidth") or info.get("width", 0)
            h = info.get("thumbheight") or info.get("height", 0)
            if not _is_valid_image_meta(thumb_url, w, h):
                continue
            meta = info.get("extmetadata", {})
            return {
                "url": thumb_url, "width": w or 800, "height": h or 600,
                "artist": _clean_html_text(meta.get("Artist", {}).get("value", "")),
                "license": _clean_html_text(meta.get("LicenseShortName", {}).get("value", "")),
                "description": _clean_html_text(meta.get("ImageDescription", {}).get("value", "")),
                "file_title": page.get("title", ""),
                "source_site": "Wikimedia Commons", "is_external": True,
            }
    return None


def _search_openverse_external_image(queries: list[str]) -> dict | None:
    for q in queries[:2]:
        if not q:
            continue
        try:
            resp = requests.get(
                "https://api.openverse.org/v1/images/",
                params={"q": q, "page_size": 6, "mature": "false"},
                headers=HEADERS, timeout=8,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json().get("results", []):
                img_url = item.get("url", "")
                w, h = item.get("width") or 0, item.get("height") or 0
                if not _is_valid_image_meta(img_url, w, h) or not _check_image_url_accessible(img_url):
                    continue
                lic = (item.get("license") or "").upper()
                lic_ver = item.get("license_version") or ""
                lic_str = f"CC {lic} {lic_ver}".strip() if lic and lic not in ("PDM", "CC0") else (lic or "CC")
                return {
                    "url": img_url, "width": w or 800, "height": h or 600,
                    "artist": _clean_html_text(item.get("creator") or ""),
                    "license": lic_str, "description": _clean_html_text(item.get("title") or ""),
                    "file_title": item.get("title") or "",
                    "source_site": f"{(item.get('source') or 'Openverse').capitalize()} via Openverse",
                    "is_external": True,
                }
        except Exception:
            pass
    return None


# ==========================================
# 詳細調査・検証
# ==========================================
def _fetch_wiki_article(lang: str, title: str) -> dict | None:
    data = _wiki_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {
            "action": "query", "format": "json", "titles": title,
            "prop": "extracts|pageimages|info|langlinks|pageprops",
            "explaintext": 1, "exchars": 7500, "pithumbsize": 1000,
            "piprop": "thumbnail|name", "inprop": "url",
            "lllang": "ja", "ppprop": "wikibase_item", "redirects": 1,
        },
        timeout=12,
    )
    if not data:
        return None
    for pid, page in data.get("query", {}).get("pages", {}).items():
        if str(pid) == "-1" or "missing" in page:
            continue
        lls = page.get("langlinks") or []
        ja_title = (lls[0].get("*") or lls[0].get("title")) if lls else None
        return {
            "lang": lang, "title": page.get("title", title), "url": page.get("fullurl", ""),
            "extract": (page.get("extract") or "").strip(),
            "qid": page.get("pageprops", {}).get("wikibase_item", ""),
            "ja_title": ja_title, "raw_page": page,
        }
    return None


def _resolve_wiki_title_fallback(lang: str, title: str) -> str | None:
    data = _wiki_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {"action": "query", "format": "json", "list": "search", "srsearch": title, "srnamespace": 0, "srlimit": 1},
        timeout=10,
    )
    if data:
        hits = data.get("query", {}).get("search", [])
        if hits:
            return hits[0]["title"]
    return None


def verify_and_enrich_candidate(cand: dict, used_urls: set, used_qids: set, min_extract_len: int = 240) -> dict | None:
    lang, title = cand["lang"], cand["wiki_title"]
    article = _fetch_wiki_article(lang, title)
    if not article:
        resolved = _resolve_wiki_title_fallback(lang, title)
        if resolved:
            article = _fetch_wiki_article(lang, resolved)
    time.sleep(0.2)
    if not article:
        print(f"[INFO] 除外(記事未取得): [{lang}] {title}", flush=True)
        return None

    qid = article.get("qid", "")
    if qid and qid in used_qids:
        print(f"[INFO] 除外(Q-ID重複): {title} ({qid})", flush=True)
        return None

    effective, secondary = article, None
    if lang != "ja" and article.get("ja_title"):
        ja_art = _fetch_wiki_article("ja", article["ja_title"])
        time.sleep(0.2)
        if ja_art and len(ja_art["extract"]) >= min_extract_len:
            if not qid or not ja_art.get("qid") or ja_art["qid"] == qid:
                secondary, effective = article, ja_art
                qid = ja_art.get("qid") or qid

    if not effective["url"] or effective["url"] in used_urls:
        print(f"[INFO] 除外(既出URL): {effective['title']}", flush=True)
        return None
    if len(effective["extract"]) < min_extract_len:
        print(f"[INFO] 除外(本文不足 {len(effective['extract'])}字): {effective['title']}", flush=True)
        return None

    img_info = _find_wiki_article_image(effective["lang"], effective["title"], effective["raw_page"])
    if not img_info and secondary:
        img_info = _find_wiki_article_image(secondary["lang"], secondary["title"], secondary["raw_page"])
    if not img_info:
        q = list(cand.get("image_search_queries") or [])
        if effective["lang"] == "en":
            q.insert(0, effective["title"])
        elif secondary and secondary["lang"] == "en":
            q.insert(0, secondary["title"])
        img_info = _search_commons_external_image(q) or _search_openverse_external_image(q)
    if not img_info:
        print(f"[INFO] 除外(画像未取得): [{effective['lang']}] {effective['title']}", flush=True)
        return None

    w, h = img_info.get("width") or 800, img_info.get("height") or 600
    enriched = dict(cand)
    enriched.update({
        "effective_lang": effective["lang"],
        "effective_title": effective["title"],
        "effective_url": effective["url"],
        "qid": qid,
        "full_text": effective["extract"],
        "image_url": img_info["url"],
        "image_width": w,
        "image_height": h,
        "image_aspect": round(w / h, 3),
        "image_artist": img_info.get("artist", ""),
        "image_license": img_info.get("license", ""),
        "image_description": img_info.get("description", ""),
        "image_file_title": img_info.get("file_title", ""),
        "image_source_site": img_info.get("source_site", "Wikimedia Commons"),
        "is_external_image": img_info.get("is_external", False),
    })
    return enriched


def _fallback_random_wiki_candidates(used_urls: set, used_qids: set, needed: int, used_cats: set) -> list[dict]:
    print(f"[WARN] 最終安全網を発動：画像付きWikipediaランダム記事から {needed}件 を補完します", flush=True)
    results = []
    local_urls = set(used_urls)
    for _ in range(10):
        if len(results) >= needed:
            break
        hit = _fetch_true_random_wiki(random.choice(["ja", "en"]), local_urls, relaxed=True, require_image=True)
        if not hit:
            continue
        local_urls.add(hit["url"])
        cand = {
            "candidate_id": 900 + len(results),
            "discovery_mode": "fallback",
            "lang": hit["lang"],
            "wiki_title": hit["wiki_title"],
            "category": next((c for c in CATEGORIES if c not in used_cats), "奇妙な事物・珍現象"),
            "region": "不明",
            "era": "不明",
            "is_true_story": False,
            "depth_10": 6.0,
            "image_search_queries": [hit["wiki_title"]],
            "total_score": 50.0,
        }
        res = verify_and_enrich_candidate(cand, used_urls, used_qids, min_extract_len=180)
        if res:
            res["selection_slot"] = "安全網補完"
            results.append(res)
            used_cats.add(res["category"])
            used_urls.add(res["effective_url"])
            if res.get("qid"):
                used_qids.add(res["qid"])
    return results


def select_main_and_mini_and_tomorrow(
    scheduled_items: list[dict],
    used_titles: set,
    used_urls: set,
    used_qids: set,
    recent_categories: list[str],
) -> tuple[list[dict], dict | None, list[dict]]:
    verified_main: list[dict] = []
    local_urls = set(used_urls)
    local_qids = set(used_qids)
    used_cats: set[str] = set()

    # Step A: 配信予定タブからの予約消費
    for idx, sch in enumerate(scheduled_items[:3], 1):
        print(f"[INFO] 予約記事を検証中 ({idx}/3): [{sch['lang']}] {sch['wiki_title']}", flush=True)
        cand = {
            "candidate_id": 100 + idx,
            "discovery_mode": "scheduled",
            "lang": sch["lang"],
            "wiki_title": sch["wiki_title"],
            "category": sch["category"] if sch["category"] in CATEGORIES else "奇妙な事物・珍現象",
            "region": "予約",
            "era": "予約",
            "is_true_story": True,
            "depth_10": 8.0,
            "image_search_queries": sch.get("image_search_queries") or [sch["wiki_title"]],
            "total_score": 100.0,
        }
        res = verify_and_enrich_candidate(cand, local_urls, local_qids)
        if res:
            res["selection_slot"] = "翌日予約"
            verified_main.append(res)
            local_urls.add(res["effective_url"])
            if res.get("qid"):
                local_qids.add(res["qid"])
            used_cats.add(res["category"])
            print(f"[INFO] 予約記事を本編に採用: [{res['effective_lang']}] {res['effective_title']}", flush=True)

    # Step B: 候補プール取得（予約3件が埋まっている日は軽量な8件、未予約の日は10件）
    pool_target = 8 if len(verified_main) == 3 else 10
    pool = discover_and_score_candidates(
        used_titles=used_titles,
        used_urls=local_urls,
        recent_categories=recent_categories + list(used_cats),
        target_count=pool_target,
    )
    pool.sort(key=lambda x: x["total_score"], reverse=True)
    tried_ids: set[int] = set()

    def _try_pick(c: dict, slot: str, min_extract_len: int = 240) -> dict | None:
        tried_ids.add(c["candidate_id"])
        res = verify_and_enrich_candidate(c, local_urls, local_qids, min_extract_len=min_extract_len)
        if res:
            res["selection_slot"] = slot
            local_urls.add(res["effective_url"])
            if res.get("qid"):
                local_qids.add(res["qid"])
            return res
        return None

    def _fill_main_from_pool(target_pool: list[dict], local_tried: set[int]):
        while len(verified_main) < 3:
            remaining = [
                c for c in target_pool
                if c["candidate_id"] not in local_tried and c["category"] not in used_cats and c.get("depth_10", 6) >= 5.5
            ]
            if not remaining:
                remaining = [c for c in target_pool if c["candidate_id"] not in local_tried and c["category"] not in used_cats]
            if not remaining:
                remaining = [c for c in target_pool if c["candidate_id"] not in local_tried]
            if not remaining:
                break
            pick = remaining[0] if len(verified_main) < 2 else random.choice(remaining)
            local_tried.add(pick["candidate_id"])
            res = verify_and_enrich_candidate(pick, local_urls, local_qids)
            if res:
                res["selection_slot"] = "得点枠" if len(verified_main) < 2 else "ランダム枠"
                verified_main.append(res)
                used_cats.add(res["category"])
                local_urls.add(res["effective_url"])
                if res.get("qid"):
                    local_qids.add(res["qid"])

    _fill_main_from_pool(pool, tried_ids)

    # 安全網1：1回目で3件揃わなければ追加探索を1回だけ実行
    if len(verified_main) < 3:
        print(f"[WARN] 本編が {len(verified_main)}件 のため、追加探索を実行します...", flush=True)
        extra = discover_and_score_candidates(
            used_titles=used_titles,
            used_urls=local_urls,
            recent_categories=recent_categories + list(used_cats),
            target_count=8,
        )
        for idx, c in enumerate(extra, 200):
            c["candidate_id"] = idx
        extra.sort(key=lambda x: x["total_score"], reverse=True)
        extra_tried: set[int] = set()
        _fill_main_from_pool(extra, extra_tried)
        pool.extend([c for c in extra if c["candidate_id"] not in extra_tried])

    # 安全網2：画像付きWikipediaランダム記事で補完
    if len(verified_main) < 3:
        verified_main.extend(
            _fallback_random_wiki_candidates(local_urls, local_qids, 3 - len(verified_main), used_cats)
        )

    if len(verified_main) < 3:
        raise RuntimeError(f"本編3題を確定できませんでした（確定: {len(verified_main)}件）")

    # 最も横長な写真の記事を上段01へ自動配置
    best_top_idx = max(range(len(verified_main)), key=lambda i: verified_main[i]["image_aspect"])
    if best_top_idx != 0:
        verified_main[0], verified_main[best_top_idx] = verified_main[best_top_idx], verified_main[0]

    for i, v in enumerate(verified_main, 1):
        print(f"[INFO] 確定0{i} ({v['selection_slot']}): [{v['effective_lang']}] {v['effective_title']} | {v['category']} | 画像比率={v['image_aspect']}", flush=True)

    # Step C: ちょこっと雑学（「長文にしにくい＝depth_10が低い」かつ意外性がある候補を優先）
    mini_candidate = None
    mini_pool = [c for c in pool if c["candidate_id"] not in tried_ids]
    mini_pool.sort(key=lambda x: (x.get("depth_10", 5.0), -(x.get("surprise_10", 5.0) + x.get("fun_10", 5.0))))
    for c in mini_pool:
        res = _try_pick(c, "ちょこっと雑学", min_extract_len=100)
        if res:
            mini_candidate = res
            print(f"[INFO] ちょこっと雑学確定: [{res['effective_lang']}] {res['effective_title']} (depth={c.get('depth_10')})", flush=True)
            break

    # Step D: 明日予約用の3件
    tomorrow_reserved = []
    for c in pool:
        if len(tomorrow_reserved) == 3:
            break
        if c["candidate_id"] in tried_ids:
            continue
        tomorrow_reserved.append(c)
        tried_ids.add(c["candidate_id"])

    if len(tomorrow_reserved) < 3:
        extra_tm = discover_and_score_candidates(
            used_titles=used_titles,
            used_urls=local_urls,
            recent_categories=recent_categories + list(used_cats),
            target_count=6,
        )
        for c in extra_tm:
            if len(tomorrow_reserved) == 3:
                break
            if c["url"] not in local_urls:
                tomorrow_reserved.append(c)
                local_urls.add(c["url"])

    for idx, art in enumerate(verified_main, 1):
        art["candidate_id"] = idx
    if mini_candidate:
        mini_candidate["candidate_id"] = 99

    return verified_main, mini_candidate, tomorrow_reserved[:3]
