import os
import random
import re
import time

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

HEADERS = {
    "User-Agent": "TriviaMorningBot/5.2 (https://github.com/; contact@example.com)"
}
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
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


# ==========================================
# Pydantic スキーマ（通常探索立案・4軸採点＋外部画像検索クエリ生成）
# ==========================================
class SearchTarget(BaseModel):
    lang: str = Field(description="Wikipedia言語コード（ja または en を中心に、必要なら fr/de/es）")
    suggested_title: str = Field(description="該当言語版Wikipediaに実在する正確な記事名")
    search_query: str = Field(description="記事名で直接ヒットしない場合のWikipedia検索用キーワード（2〜4語）")


class SearchPlan(BaseModel):
    targets: list[SearchTarget] = Field(min_length=12, max_length=16)


class CandidateScore(BaseModel):
    candidate_id: int
    category: str = Field(description="指定15カテゴリのいずれか1つ")
    region: str = Field(description="主な舞台地域（日本/欧州/北米/アジア/中南米/アフリカ/中東/オセアニア/世界共通 など）")
    era: str = Field(description="主な時代（古代/中世/近世/19世紀/20世紀前半/20世紀後半/現代/通時代 など）")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的な出来事や逸話が中心か")
    is_plain_geo_or_bio: bool = Field(
        description="単なる市町村・行政区・施設・駅の紹介、または特筆すべき珍事件のない普通の人物伝なら true"
    )
    surprise_10: float = Field(ge=0, le=10, description="意外性・奇妙さ・驚き（10点満点）")
    fun_10: float = Field(ge=0, le=10, description="題材・エピソードそのものの面白さ（10点満点）")
    rarity_10: float = Field(ge=0, le=10, description="珍しさ・知名度の低さ（10点満点。定番雑学は低く）")
    depth_10: float = Field(ge=0, le=10, description="背景・経緯・説明内容の充実度（10点満点）")
    image_search_queries: list[str] = Field(
        min_length=2, max_length=3,
        description="Wikipedia記事に画像がない場合に外部（Wikimedia Commons / Openverse）で写真を探すための具体的な英語検索語2〜3個"
    )


class ScoringPool(BaseModel):
    scores: list[CandidateScore]


def _call_gemini_structured(prompt: str, schema, temperature: float = 0.4):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_err = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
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
                err_str = str(e)
                print(f"[WARN] 構造化生成失敗 ({model_name} / 試行{attempt + 1}): {e}")
                last_err = e
                if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt == 0:
                    print("[INFO] レート制限回避のため15秒待機して再試行します...")
                    time.sleep(15)
                    continue
                break
    raise RuntimeError(f"Gemini API構造化生成に失敗しました: {last_err}")


# ==========================================
# Step 1: 候補抽出（画像有無では落とさない！実在・本文長・地味記事除外のみ）
# ==========================================
def _is_boring_title(title: str) -> bool:
    lt = title.lower()
    return any(ng in lt for ng in BORING_TITLE_KEYWORDS)


def _fetch_wiki_intro(lang: str, title: str) -> dict | None:
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "extracts|info",
                "explaintext": 1,
                "exintro": 1,
                "exchars": 650,
                "inprop": "url",
                "redirects": 1,
            },
            headers=HEADERS,
            timeout=12,
        )
        if resp.status_code == 429:
            time.sleep(3)
            return None
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for pid, p in pages.items():
            if str(pid) == "-1" or "missing" in p:
                continue
            extract = (p.get("extract") or "").strip()
            t = p.get("title", "")
            u = p.get("fullurl", "")
            if not t or not u or _is_boring_title(t):
                continue
            if "曖昧さ回避" in extract or "may refer to:" in extract.lower():
                continue
            return {"lang": lang, "wiki_title": t, "url": u, "extract": extract}
    except Exception as e:
        print(f"[WARN] Wikipedia冒頭取得失敗 ({lang}:{title}): {e}")
    return None


def _search_wiki_and_get_intro(lang: str, suggested_title: str, query: str, seen_urls: set) -> dict | None:
    min_len = 110 if lang == "ja" else 180

    if suggested_title:
        hit = _fetch_wiki_intro(lang, suggested_title)
        time.sleep(0.5)
        if hit and hit["url"] not in seen_urls and len(hit["extract"]) >= min_len:
            return hit

    if query:
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "list": "search",
                    "srsearch": query,
                    "srnamespace": 0,
                    "srlimit": 4,
                },
                headers=HEADERS,
                timeout=12,
            )
            if resp.status_code == 429:
                time.sleep(3)
                return None
            resp.raise_for_status()
            for item in resp.json().get("query", {}).get("search", []):
                if _is_boring_title(item["title"]):
                    continue
                hit = _fetch_wiki_intro(lang, item["title"])
                time.sleep(0.5)
                if hit and hit["url"] not in seen_urls and len(hit["extract"]) >= min_len:
                    return hit
        except Exception as e:
            print(f"[WARN] Wikipedia検索API失敗 ({lang}:{query}): {e}")
    return None


def _looks_like_plain_geo_or_bio_extract(extract: str) -> bool:
    """ランダムAPIから地味な市町村・駅・一般人物伝を簡易除外"""
    head = extract[:140].lower()
    ng_patterns = (
        "にある市", "にある町", "にある村", "の行政区", "に位置する", "の駅である",
        "is a village in", "is a town in", "is a city in", "is a municipality in",
        "is a commune in", "is a district in", "is a railway station",
        "was a politician", "is a footballer", "was an american politician",
        "日本の政治家", "日本の実業家", "日本のサッカー選手", "日本の野球選手",
    )
    return any(p in head for p in ng_patterns)


def _fetch_true_random_wiki(lang: str, seen_urls: set, relaxed: bool = False) -> dict | None:
    """ランダム枠：地名・市町村・普通の人物伝を避けつつWikipediaランダムAPIから抽出（画像有無は問わない）"""
    min_len = (130 if relaxed else 220) if lang == "ja" else (220 if relaxed else 360)
    for _ in range(8):
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "random",
                    "grnnamespace": 0,
                    "grnlimit": 20,
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "exintro": 1,
                    "exchars": 650,
                    "inprop": "url",
                },
                headers=HEADERS,
                timeout=12,
            )
            if resp.status_code == 429:
                time.sleep(3)
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            valid = []
            for _, p in pages.items():
                t = p.get("title", "")
                u = p.get("fullurl", "")
                ex = (p.get("extract") or "").strip()
                if not t or not u or u in seen_urls or len(ex) < min_len:
                    continue
                if _is_boring_title(t) or _looks_like_plain_geo_or_bio_extract(ex):
                    continue
                if "曖昧さ回避" in ex or "may refer to:" in ex.lower():
                    continue
                valid.append({"lang": lang, "wiki_title": t, "url": u, "extract": ex})
            if valid:
                return random.choice(valid)
        except Exception as e:
            print(f"[WARN] Wikipediaランダム取得エラー ({lang}): {e}")
        time.sleep(1.0)
    return None


def discover_and_score_candidates(used_titles: set, used_urls: set, recent_categories: list[str]) -> list[dict]:
    """
    案B実装：
    1) Gemini無料枠で縛りを緩めて「本当に面白い実話・珍事件・雑学」を14件立案 → Wikipedia公式APIで実在・本文長確認して最大7件確保
    2) WikipediaランダムAPIから「地名・一般人物伝以外」を2件（うち1件緩和）確保 → 計最大9件
    3) 9件を4軸採点＋地味記事フラグ＋外部画像検索クエリ生成
    """
    recent_cat_str = "、".join(recent_categories[-9:]) if recent_categories else "なし"
    used_sample = "、".join(list(used_titles)[-50:]) if used_titles else "なし"

    plan_prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の凄腕リサーチャーです。\n"
        "読んだ人が思わず誰かに話したくなる、最高に面白くて珍しいWikipedia記事を**14件**（日本語版7件・英語版7件程度）ピックアップしてください。\n\n"
        "【目指すクオリティの例（これらは例なのでそのまま出さないこと）】\n"
        "- 『拾った石で宮殿を建てた』（シュヴァルの理想宮）\n"
        "- 『同じ曲を840回弾く夜』（ヴェクサシオン）\n"
        "- 『南極の氷から百年前の酒』（シャクルトン遠征隊のウイスキー）\n"
        "- 『猫が市長に選ばれた米国の町』（スタッブス）\n"
        "- 『ゾウ一頭に二人でポロ』（エレファントポロ）\n\n"
        "【厳守条件】\n"
        "1. 14件中10件以上は、具体的な年号・場所・出来事・意外な結果（オチ）がある「実話・珍事件・奇妙な裁判/制度/商業・珍発明・動物の逸話・珍しい競技や建築」にすること。\n"
        "2. 残り3〜4件は、単なる図鑑説明ではなく驚きの仕組みや由来がある純粋雑学（科学・数学・道具・食・言語・動植物）にすること。\n"
        "3. **絶対に避ける題材**：単なる市町村・行政区の紹介、駅や商業施設の説明、珍事件のない一般的な人物伝、超定番雑学（エミュー戦争、テネレの木、肋骨レコード、サンベリーナ、上記のお手本5件）。\n"
        "4. 14件は幅広いカテゴリ・地域・時代に分散させ、必ずWikipediaに実在する正確な記事名（`suggested_title`）と検索用キーワード（`search_query`）を出すこと。\n"
        "5. 画像の有無は気にせず、**純粋にネタの面白さだけで選ぶこと**。\n"
        f"6. 既出と重複させないこと：{used_sample}\n"
        f"7. 直近の配信カテゴリ（なるべく分散）：{recent_cat_str}\n"
    )

    print("[INFO] Step 1a: Gemini無料枠で面白い実話・雑学候補14件を立案中...")
    plan = _call_gemini_structured(plan_prompt, SearchPlan, temperature=0.85)

    normal_candidates = []
    seen_urls = set(used_urls)

    print("[INFO] Step 1b: Wikipedia公式APIで実在・本文長を軽量確認中（画像有無では落とさない）...")
    for tgt in plan.targets:
        if len(normal_candidates) >= 7:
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
        r_lang = random.choice(["ja", "en"])
        hit = _fetch_true_random_wiki(r_lang, seen_urls, relaxed=relaxed)
        if hit:
            seen_urls.add(hit["url"])
            hit["discovery_mode"] = mode
            random_candidates.append(hit)

    raw_candidates = (normal_candidates + random_candidates)[:9]
    if len(raw_candidates) < 3:
        raise RuntimeError("Wikipedia公式APIから有効な候補を3件以上取得できませんでした。")

    for idx, c in enumerate(raw_candidates, 1):
        c["candidate_id"] = idx

    print(f"[INFO] 候補実在確認完了: 通常 {len(normal_candidates)}件 + ランダム {len(random_candidates)}件 = 計 {len(raw_candidates)}件")

    # Step 2: 4軸10点満点評価 ＋ 地味記事判定 ＋ 本文内容に基づく外部画像検索クエリ生成
    cand_lines = []
    for c in raw_candidates:
        cand_lines.append(
            f"[ID:{c['candidate_id']}] ({c['lang']} / {c['discovery_mode']}) {c['wiki_title']}\n"
            f"冒頭要約: {c['extract'][:420]}"
        )

    score_prompt = (
        "あなたは雑学新聞の編集デスクです。以下はWikipediaに実在する記事の冒頭要約（最大9件）です。\n"
        "全件について、4項目（各0.0〜10.0点）で厳正に採点し、属性と外部画像検索用キーワードを返してください。\n\n"
        "【4軸評価基準（各10点満点）】\n"
        "- surprise_10（重み35%）: 意外性・奇妙さ・驚き（常識とのギャップ、初見の衝撃）\n"
        "- fun_10（重み25%）: 題材・エピソードそのものの面白さ（他人に話したくなる度合い）\n"
        "- rarity_10（重み20%）: 珍しさ・知名度の低さ（一般常識・定番雑学は大きく減点）\n"
        "- depth_10（重み20%）: 背景・経緯・オチの充実度（単なる人口統計・施設紹介・普通の経歴は0〜3点）\n\n"
        "【is_plain_geo_or_bio の厳格判定】\n"
        "- 単なる市町村・行政区の地理・人口紹介、駅やホテル紹介、珍事件のない一般的な人物伝なら必ず true にすること。\n"
        "【image_search_queries】\n"
        "- 本文内容を分析し、Wikipedia記事に写真がない場合に外部（Wikimedia Commons / Openverse）で関連写真を探すための具体的な英語キーワードを2〜3個生成すること（例：固有名詞＋事物名、関連する動物・建造物・歴史的風景など）。\n"
        "【カテゴリ（15種から中心内容に最も合う1つ）】\n"
        + " / ".join(CATEGORIES) + "\n\n"
        + "\n\n".join(cand_lines)
    )

    print(f"[INFO] Step 2: 実在候補 {len(raw_candidates)}件を4軸評価＆画像検索クエリ生成中...")
    time.sleep(3)
    scoring = _call_gemini_structured(score_prompt, ScoringPool, temperature=0.2)

    score_map = {s.candidate_id: s for s in scoring.scores}
    evaluated = []
    for c in raw_candidates:
        s = score_map.get(c["candidate_id"])
        if not s:
            continue
        total_100 = round(
            s.surprise_10 * 3.5 + s.fun_10 * 2.5 + s.rarity_10 * 2.0 + s.depth_10 * 2.0, 2
        )
        cat = s.category if s.category in CATEGORIES else "奇妙な事物・珍現象"
        item = dict(c)
        item.update({
            "category": cat,
            "region": s.region.strip() or "不明",
            "era": s.era.strip() or "不明",
            "is_true_story": s.is_true_story,
            "is_plain_geo_or_bio": s.is_plain_geo_or_bio,
            "image_search_queries": s.image_search_queries,
            "total_score": total_100,
        })
        evaluated.append(item)

    # 地味な地名・一般人物伝を除外（ただし残り3件未満になる場合は除外しない）
    filtered = [x for x in evaluated if not x["is_plain_geo_or_bio"]]
    if len(filtered) >= 3:
        dropped = [x["wiki_title"] for x in evaluated if x["is_plain_geo_or_bio"]]
        if dropped:
            print(f"[INFO] 地味な地名・一般人物伝を除外: {dropped}")
        evaluated = filtered

    print(f"[INFO] 初期評価完了: {len(evaluated)}件")
    return evaluated


# ==========================================
# 3段階の無料画像探索（Wikipedia記事内 → Commons横断検索 → Openverse API）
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
        if aspect < 0.35 or aspect > 3.0:
            return False
    return True


def _check_image_url_accessible(url: str) -> bool:
    """外部画像URLがPlaywrightから確実に読めるか軽量疎通確認"""
    try:
        r = requests.head(url, headers=HEADERS, timeout=8, allow_redirects=True)
        if r.status_code == 200 and "image" in r.headers.get("Content-Type", "").lower():
            return True
        # HEAD非対応サーバー向けにRange GETで先頭だけ確認
        r2 = requests.get(url, headers={**HEADERS, "Range": "bytes=0-1023"}, timeout=8, stream=True)
        ok = r2.status_code in (200, 206) and "image" in r2.headers.get("Content-Type", "").lower()
        r2.close()
        return ok
    except Exception:
        return False


def _fetch_image_credit_from_filename(lang: str, file_title: str) -> dict | None:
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
                    "width": w or 800,
                    "height": h or 600,
                    "artist": artist,
                    "license": lic,
                    "source_site": "Wikimedia Commons",
                    "is_external": False,
                }
        except Exception:
            continue
    return None


def _find_wiki_article_image(lang: str, title: str, page_obj: dict) -> dict | None:
    """段階1: Wikipedia記事内の pageimage または images から実写真を取得"""
    page_image_name = page_obj.get("pageimage")
    thumb_obj = page_obj.get("thumbnail", {})

    if page_image_name and _is_valid_image_meta(
        thumb_obj.get("source", ""), thumb_obj.get("width", 0), thumb_obj.get("height", 0)
    ):
        credit = _fetch_image_credit_from_filename(lang, page_image_name)
        if credit:
            return credit
        return {
            "url": thumb_obj["source"],
            "width": thumb_obj.get("width", 800),
            "height": thumb_obj.get("height", 600),
            "artist": "",
            "license": "",
            "source_site": "Wikimedia Commons",
            "is_external": False,
        }

    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={"action": "query", "format": "json", "titles": title, "prop": "images", "imlimit": 15},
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
            clean_name = t.split(":", 1)[-1]
            credit = _fetch_image_credit_from_filename(lang, f"File:{clean_name}")
            if credit:
                return credit
            time.sleep(0.4)
    except Exception as e:
        print(f"[WARN] 記事内画像探索エラー ({lang}:{title}): {e}")
    return None


def _search_commons_external_image(queries: list[str]) -> dict | None:
    """段階2: Wikimedia Commons 全文検索API（記事に未掲載の写真・歴史資料を探索）"""
    for q in queries:
        if not q:
            continue
        try:
            resp = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": q,
                    "gsrlimit": 8,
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
            for _, page in pages.items():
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
                artist = _clean_html_text(meta.get("Artist", {}).get("value", ""))
                lic = _clean_html_text(meta.get("LicenseShortName", {}).get("value", ""))
                print(f"[INFO] 外部探索(Commons)で関連写真を取得: query='{q}'")
                return {
                    "url": thumb_url,
                    "width": w or 800,
                    "height": h or 600,
                    "artist": artist,
                    "license": lic,
                    "source_site": "Wikimedia Commons",
                    "is_external": True,
                }
        except Exception as e:
            print(f"[WARN] Commons外部検索失敗 ({q}): {e}")
        time.sleep(0.5)
    return None


def _search_openverse_external_image(queries: list[str]) -> dict | None:
    """段階3: Openverse API（完全無料・APIキー不要・博物館/Flickr等のCC・PD画像横断検索）"""
    for q in queries:
        if not q:
            continue
        try:
            resp = requests.get(
                "https://api.openverse.org/v1/images/",
                params={"q": q, "page_size": 8, "mature": "false"},
                headers=HEADERS,
                timeout=12,
            )
            if resp.status_code != 200:
                continue
            results = resp.json().get("results", [])
            for item in results:
                img_url = item.get("url", "")
                w = item.get("width") or 0
                h = item.get("height") or 0
                if not _is_valid_image_meta(img_url, w, h):
                    continue
                if not _check_image_url_accessible(img_url):
                    continue
                lic = (item.get("license") or "").upper()
                lic_ver = item.get("license_version") or ""
                lic_str = f"CC {lic} {lic_ver}".strip() if lic and lic not in ("PDM", "CC0") else (lic or "CC")
                source_name = (item.get("source") or "Openverse").capitalize()
                artist = _clean_html_text(item.get("creator") or "")
                print(f"[INFO] 外部探索(Openverse/{source_name})で関連写真を取得: query='{q}'")
                return {
                    "url": img_url,
                    "width": w or 800,
                    "height": h or 600,
                    "artist": artist,
                    "license": lic_str,
                    "source_site": f"{source_name} via Openverse",
                    "is_external": True,
                }
        except Exception as e:
            print(f"[WARN] Openverse外部検索失敗 ({q}): {e}")
        time.sleep(0.6)
    return None


# ==========================================
# Step 3: 確定予定3題のみ詳細調査（日本語版優先・Q-ID重複・3段階画像探索・横長優先配置）
# ==========================================
def _fetch_wiki_article(lang: str, title: str) -> dict | None:
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "extracts|pageimages|info|langlinks|pageprops",
                "explaintext": 1,
                "exchars": 7500,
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
        print(f"[WARN] Wikipedia詳細取得失敗 ({lang}:{title}): {e}")
    return None


def verify_and_enrich_candidate(cand: dict, used_urls: set, used_qids: set) -> dict | None:
    lang = cand["lang"]
    title = cand["wiki_title"]

    article = _fetch_wiki_article(lang, title)
    time.sleep(0.6)
    if not article:
        return None

    qid = article.get("qid", "")
    if qid and qid in used_qids:
        print(f"[INFO] Q-ID重複により除外: {title} ({qid})")
        return None

    effective = article
    secondary_article = None

    # 外国語版の場合、日本語版の存在確認を優先（第3-5項）
    if lang != "ja" and article.get("ja_title"):
        ja_art = _fetch_wiki_article("ja", article["ja_title"])
        time.sleep(0.6)
        if ja_art and len(ja_art["extract"]) >= 320:
            if not qid or not ja_art.get("qid") or ja_art["qid"] == qid:
                print(f"[INFO] 日本語版Wikipediaを確認・優先採用: {title} -> {ja_art['title']}")
                secondary_article = article
                effective = ja_art
                qid = ja_art.get("qid") or qid

    if not effective["url"] or effective["url"] in used_urls:
        return None
    if len(effective["extract"]) < 260:
        return None

    # 3段階画像探索（Wikipedia記事に無くても面白いテーマを逃さない）
    img_info = _find_wiki_article_image(effective["lang"], effective["title"], effective["raw_page"])
    if not img_info and secondary_article:
        img_info = _find_wiki_article_image(secondary_article["lang"], secondary_article["title"], secondary_article["raw_page"])

    if not img_info:
        ext_queries = list(cand.get("image_search_queries") or [])
        if effective["lang"] == "en":
            ext_queries.insert(0, effective["title"])
        elif secondary_article and secondary_article["lang"] == "en":
            ext_queries.insert(0, secondary_article["title"])

        img_info = _search_commons_external_image(ext_queries)
    if not img_info:
        img_info = _search_openverse_external_image(cand.get("image_search_queries") or [effective["title"]])
    if not img_info:
        print(f"[INFO] 3段階探索でも画像が取得できなかったため保留: {effective['title']}")
        return None

    w = img_info.get("width") or 800
    h = img_info.get("height") or 600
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
        "image_source_site": img_info.get("source_site", "Wikimedia Commons"),
        "is_external_image": img_info.get("is_external", False),
    })
    return enriched


def select_and_verify_three(
    candidates: list[dict],
    used_urls: set,
    used_qids: set,
    recent_categories: list[str]
) -> list[dict]:
    """上位2題＋Python乱数1題を選定し、確定後に最も横長な写真の記事を上段01へ自動配置"""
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

    # 2) ランダム枠（残り適格候補からPythonの完全乱数で1題抽選）
    while len(verified) < 3:
        need_true = sum(1 for v in verified if v["is_true_story"]) < 2
        same_region = used_regions[0] if (len(used_regions) == 2 and used_regions[0] == used_regions[1]) else None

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

    if len(verified) < 3:
        raise RuntimeError(f"詳細調査を通過した候補が3件未満でした（確定: {len(verified)}件）。")

    # 要件②：最も横長な写真（image_aspectが最大）の記事を自動で上段01（インデックス0）に配置
    best_top_idx = max(range(len(verified)), key=lambda i: verified[i]["image_aspect"])
    if best_top_idx != 0:
        verified[0], verified[best_top_idx] = verified[best_top_idx], verified[0]

    for i, v in enumerate(verified, 1):
        ext_tag = " [外部画像]" if v["is_external_image"] else ""
        print(
            f"[INFO] 確定0{i} ({v['selection_slot']}): [{v['effective_lang']}] {v['effective_title']} "
            f"| {v['category']} | 実話={v['is_true_story']} | 得点={v['total_score']} | 画像比率={v['image_aspect']}{ext_tag}"
        )
    return verified
