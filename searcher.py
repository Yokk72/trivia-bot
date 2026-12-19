import os
import random
import re
import time

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

HEADERS = {
    "User-Agent": "TriviaMorningBot/5.1 (https://github.com/; contact@example.com)"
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
NORMAL_ANGLES = [
    "奇妙な裁判・法律・行政・条約にまつわる実話",
    "偶然や手違い・勘違いから生まれた珍事件",
    "奇妙な発明・実験・建築・道具の失敗談や誕生秘話",
    "動物や植物が引き起こした珍しい実話・記録",
    "珍しい競技・祭り・風習・商業広告の逸話",
    "科学・数学・地理・言語の意外な仕組みや発見の物語",
    "食べ物・飲み物・日用品にまつわる意外な歴史",
    "芸術・音楽・書籍にまつわる奇妙な出来事や記録",
]

BAD_IMAGE_KEYWORDS = (
    ".svg", ".gif", ".ogv", ".webm", ".pdf", ".tif", ".tiff",
    "icon", "logo", "flag_of", "coat_of_arms", "locator_map",
    "pictogram", "commons-logo", "question_book", "ambox",
    "wikiquote", "wikisource", "wiktionary", "edit-clear", "crystal_clear",
    "padlock", "stub", "disambig", "symbol", "nuvola"
)


# ==========================================
# Pydantic スキーマ（探索プラン用・4軸10点満点評価用）
# ==========================================
class SearchTarget(BaseModel):
    slot_type: str = Field(description="'normal' または 'random_seeded'")
    lang: str = Field(description="検索対象のWikipedia言語コード（ja, en, fr, de, es, it）")
    suggested_title: str = Field(description="該当言語版Wikipediaに実在する可能性が高い具体的な記事名")
    search_query: str = Field(description="記事名で直接ヒットしない場合にWikipedia検索APIで使う短いキーワード（2〜4語）")


class SearchPlan(BaseModel):
    targets: list[SearchTarget] = Field(min_length=7, max_length=7)


class CandidateScore(BaseModel):
    candidate_id: int
    category: str = Field(description="指定15カテゴリのいずれか1つ")
    region: str = Field(description="主な舞台地域（日本/欧州/北米/アジア/中南米/アフリカ/中東/オセアニア/世界共通 など）")
    era: str = Field(description="主な時代（古代/中世/近世/19世紀/20世紀前半/20世紀後半/現代/通時代 など）")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的な出来事や逸話が中心か")
    surprise_10: float = Field(ge=0, le=10, description="意外性・奇妙さ・驚き（10点満点）")
    fun_10: float = Field(ge=0, le=10, description="題材やエピソードそのものの面白さ（10点満点）")
    rarity_10: float = Field(ge=0, le=10, description="珍しさ・知名度の低さ（10点満点。定番雑学は低く）")
    depth_10: float = Field(ge=0, le=10, description="背景・経緯・説明内容の充実度（10点満点）")


class ScoringPool(BaseModel):
    scores: list[CandidateScore]


def _call_gemini_structured(prompt: str, schema, temperature: float = 0.4):
    """無料枠の通常生成のみを使用（429時は15秒待機してリトライ＆フォールバック）"""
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
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    if attempt == 0:
                        print("[INFO] レート制限回避のため15秒待機して再試行します...")
                        time.sleep(15)
                        continue
                break
    raise RuntimeError(f"Gemini API構造化生成に失敗しました: {last_err}")


# ==========================================
# Wikipedia 軽量検索・ランダム取得（Step 1）
# ==========================================
def _fetch_wiki_intro(lang: str, title: str) -> dict | None:
    """初期評価用に記事名・URL・冒頭要約だけを軽量取得"""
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
                "exchars": 550,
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
            if not t or not u:
                continue
            if any(ng in t.lower() for ng in ("一覧", "曖昧さ回避", "list of ", "(disambiguation)")):
                continue
            if "曖昧さ回避" in extract or "may refer to:" in extract.lower():
                continue
            return {"lang": lang, "wiki_title": t, "url": u, "extract": extract}
    except Exception as e:
        print(f"[WARN] Wikipedia冒頭取得失敗 ({lang}:{title}): {e}")
    return None


def _search_wiki_and_get_intro(lang: str, suggested_title: str, query: str, seen_urls: set) -> dict | None:
    """1) suggested_title を直接確認 → 2) なければ search_query でWikipedia公式検索"""
    min_len = 80 if lang == "ja" else 130

    if suggested_title:
        hit = _fetch_wiki_intro(lang, suggested_title)
        time.sleep(0.6)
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
                hit = _fetch_wiki_intro(lang, item["title"])
                time.sleep(0.6)
                if hit and hit["url"] not in seen_urls and len(hit["extract"]) >= min_len:
                    return hit
        except Exception as e:
            print(f"[WARN] Wikipedia検索API失敗 ({lang}:{query}): {e}")
    return None


def _fetch_true_random_wiki(lang: str, seen_urls: set, relaxed: bool = False) -> dict | None:
    """AIのバイアスを完全排除し、WikipediaランダムAPIから実在記事を1件抽出"""
    min_len = (90 if relaxed else 180) if lang == "ja" else (160 if relaxed else 300)
    for _ in range(6):
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "random",
                    "grnnamespace": 0,
                    "grnlimit": 15,
                    "prop": "extracts|pageimages|info",
                    "explaintext": 1,
                    "exintro": 1,
                    "exchars": 550,
                    "pithumbsize": 600,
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
                thumb = p.get("thumbnail", {}).get("source", "")
                if not t or not u or u in seen_urls or len(ex) < min_len:
                    continue
                if not thumb or any(bad in thumb.lower() for bad in BAD_IMAGE_KEYWORDS):
                    continue
                if any(ng in t.lower() for ng in ("一覧", "曖昧さ回避", "list of ", "(disambiguation)")):
                    continue
                if "曖昧さ回避" in ex or "may refer to:" in ex.lower():
                    continue
                valid.append({"lang": lang, "wiki_title": t, "url": u, "extract": ex})
            if valid:
                return random.choice(valid)
        except Exception as e:
            print(f"[WARN] Wikipediaランダム取得エラー ({lang}): {e}")
        time.sleep(1.2)
    return None


def discover_and_score_candidates(used_titles: set, used_urls: set, recent_categories: list[str]) -> list[dict]:
    """
    Step 1: 通常探索6件 ＋ ランダム条件検索1件 ＋ 真のWikipediaランダム2件（うち1件緩和）＝ 最大9件を実在裏取り
    Step 2: 取得した実在記事（最大9件）を4軸10点満点→100点換算で一括評価
    """
    recent_cat_str = "、".join(recent_categories[-9:]) if recent_categories else "なし"
    used_sample = "、".join(list(used_titles)[-50:]) if used_titles else "なし"

    picked_angles = random.sample(NORMAL_ANGLES, 6)
    picked_langs = ["ja", "en", "en", random.choice(["ja", "en"]), random.choice(["fr", "de", "es", "en"]), random.choice(["ja", "en"])]
    random.shuffle(picked_langs)

    rand_seed = {
        "category": random.choice(CATEGORIES),
        "region": random.choice(RANDOM_REGIONS),
        "era": random.choice(RANDOM_ERAS),
        "lang": random.choice(RANDOM_LANGS),
    }

    plan_prompt = (
        "あなたは世界各国の珍しい実話・珍事件・雑学を掘り起こすリサーチャーです。\n"
        "Wikipedia公式APIで実在記事を検索するため、以下の**計7件の探索ターゲット**（通常探索6件＋ランダム条件1件）を作成してください。\n\n"
        "【通常探索（6件：slot_type='normal'）】\n"
        "以下の6つの切り口と言語版に合わせ、他人に話したくなる珍しい実話・珍事件・意外な雑学を1件ずつ提案すること。\n"
        + "\n".join(
            f"- 通常{i}: 切り口「{picked_angles[i-1]}」／言語版「{picked_langs[i-1]}」"
            for i in range(1, 7)
        ) + "\n\n"
        "【ランダム条件探索（1件：slot_type='random_seeded'）】\n"
        f"- ランダム条件: カテゴリ「{rand_seed['category']}」／地域「{rand_seed['region']}」／時代「{rand_seed['era']}」／言語版「{rand_seed['lang']}」\n\n"
        "【厳守事項】\n"
        "- 6件の通常探索のうち少なくとも4件は、具体的な年号・場所・人物・経緯・オチがある実話・珍事件・逸話にすること。\n"
        "- 超定番の頻出雑学（エミュー戦争、テネレの木、シュヴァルの理想宮、ヴェクサシオン、ネイピアの骨、サンベリーナ、肋骨レコード等）や単なる用語・地名紹介は避けること。\n"
        "- 必ず該当言語版Wikipediaに実在する正確な記事名（`suggested_title`）と、フォールバック用の短い検索語（`search_query`）を両方出すこと。\n"
        "- 7件すべて異なるカテゴリ・異なる題材にすること。\n"
        f"- 既出と重複させないこと：{used_sample}\n"
        f"- 直近の配信カテゴリ（なるべく分散）：{recent_cat_str}\n"
    )

    print("[INFO] Step 1a: Gemini無料枠で探索ターゲット7件（通常6＋乱数条件1）を立案中...")
    plan = _call_gemini_structured(plan_prompt, SearchPlan, temperature=0.85)

    raw_candidates = []
    seen_urls = set(used_urls)

    print("[INFO] Step 1b: Wikipedia公式APIで実在記事と冒頭要約を軽量取得中...")
    for tgt in plan.targets:
        lang = tgt.lang.lower().strip()
        if lang not in ("ja", "en", "fr", "de", "es", "it"):
            lang = "en"
        hit = _search_wiki_and_get_intro(lang, tgt.suggested_title.strip(), tgt.search_query.strip(), seen_urls)
        if hit:
            seen_urls.add(hit["url"])
            hit["discovery_mode"] = "normal" if tgt.slot_type == "normal" else "random"
            raw_candidates.append(hit)

    # ランダム探索（残り1件）＋ ランダム探索・初期評価緩和（1件）はWikipediaランダムAPIから直接抽出
    for mode, relaxed in (("random", False), ("random_relaxed", True)):
        r_lang = random.choice(["ja", "en"])
        hit = _fetch_true_random_wiki(r_lang, seen_urls, relaxed=relaxed)
        if hit:
            seen_urls.add(hit["url"])
            hit["discovery_mode"] = mode
            raw_candidates.append(hit)

    # 候補数が極端に少ない場合のみランダムAPIで最大9件まで補充
    while len(raw_candidates) < 6:
        hit = _fetch_true_random_wiki(random.choice(["ja", "en"]), seen_urls, relaxed=True)
        if not hit:
            break
        seen_urls.add(hit["url"])
        hit["discovery_mode"] = "random_relaxed"
        raw_candidates.append(hit)

    if len(raw_candidates) < 3:
        raise RuntimeError("Wikipedia公式APIから有効な候補を3件以上取得できませんでした。")

    raw_candidates = raw_candidates[:9]
    for idx, c in enumerate(raw_candidates, 1):
        c["candidate_id"] = idx

    # Step 2: 実在記事の冒頭要約（最大9件）を4軸10点満点で一括評価
    cand_lines = []
    for c in raw_candidates:
        cand_lines.append(
            f"[ID:{c['candidate_id']}] ({c['lang']} / {c['discovery_mode']}) {c['wiki_title']}\n"
            f"冒頭要約: {c['extract'][:360]}"
        )

    score_prompt = (
        "あなたは雑学新聞の編集デスクです。以下はWikipediaに実在する記事の冒頭要約（最大9件）です。\n"
        "全件について、4項目（各0.0〜10.0点）で厳正かつメリハリをつけて採点してください。\n\n"
        "【4軸評価基準（各10点満点）】\n"
        "- surprise_10（重み35%）: 意外性・奇妙さ・驚き（常識とのギャップ、初見の衝撃）\n"
        "- fun_10（重み25%）: 題材・エピソードそのものの面白さ（他人に話したくなる度合い）\n"
        "- rarity_10（重み20%）: 珍しさ・知名度の低さ（一般常識・定番雑学は大きく減点）\n"
        "- depth_10（重み20%）: 背景・経緯・説明内容の充実度（単なる施設・地名・用語定義は低く）\n\n"
        "【厳守事項】\n"
        "- 日本語版Wikipediaの有無・画像の有無・作りやすさで評価点を変えないこと。\n"
        "- カテゴリは必ず以下の15種から中心内容に最も合う1つを選ぶこと：\n"
        + " / ".join(CATEGORIES) + "\n\n"
        + "\n\n".join(cand_lines)
    )

    print(f"[INFO] Step 2: 実在候補 {len(raw_candidates)}件を4軸10点満点→100点換算で評価中...")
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
            "total_score": total_100,
        })
        evaluated.append(item)

    print(f"[INFO] 初期評価完了: {len(evaluated)}件")
    return evaluated


# ==========================================
# Step 3: 確定予定3題のみ詳細調査（日本語版優先・Q-ID重複照合・実画像＆クレジット）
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
    page_image_name = page_obj.get("pageimage")
    thumb_obj = page_obj.get("thumbnail", {})

    if page_image_name and _is_valid_image_meta(
        thumb_obj.get("source", ""), thumb_obj.get("width", 0), thumb_obj.get("height", 0)
    ):
        credit = _fetch_image_credit_from_filename(lang, page_image_name)
        if credit:
            return credit
        return {"url": thumb_obj["source"], "artist": "", "license": "", "file_title": page_image_name}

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
            clean_name = t.split(":", 1)[-1]
            credit = _fetch_image_credit_from_filename(lang, f"File:{clean_name}")
            if credit:
                return credit
            time.sleep(0.5)
    except Exception as e:
        print(f"[WARN] 記事内画像探索エラー ({lang}:{title}): {e}")

    return None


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
        print(f"[WARN] Wikipedia詳細取得失敗 ({lang}:{title}): {e}")
    return None


def verify_and_enrich_candidate(cand: dict, used_urls: set, used_qids: set) -> dict | None:
    lang = cand["lang"]
    title = cand["wiki_title"]

    article = _fetch_wiki_article(lang, title)
    time.sleep(0.7)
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
        time.sleep(0.7)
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
    print(f"[WARN] 候補不足のためWikipediaランダムAPIから安全網補完を実行（必要数: {needed}）")
    results = []
    local_urls = set(used_urls)
    for _ in range(10):
        if len(results) >= needed:
            break
        hit = _fetch_true_random_wiki(random.choice(["ja", "en"]), local_urls, relaxed=True)
        if not hit:
            continue
        local_urls.add(hit["url"])
        cand = {
            "candidate_id": 90 + len(results),
            "discovery_mode": "fallback",
            "lang": hit["lang"],
            "wiki_title": hit["wiki_title"],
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
    return results


def select_and_verify_three(
    candidates: list[dict],
    used_urls: set,
    used_qids: set,
    recent_categories: list[str]
) -> list[dict]:
    """上位2題＋Python乱数1題を選定し、確定予定3題のみ詳細調査（不適格時は残り候補から代替補充）"""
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
        verified.extend(_fallback_random_wiki_candidates(local_urls, local_qids, 3 - len(verified), used_cats))

    if len(verified) < 3:
        raise RuntimeError(f"詳細調査を通過した候補が3件未満でした（確定: {len(verified)}件）。")

    for i, v in enumerate(verified, 1):
        print(
            f"[INFO] 確定{i} ({v['selection_slot']}): [{v['effective_lang']}] {v['effective_title']} "
            f"| {v['category']} | 地域={v['region']} | 実話={v['is_true_story']} | 得点={v['total_score']} | QID={v.get('qid','')}"
        )
    return verified
