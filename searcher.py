import os
import random
import re
import sys
import time
import unicodedata
from urllib.parse import unquote, urlsplit

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

HEADERS = {
    "User-Agent": "TriviaMorningBot/7.5 (https://github.com/Yokk72/trivia-bot; bot)"
}
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
RETRYABLE_GEMINI_ERRORS = (
    "429", "500", "502", "503", "504",
    "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"
)

# 1回の実行プロセス内で日次上限(RPD)に達したモデルを記録し、searcher.py / writer.py 間で共有スキップする
EXHAUSTED_DAILY_MODELS: set[str] = set()

CATEGORIES = [
    "動物・昆虫", "植物・菌類", "地理・地名", "歴史・考古学", "言語・文字",
    "食べ物・飲み物", "科学・化学", "宇宙・天文", "発明・技術", "日用品・生活用品",
    "文化・風習", "遊び・スポーツ", "芸術・娯楽", "数学・数字・単位", "奇妙な事物・珍現象"
]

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

NON_FREE_LICENSE_KEYWORDS = (
    "fair use", "fairuse", "non-free", "nonfree",
    "all rights reserved", "copyrighted free use is not", "restrictive"
)

BORING_TITLE_KEYWORDS = (
    "一覧", "曖昧さ回避", "list of ", "(disambiguation)", "駅", "市町村",
    "の行政区画", "の町丁", "中学校", "高等学校", "小学校", "の選手一覧",
    "district", "municipality", "railway station", "county,"
)

_NON_FREE_SENTINEL = "__NON_FREE__"


# ==========================================
# クォータ判定ヘルパー（writer.py からも共有利用）
# ==========================================
def is_daily_quota_error(err_str: str) -> bool:
    """日次リクエスト上限（RPD）到達エラーかを判定"""
    low = (err_str or "").lower()
    if "429" not in low and "resource_exhausted" not in low:
        return False
    return (
        "requestsperday" in low
        or "per day limit" in low
        or "perdayperproject" in low
    )


def is_minute_quota_error(err_str: str) -> bool:
    """分次リクエスト上限（RPM）到達エラーかを判定"""
    low = (err_str or "").lower()
    if "429" not in low and "resource_exhausted" not in low:
        return False
    return (
        "requestsperminute" in low
        or "per minute limit" in low
        or "perminuteperproject" in low
    )


def extract_retry_delay_seconds(err_str: str, default_sec: float = 18.0, max_sec: float = 35.0) -> float:
    """エラーメッセージ中の retryDelay（例: '27s'）を抽出して安全な待機秒数を返す"""
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", err_str or "")
    if not m:
        m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_str or "", re.IGNORECASE)
    if m:
        try:
            return min(max_sec, max(4.0, float(m.group(1)) + 1.0))
        except Exception:
            pass
    return default_sec


# ==========================================
# 重複防止用の正規化ユーティリティ（main.py と共有）
# ==========================================
def normalize_wiki_url(url: str) -> str:
    """Wikipedia URL の表記揺れ（%27 ⇔ '、モバイル版、大文字小文字、末尾スラッシュ）を統一"""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        host = parts.netloc.lower().replace(".m.wikipedia.org", ".wikipedia.org")
        path = unquote(parts.path).replace(" ", "_").rstrip("/")
        if not host:
            return raw.lower().rstrip("/")
        return f"https://{host}{path.lower()}"
    except Exception:
        return unquote(raw).strip().lower().rstrip("/")


def extract_wiki_title_from_url(url: str) -> str:
    """Wikipedia URL から記事名（デコード済み）を復元"""
    raw = (url or "").strip()
    if "/wiki/" not in raw:
        return ""
    tail = raw.split("/wiki/", 1)[1].split("#", 1)[0].split("?", 1)[0]
    return unquote(tail).replace("_", " ").strip()


def normalize_title_key(title: str) -> str:
    """記事名・見出しの重複照合用キー（NFKC正規化＋空白・アンダースコア除去＋小文字化）"""
    if not title:
        return ""
    s = unicodedata.normalize("NFKC", title).strip().lower()
    return re.sub(r"[\s_\u3000]+", "", s)


def _is_mechanically_used(
    url: str,
    qid: str,
    title: str,
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
) -> str | None:
    norm_u = normalize_wiki_url(url)
    if norm_u and norm_u in used_urls:
        return "既出URL一致"
    q_up = (qid or "").strip().upper()
    if q_up and q_up in used_qids:
        return f"既出Q-ID一致({q_up})"
    t_key = normalize_title_key(title)
    if t_key and t_key in used_wiki_keys:
        return "既出記事名一致"
    return None


def _register_used_item(
    item: dict,
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    past_topic_records: list[str],
):
    for u in (item.get("effective_url"), item.get("secondary_url"), item.get("url")):
        nu = normalize_wiki_url(u or "")
        if nu:
            used_urls.add(nu)
    q = (item.get("qid") or "").strip().upper()
    if q:
        used_qids.add(q)
    for t in (item.get("effective_title"), item.get("secondary_title"), item.get("wiki_title")):
        tk = normalize_title_key(t or "")
        if tk:
            used_wiki_keys.add(tk)
    main_t = item.get("effective_title") or item.get("wiki_title") or ""
    sec_t = item.get("secondary_title") or ""
    label = f"{main_t}（{sec_t}）" if (main_t and sec_t and sec_t != main_t) else main_t
    if label and label not in past_topic_records:
        past_topic_records.append(label)


# ==========================================
# Pydantic スキーマ定義
# ==========================================
class SearchTarget(BaseModel):
    lang: str = Field(description="Wikipedia言語コード（en中心に fr/de/es と ja）")
    suggested_title: str = Field(description="該当言語版Wikipediaに実在する正確な記事名")
    search_query: str = Field(description="記事名で直接ヒットしない場合のWikipedia検索用キーワード（2〜4語）")


class SearchPlan(BaseModel):
    targets: list[SearchTarget] = Field(min_length=10, max_length=14)


class CandidateScore(BaseModel):
    candidate_id: int
    category: str = Field(description="指定15カテゴリのいずれか1つ")
    region: str = Field(description="主な舞台地域")
    era: str = Field(description="主な時代")
    is_true_story: bool = Field(description="確認できる実話・珍事件・具体的な出来事や逸話が中心か")
    is_plain_geo_or_bio: bool = Field(
        description="単なる市町村・行政区・施設・駅の紹介、または特筆すべき珍事件のない普通の人物伝なら true"
    )
    is_plain_fiction_synopsis: bool = Field(
        description=(
            "小説・映画・ドラマ・漫画・ゲーム等の単なるあらすじ紹介・設定や世界観の紹介記事なら true。"
            "フィクション関連でも『実在の奇妙な制作裏話・騒動・珍記録』が記事の主軸であれば false"
        )
    )
    has_clear_trivia_hook: bool = Field(
        description="読者が『へぇ〜』と驚く明確な意外性・由来・オチがある雑学なら true。単なる概要紹介だけなら false"
    )
    is_duplicate_of_past: bool = Field(
        description=(
            "提示された『過去の配信済み題材一覧』の中に、同じ事件・同じ人物・同じモノ・別記事でも実質的に話題がかぶる題材"
            "（例：『ダンシングマニア』既出時の『1518年の踊りの流行病』、言語違いの同一事件など）が既にあれば必ず true"
        )
    )
    duplicate_note: str = Field(default="", description="is_duplicate_of_past が true の場合、どの既出題材とかぶるかを簡潔に記述")
    surprise_10: float = Field(ge=0, le=10)
    fun_10: float = Field(ge=0, le=10)
    rarity_10: float = Field(ge=0, le=10)
    depth_10: float = Field(ge=0, le=10, description="400字以上の長文記事にできる背景・経緯の充実度（短い豆知識は2〜5点）")
    image_search_queries: list[str] = Field(
        min_length=1, max_length=2,
        description="Wikipedia記事に画像がない場合にCommons/Openverseで主題そのものの実写真を探す具体的な英語固有名詞1〜2個"
    )


class ScoringPool(BaseModel):
    scores: list[CandidateScore]


class ScheduledDupItem(BaseModel):
    candidate_id: int
    is_duplicate: bool = Field(
        description="過去の配信済み題材一覧の中に、同じ事件・同じ対象物・実質的に同じ話題の既出記事があれば true"
    )
    reason: str = Field(default="", description="重複と判定した場合、どの既出題材とかぶるか15〜35文字で記述")


class ScheduledDupCheck(BaseModel):
    results: list[ScheduledDupItem]


class RelatedImageChoice(BaseModel):
    chosen_index: int = Field(
        ge=0, le=3,
        description="記事の主題そのものを直接写した関連実画像があればその番号(1〜3)。雰囲気だけのイメージ写真や無関係な写真しかなければ必ず 0"
    )
    reason: str = Field(description="判定理由を15〜30文字で簡潔に記述")


class WikiImageStrengthItem(BaseModel):
    article_index: int = Field(description="対象記事の [ID:n] の番号")
    is_weak_generic_place: bool = Field(
        description=(
            "記事の核心は珍事件・珍現象・物体・行動なのに、写真が『普段の建物・街並み・看板・風景だけ』で"
            "出来事や主題そのものが写っていない弱い写真なら true。"
            "発案者や当事者の肖像写真、当時の記録画・資料、祭りや事件の瞬間、対象物そのものの写真、公式ロゴなら必ず false"
        )
    )
    better_search_queries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="is_weak_generic_place が true の場合のみ、出来事や主題そのものの実写真をCommons/Openverseで探す具体的な英語検索語1〜2個"
    )
    reason: str = Field(description="判定理由を15〜30文字で簡潔に記述")


class WikiImageStrengthBatch(BaseModel):
    items: list[WikiImageStrengthItem]


class ParentContextItem(BaseModel):
    article_index: int = Field(description="対象記事の [ID:n] の番号")
    needs_parent_context: bool = Field(
        description=(
            "この記事が『〇〇暴動』『〇〇事件』『〇〇騒動』などの派生記事で、中心となる対象物・制度・現象（例：キャベツ畑人形）の正体が"
            "本文冒頭で十分に説明されておらず、初見の読者が『そもそもそれは何なのか』分からない場合は true。本文内で十分に説明されていれば false"
        )
    )
    parent_lang: str = Field(default="ja", description="親記事を探すWikipedia言語コード（ja または en）")
    parent_title: str = Field(default="", description="親記事の正確なWikipedia記事名（例：キャベツ畑人形 / Cabbage Patch Kids）")
    parent_en_query: str = Field(default="", description="親対象そのものの実写真をCommons/Openverseで探す英語固有名詞（例：Cabbage Patch Kids doll）")
    subject_focus_ja: str = Field(default="", description="記事本文やイラストの中心に据えるべき対象の日本語名（例：キャベツ畑人形）")


class ParentContextBatchPlan(BaseModel):
    items: list[ParentContextItem]


# ==========================================
# 共通リトライヘルパー（60秒タイムアウト・日次上限自動スキップ・503粘り待機）
# ==========================================
def _make_client(timeout_ms: int = 60_000):
    api_key = os.environ["GEMINI_API_KEY"]
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    except Exception:
        return genai.Client(api_key=api_key)


def _call_gemini_structured(contents, schema, temperature: float = 0.4, timeout_ms: int = 60_000):
    client = _make_client(timeout_ms=timeout_ms)
    last_err = None
    backoff_seconds = [6, 15]

    for round_idx in range(2):
        active_models = [m for m in MODELS_TO_TRY if m not in EXHAUSTED_DAILY_MODELS]
        if not active_models:
            raise RuntimeError(f"利用可能な全Geminiモデルが日次上限(RPD)に到達しています: {sorted(EXHAUSTED_DAILY_MODELS)}")

        for model_name in active_models:
            if model_name in EXHAUSTED_DAILY_MODELS:
                continue
            for attempt, wait_sec in enumerate(backoff_seconds, start=1):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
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

                    if is_daily_quota_error(err_str):
                        EXHAUSTED_DAILY_MODELS.add(model_name)
                        print(f"[INFO] {model_name} は日次上限(RPD)のため今回実行中は自動スキップします。", flush=True)
                        break

                    if "504" in err_str or "DEADLINE_EXCEEDED" in err_str:
                        break

                    if is_minute_quota_error(err_str):
                        remaining_other = [m for m in active_models if m != model_name and m not in EXHAUSTED_DAILY_MODELS]
                        if remaining_other and attempt == 1:
                            print(f"[INFO] {model_name} が分次上限(RPM)のため別モデルへ一時切替します...", flush=True)
                            break
                        if attempt < len(backoff_seconds):
                            sleep_for = extract_retry_delay_seconds(err_str, default_sec=18.0)
                            print(f"[INFO] 分次上限(RPM)のため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                            time.sleep(sleep_for)
                            continue
                        break

                    if any(code in err_str for code in RETRYABLE_GEMINI_ERRORS) and attempt < len(backoff_seconds):
                        sleep_for = wait_sec + random.uniform(0.5, 2.0)
                        print(f"[INFO] 一時混雑/エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                        time.sleep(sleep_for)
                        continue
                    break

        remaining_after_round = [m for m in MODELS_TO_TRY if m not in EXHAUSTED_DAILY_MODELS]
        if round_idx == 0 and remaining_after_round:
            print("[INFO] 全稼働モデルで一時失敗したため、25秒待機して2周目の再試行を実行します...", flush=True)
            time.sleep(25)
        elif not remaining_after_round:
            break

    raise RuntimeError(f"Gemini API構造化生成に失敗しました: {last_err}")


def _wiki_get_json(url: str, params: dict, timeout: int = 12) -> dict | None:
    for attempt, wait_sec in enumerate((2.0, 5.0), start=1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                print(f"[WARN] Wikimedia API {resp.status_code} (試行{attempt}) -> {wait_sec}秒待機", flush=True)
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < 2:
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


def _is_non_free_license(license_str: str, non_free_flag: str = "") -> bool:
    if (non_free_flag or "").strip().lower() == "true":
        return True
    low = (license_str or "").lower()
    return any(ng in low for ng in NON_FREE_LICENSE_KEYWORDS)


# ==========================================
# Step 1: 候補抽出・冒頭確認（Q-ID／正規化URL重複除外＋外国語版限定の実測付き）
# ==========================================
def _fetch_wiki_intro(lang: str, title: str) -> dict | None:
    params = {
        "action": "query", "format": "json", "titles": title,
        "prop": "extracts|info|pageprops" if lang == "ja" else "extracts|info|langlinks|pageprops",
        "explaintext": 1, "exintro": 1, "exchars": 650, "inprop": "url",
        "ppprop": "wikibase_item", "redirects": 1,
    }
    if lang != "ja":
        params["lllang"] = "ja"

    data = _wiki_get_json(f"https://{lang}.wikipedia.org/w/api.php", params, timeout=10)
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
        has_ja = True if lang == "ja" else bool(p.get("langlinks"))
        qid = (p.get("pageprops", {}).get("wikibase_item") or "").strip().upper()
        return {"lang": lang, "wiki_title": t, "url": u, "extract": extract, "has_ja_wiki": has_ja, "qid": qid}
    return None


def _search_wiki_and_get_intro(
    lang: str,
    suggested_title: str,
    query: str,
    seen_urls: set[str],
    seen_qids: set[str],
    seen_wiki_keys: set[str],
) -> dict | None:
    min_len = 80 if lang == "ja" else 130
    if suggested_title:
        hit = _fetch_wiki_intro(lang, suggested_title)
        time.sleep(0.35)
        if hit and len(hit["extract"]) >= min_len:
            if not _is_mechanically_used(hit["url"], hit.get("qid", ""), hit["wiki_title"], seen_urls, seen_qids, seen_wiki_keys):
                return hit
    if query:
        data = _wiki_get_json(
            f"https://{lang}.wikipedia.org/w/api.php",
            {"action": "query", "format": "json", "list": "search", "srsearch": query, "srnamespace": 0, "srlimit": 3},
            timeout=10,
        )
        time.sleep(0.35)
        if data:
            for item in data.get("query", {}).get("search", []):
                if _is_boring_title(item["title"]):
                    continue
                hit = _fetch_wiki_intro(lang, item["title"])
                time.sleep(0.35)
                if hit and len(hit["extract"]) >= min_len:
                    if not _is_mechanically_used(hit["url"], hit.get("qid", ""), hit["wiki_title"], seen_urls, seen_qids, seen_wiki_keys):
                        return hit
    return None


def _looks_like_plain_geo_bio_or_fiction(extract: str) -> bool:
    head = extract[:180].lower()
    ng_patterns = (
        "にある市", "にある町", "にある村", "の行政区", "に位置する", "の駅である",
        "is a village in", "is a town in", "is a city in", "is a municipality in",
        "is a commune in", "is a district in", "is a railway station",
        "was a politician", "is a footballer", "was an american politician",
        "日本の政治家", "日本の実業家", "日本のサッカー選手", "日本の野球選手",
        "is a novel by", "is a fantasy novel", "is a science fiction novel",
        "is a television series", "is an american film", "is a video game developed",
        "の小説である", "のテレビドラマ", "の漫画作品", "によるライトノベル",
    )
    return any(p in head for p in ng_patterns)


def _fetch_true_random_wiki(
    lang: str,
    seen_urls: set[str],
    seen_qids: set[str],
    seen_wiki_keys: set[str],
    relaxed: bool = False,
) -> dict | None:
    min_len = (100 if relaxed else 200) if lang == "ja" else (160 if relaxed else 320)
    for _ in range(4):
        params = {
            "action": "query", "format": "json", "generator": "random",
            "grnnamespace": 0, "grnlimit": 20,
            "prop": "extracts|info|pageprops" if lang == "ja" else "extracts|info|langlinks|pageprops",
            "explaintext": 1, "exintro": 1, "exchars": 650, "inprop": "url",
            "ppprop": "wikibase_item",
        }
        if lang != "ja":
            params["lllang"] = "ja"
        data = _wiki_get_json(f"https://{lang}.wikipedia.org/w/api.php", params, timeout=10)
        time.sleep(0.4)
        if data:
            valid = []
            for _, p in data.get("query", {}).get("pages", {}).items():
                t, u, ex = p.get("title", ""), p.get("fullurl", ""), (p.get("extract") or "").strip()
                qid = (p.get("pageprops", {}).get("wikibase_item") or "").strip().upper()
                if not t or not u or len(ex) < min_len:
                    continue
                if _is_mechanically_used(u, qid, t, seen_urls, seen_qids, seen_wiki_keys):
                    continue
                if _is_boring_title(t) or _looks_like_plain_geo_bio_or_fiction(ex):
                    continue
                if "曖昧さ回避" in ex or "may refer to:" in ex.lower():
                    continue
                has_ja = True if lang == "ja" else bool(p.get("langlinks"))
                valid.append({"lang": lang, "wiki_title": t, "url": u, "extract": ex, "has_ja_wiki": has_ja, "qid": qid})
            if valid:
                foreign_only = [v for v in valid if not v["has_ja_wiki"]]
                return random.choice(foreign_only or valid)
    return None


def _build_fallback_scores(raw_candidates: list[dict], recent_categories: list[str]) -> list[dict]:
    """案A：採点APIが503/504で一時全滅した場合の安全フォールバック簡易スコアリング"""
    preferred_cats = [c for c in CATEGORIES if c not in recent_categories[-6:]] or list(CATEGORIES)
    evaluated = []
    for idx, c in enumerate(raw_candidates):
        ex = c.get("extract", "")
        is_foreign_only = not c.get("has_ja_wiki", True)
        is_plain = _looks_like_plain_geo_bio_or_fiction(ex)
        depth = 7.0 if len(ex) >= 320 else 4.5
        base = 72.0 if c.get("discovery_mode") == "normal" else 62.0
        bonus = 8.0 if (is_foreign_only and not is_plain and depth >= 5.0) else 0.0
        item = dict(c)
        item.update({
            "category": preferred_cats[idx % len(preferred_cats)],
            "region": "不明",
            "era": "不明",
            "is_true_story": True,
            "is_plain_geo_or_bio": is_plain,
            "is_plain_fiction_synopsis": False,
            "has_clear_trivia_hook": not is_plain,
            "is_duplicate_of_past": False,
            "is_foreign_only": is_foreign_only,
            "surprise_10": 7.0,
            "fun_10": 7.0,
            "depth_10": depth,
            "image_search_queries": [c["wiki_title"]],
            "total_score": round(base + bonus, 2),
        })
        evaluated.append(item)
    filtered = [x for x in evaluated if not x["is_plain_geo_or_bio"]]
    return filtered or evaluated


def discover_and_score_candidates(
    past_topic_records: list[str],
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    recent_categories: list[str],
    target_count: int = 9,
) -> list[dict]:
    recent_cat_str = "、".join(recent_categories[-9:]) if recent_categories else "なし"
    # 504対策の軽量化：AIへ渡す既出リストは直近60件に圧縮（URL/Q-ID/記事名の機械ブロックは全件対象）
    past_for_plan = " / ".join(past_topic_records[-60:]) if past_topic_records else "なし"
    past_for_score = "\n".join(f"- {t}" for t in past_topic_records[-60:]) if past_topic_records else "なし（初回）"

    picked_angles = random.sample(DISCOVERY_ANGLES, 4)
    if DISCOVERY_ANGLES[0] not in picked_angles and random.random() < 0.6:
        picked_angles[0] = DISCOVERY_ANGLES[0]

    plan_prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の凄腕リサーチャーです。\n"
        "読んだ人が思わず誰かに話したくなる、最高に面白くて珍しいWikipedia記事を**12件**ピックアップしてください。\n\n"
        "【言語配分（超重要）】\n"
        "- **外国語版 7〜8件**（英語版 `en` を中心に、フランス語 `fr`・ドイツ語 `de`・スペイン語 `es` も可）：\n"
        "  うち **5件以上は『日本語版Wikipediaにはまだ記事がない（未立項の）珍しい海外の実話・珍事件・奇習・珍発明・裏文化』** を積極的に狙うこと。\n"
        "- **日本語版 4〜5件**：日本国内や日本語版に充実した記事がある面白い実話・豆知識。\n\n"
        "【本日の重点切り口（これらをバランスよく混ぜること）】\n"
        + "\n".join(f"- {ang}" for ang in picked_angles) + "\n\n"
        "【内訳と方針】\n"
        "- 9〜10件：本編3記事向け。ネットの定番奇譚リストの使い回しに偏らず、マイナーな裏文化・珍技術・日用品の歴史・奇妙な制度や商売・実話を掘り起こすこと。\n"
        "- 2〜3件：ちょこっと雑学向け。**必ず『へぇ〜』と驚く明確な由来・仕組み・意外なオチがある豆知識**（110〜150字で語れるもの）。\n"
        "- Wikipedia本文に「〜とも言われている」「〜という説がある」等の面白い仮説・伝承がある題材も歓迎する。\n"
        "- **絶対に避ける題材**：単なる市町村・行政区・駅・商業施設の紹介、珍事件のない一般的な人物伝、**単なる小説・映画・ドラマ・ゲームのあらすじや世界観紹介**（フィクション関連は実在の奇妙な制作裏話・騒動・珍記録がある記事のみ可）。\n"
        "- **【既出・類似テーマ厳禁】** 以下の既出題材と同じ記事はもちろん、**言語違い・別記事名であっても同じ事件・人物・モノ・実質的に話題がかぶる題材は絶対に提案しないこと**。\n"
        f"- 既出題材一覧（直近60件）：{past_for_plan}\n"
        f"- 直近の配信カテゴリ：{recent_cat_str}\n"
    )

    print(f"[INFO] 候補探索を開始します（目標プール数: {target_count}件）...", flush=True)
    plan_targets: list[SearchTarget] = []
    try:
        plan = _call_gemini_structured(plan_prompt, SearchPlan, temperature=0.88, timeout_ms=60_000)
        plan_targets = list(plan.targets)
    except Exception as e:
        print(f"[WARN] 候補立案APIが一時失敗したため、Wikipediaランダム取得でフォールバック続行します: {e}", flush=True)

    normal_candidates = []
    seen_urls = set(used_urls)
    seen_qids = set(used_qids)
    seen_wiki_keys = set(used_wiki_keys)

    def _mark_seen_intro(hit_obj: dict):
        nu = normalize_wiki_url(hit_obj.get("url", ""))
        if nu:
            seen_urls.add(nu)
        q = (hit_obj.get("qid") or "").strip().upper()
        if q:
            seen_qids.add(q)
        tk = normalize_title_key(hit_obj.get("wiki_title", ""))
        if tk:
            seen_wiki_keys.add(tk)

    for tgt in plan_targets:
        if len(normal_candidates) >= max(5, target_count - 2):
            break
        lang = tgt.lang.lower().strip()
        if lang not in ("ja", "en", "fr", "de", "es", "it"):
            lang = "en"
        hit = _search_wiki_and_get_intro(
            lang, tgt.suggested_title.strip(), tgt.search_query.strip(), seen_urls, seen_qids, seen_wiki_keys
        )
        if hit:
            _mark_seen_intro(hit)
            hit["discovery_mode"] = "normal"
            normal_candidates.append(hit)

    random_candidates = []
    random_specs = [("random", "en", False), ("random_relaxed", random.choice(["ja", "en"]), True)]
    if not normal_candidates:
        # 立案API全滅時のみランダム取得枠を拡張
        random_specs.extend([
            ("random", "ja", False),
            ("random", "en", True),
            ("random_relaxed", "en", True),
            ("random_relaxed", "ja", True),
        ])
    for mode, r_lang, relaxed in random_specs:
        if len(normal_candidates) + len(random_candidates) >= target_count:
            break
        hit = _fetch_true_random_wiki(r_lang, seen_urls, seen_qids, seen_wiki_keys, relaxed=relaxed)
        if hit:
            _mark_seen_intro(hit)
            hit["discovery_mode"] = mode
            random_candidates.append(hit)

    raw_candidates = (normal_candidates + random_candidates)[:target_count]
    foreign_only_cnt = sum(1 for c in raw_candidates if not c.get("has_ja_wiki", True))
    print(
        f"[INFO] 実在確認済み候補: 通常 {len(normal_candidates)}件 + ランダム {len(random_candidates)}件 "
        f"= 計 {len(raw_candidates)}件（うち日本語版なし・外国語版限定: {foreign_only_cnt}件）",
        flush=True,
    )
    if not raw_candidates:
        return []

    for idx, c in enumerate(raw_candidates, 1):
        c["candidate_id"] = idx

    cand_lines = []
    for c in raw_candidates:
        ja_tag = "日本語版あり" if c.get("has_ja_wiki", True) else "日本語版なし・外国語版限定★"
        cand_lines.append(
            f"[ID:{c['candidate_id']}] ({c['lang']} / {c['discovery_mode']} / {ja_tag}) {c['wiki_title']}\n"
            f"冒頭要約: {c['extract'][:240]}"
        )

    score_prompt = (
        "以下のWikipedia実在記事候補について、重複審査と4項目採点（各0〜10点）を行い、属性と関連実写真の英語検索語を返してください。\n"
        "・is_duplicate_of_past: 下の『過去の配信済み題材一覧』の中に、同じ事件・同じ人物・同じ対象物・別記事名でも実質的に内容がかぶる題材（例：『ダンシングマニア』既出時の『1518年の踊りの流行病』等）が既にあれば必ず true\n"
        "・surprise_10 (35%): 意外性・奇妙さ・驚き\n"
        "・fun_10 (25%): エピソード・豆知識そのものの面白さ\n"
        "・rarity_10 (20%): 珍しさ・知名度の低さ（『日本語版なし・外国語版限定★』やマイナーな裏文化・珍技術は特に高評価）\n"
        "・depth_10 (20%): 400字以上の長文にできる背景・経緯の充実度（短い豆知識は2〜5点、単なる地名・普通の経歴は0〜2点）\n"
        "・is_plain_geo_or_bio: 単なる市町村・施設・駅、普通の人物伝なら true\n"
        "・is_plain_fiction_synopsis: 小説・映画・ドラマ・漫画・ゲームの単なるあらすじや世界観紹介なら true（実在の奇妙な制作裏話・騒動・珍記録が中心なら false）\n"
        "・has_clear_trivia_hook: 読者が『へぇ〜』と納得する具体的な意外性・オチ・由来があるなら true。ただの概要紹介なら false\n"
        "・image_search_queries: Wikipedia記事に画像がない場合にCommons/Openverseで主題そのものの実写真を探す具体的な英語固有名詞1〜2個\n"
        "・カテゴリ（15種から選択）: " + " / ".join(CATEGORIES) + "\n\n"
        f"【過去の配信済み題材一覧（重複・類似テーマ厳禁・直近60件）】\n{past_for_score}\n\n"
        "【審査対象の候補一覧】\n"
        + "\n\n".join(cand_lines)
    )
    time.sleep(1.0)
    try:
        scoring = _call_gemini_structured(score_prompt, ScoringPool, temperature=0.2, timeout_ms=60_000)
    except Exception as e:
        print(f"[WARN] 候補採点APIが一時失敗したため、簡易スコアリングでフォールバック続行します: {e}", flush=True)
        return _build_fallback_scores(raw_candidates, recent_categories)

    score_map = {s.candidate_id: s for s in scoring.scores}

    evaluated = []
    for c in raw_candidates:
        s = score_map.get(c["candidate_id"])
        if not s:
            continue
        if s.is_duplicate_of_past:
            print(
                f"[INFO] 候補除外(AI類似テーマ重複): [{c['lang']}] {c['wiki_title']} -> {s.duplicate_note}",
                flush=True,
            )
            continue

        is_foreign_only = not c.get("has_ja_wiki", True)
        is_usable = (not s.is_plain_geo_or_bio) and (not s.is_plain_fiction_synopsis) and s.has_clear_trivia_hook
        foreign_bonus = 8.0 if (is_foreign_only and is_usable and s.depth_10 >= 5.0) else 0.0
        total_100 = round(
            s.surprise_10 * 3.5 + s.fun_10 * 2.5 + s.rarity_10 * 2.0 + s.depth_10 * 2.0 + foreign_bonus, 2
        )
        item = dict(c)
        item.update({
            "category": s.category if s.category in CATEGORIES else "奇妙な事物・珍現象",
            "region": s.region.strip() or "不明",
            "era": s.era.strip() or "不明",
            "is_true_story": s.is_true_story,
            "is_plain_geo_or_bio": s.is_plain_geo_or_bio,
            "is_plain_fiction_synopsis": s.is_plain_fiction_synopsis,
            "has_clear_trivia_hook": s.has_clear_trivia_hook,
            "is_duplicate_of_past": False,
            "is_foreign_only": is_foreign_only,
            "surprise_10": s.surprise_10,
            "fun_10": s.fun_10,
            "depth_10": s.depth_10,
            "image_search_queries": s.image_search_queries,
            "total_score": total_100,
        })
        evaluated.append(item)

    strict_filtered = [
        x for x in evaluated
        if not x["is_plain_geo_or_bio"] and not x["is_plain_fiction_synopsis"] and x["has_clear_trivia_hook"]
    ]
    if len(strict_filtered) >= 4:
        return strict_filtered
    relaxed_filtered = [x for x in evaluated if not x["is_plain_geo_or_bio"] and not x["is_plain_fiction_synopsis"]]
    return relaxed_filtered if relaxed_filtered else evaluated


def _filter_semantic_duplicate_scheduled(
    tentative_scheduled: list[dict],
    past_topic_records: list[str],
) -> tuple[list[dict], list[dict]]:
    if not tentative_scheduled or not past_topic_records:
        return tentative_scheduled, []

    past_lines = "\n".join(f"- {t}" for t in past_topic_records[-60:])
    sched_lines = [
        f"[ID:{item['candidate_id']}] [{item['effective_lang']}] {item['effective_title']}\n冒頭: {item['full_text'][:220]}"
        for item in tentative_scheduled
    ]
    prompt = (
        "以下の『本日の予約候補』それぞれについて、『過去の配信済み題材一覧』と重複していないか厳格に判定してください。\n"
        "【判定ルール】\n"
        "- 同じ事件・同じ人物・同じモノ・別記事でも実質的に同じ雑学テーマ（例：『百万の風船が招いた惨劇』既出時の『Balloonfest '86』、『ダンシングマニア』既出時の『1518年の踊りの流行病』）であれば必ず `is_duplicate = true`。\n"
        "- まったく別の話題であれば `is_duplicate = false`。\n\n"
        f"【過去の配信済み題材一覧（直近60件）】\n{past_lines}\n\n"
        "【本日の予約候補】\n" + "\n\n".join(sched_lines)
    )

    try:
        res = _call_gemini_structured(prompt, ScheduledDupCheck, temperature=0.1, timeout_ms=45_000)
        dup_map = {r.candidate_id: r for r in res.results}
    except Exception as e:
        print(f"[WARN] 予約記事の類似重複チェックをスキップ（機械一致チェックは適用済み）: {e}", flush=True)
        return tentative_scheduled, []

    kept, skipped = [], []
    for item in tentative_scheduled:
        verdict = dup_map.get(item["candidate_id"])
        if verdict and verdict.is_duplicate:
            print(
                f"[INFO] 予約記事を自動重複スキップ(類似テーマ): [{item['effective_lang']}] {item['effective_title']} -> {verdict.reason}",
                flush=True,
            )
            skipped.append(item)
        else:
            kept.append(item)
    return kept, skipped


# ==========================================
# 画像探索（Fair use自動除外・日⇔英補完・バッチ親記事補足・バッチ案B・視覚検閲）
# ==========================================
def _is_valid_image_meta(url: str, width: int, height: int) -> bool:
    if not url or any(bad in url.lower() for bad in BAD_IMAGE_KEYWORDS):
        return False
    if width and height:
        if width < 200 or height < 140 or (width / height) < 0.35 or (width / height) > 3.2:
            return False
    return True


def _download_image_bytes(url: str) -> tuple[bytes, str] | None:
    if not url:
        return None
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200 and len(r.content) < 3_500_000:
            mime = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
            if mime.startswith("image/"):
                return r.content, mime
    except Exception:
        pass
    return None


def _fetch_image_credit_from_filename(lang: str, file_title: str) -> dict | str | None:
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
        time.sleep(0.25)
        if not data:
            continue
        for pid, page in data.get("query", {}).get("pages", {}).items():
            if str(pid) == "-1":
                continue
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            meta = info.get("extmetadata", {})
            lic_short = _clean_html_text(meta.get("LicenseShortName", {}).get("value", ""))
            lic_usage = _clean_html_text(meta.get("UsageTerms", {}).get("value", ""))
            non_free_val = (meta.get("NonFree", {}).get("value") or "")
            if _is_non_free_license(f"{lic_short} {lic_usage}", non_free_val):
                print(f"[INFO] 非フリー(Fair use)画像を除外: {clean_file} ({lic_short or 'NonFree'})", flush=True)
                return _NON_FREE_SENTINEL

            thumb_url = info.get("thumburl") or info.get("url", "")
            w = info.get("thumbwidth") or info.get("width", 0)
            h = info.get("thumbheight") or info.get("height", 0)
            if not _is_valid_image_meta(thumb_url, w, h):
                return None
            return {
                "url": thumb_url, "width": w or 800, "height": h or 600,
                "artist": _clean_html_text(meta.get("Artist", {}).get("value", "")),
                "license": lic_short,
                "description": _clean_html_text(meta.get("ImageDescription", {}).get("value", "")),
                "file_title": file_title, "source_site": "Wikimedia Commons",
                "image_source_kind": "wiki", "is_external": False,
            }
    return None


def _find_wiki_article_image(lang: str, title: str, page_obj: dict) -> dict | None:
    page_image_name = page_obj.get("pageimage")
    thumb_obj = page_obj.get("thumbnail", {})
    if page_image_name and _is_valid_image_meta(thumb_obj.get("source", ""), thumb_obj.get("width", 0), thumb_obj.get("height", 0)):
        credit = _fetch_image_credit_from_filename(lang, page_image_name)
        if isinstance(credit, dict):
            return credit

    data = _wiki_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {"action": "query", "format": "json", "titles": title, "prop": "images", "imlimit": 40},
        timeout=10,
    )
    time.sleep(0.25)
    if data:
        filtered_titles = []
        for _, p in data.get("query", {}).get("pages", {}).items():
            for im in p.get("images", []):
                t = im.get("title", "")
                if t and not any(bad in t.lower() for bad in BAD_IMAGE_KEYWORDS):
                    filtered_titles.append(t)
        for t in filtered_titles[:6]:
            credit = _fetch_image_credit_from_filename(lang, f"File:{t.split(':', 1)[-1]}")
            if isinstance(credit, dict):
                return credit
    return None


def _collect_related_image_candidates(
    queries: list[str],
    max_total: int = 3,
    exclude_urls: set[str] | None = None,
) -> list[dict]:
    candidates: list[dict] = []
    seen_urls: set[str] = set(exclude_urls or ())

    for q in queries[:2]:
        if len(candidates) >= max_total or not q:
            break
        data = _wiki_get_json(
            "https://commons.wikimedia.org/w/api.php",
            {
                "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
                "gsrsearch": q, "gsrlimit": 6, "prop": "imageinfo",
                "iiprop": "url|size|extmetadata", "iiurlwidth": 900,
            },
            timeout=10,
        )
        time.sleep(0.3)
        if not data:
            continue
        for _, page in data.get("query", {}).get("pages", {}).items():
            if len(candidates) >= max_total:
                break
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            meta = info.get("extmetadata", {})
            lic_short = _clean_html_text(meta.get("LicenseShortName", {}).get("value", ""))
            non_free_val = (meta.get("NonFree", {}).get("value") or "")
            if _is_non_free_license(lic_short, non_free_val):
                continue
            thumb_url = info.get("thumburl") or info.get("url", "")
            w = info.get("thumbwidth") or info.get("width", 0)
            h = info.get("thumbheight") or info.get("height", 0)
            if not _is_valid_image_meta(thumb_url, w, h) or thumb_url in seen_urls:
                continue
            seen_urls.add(thumb_url)
            candidates.append({
                "url": thumb_url, "width": w or 800, "height": h or 600,
                "artist": _clean_html_text(meta.get("Artist", {}).get("value", "")),
                "license": lic_short,
                "description": _clean_html_text(meta.get("ImageDescription", {}).get("value", "")),
                "file_title": page.get("title", ""),
                "source_site": "Wikimedia Commons",
                "image_source_kind": "related", "is_external": True,
            })

    for q in queries[:2]:
        if len(candidates) >= max_total or not q:
            break
        try:
            resp = requests.get(
                "https://api.openverse.org/v1/images/",
                params={"q": q, "page_size": 5, "mature": "false", "license": "cc0,pdm,by,by-sa"},
                headers=HEADERS, timeout=8,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json().get("results", []):
                if len(candidates) >= max_total:
                    break
                img_url = item.get("url", "")
                w, h = item.get("width") or 0, item.get("height") or 0
                if not _is_valid_image_meta(img_url, w, h) or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                lic = (item.get("license") or "").upper()
                lic_ver = item.get("license_version") or ""
                lic_str = f"CC {lic} {lic_ver}".strip() if lic and lic not in ("PDM", "CC0") else (lic or "CC")
                candidates.append({
                    "url": img_url, "width": w or 800, "height": h or 600,
                    "artist": _clean_html_text(item.get("creator") or ""),
                    "license": lic_str,
                    "description": _clean_html_text(item.get("title") or ""),
                    "file_title": item.get("title") or "",
                    "source_site": f"{(item.get('source') or 'Openverse').capitalize()} via Openverse",
                    "image_source_kind": "related", "is_external": True,
                })
        except Exception:
            pass

    return candidates


def _pick_matching_related_image(
    title: str,
    extract: str,
    candidates: list[dict],
    current_img_part: types.Part | None = None,
) -> dict | None:
    if not candidates:
        return None

    loaded: list[tuple[dict, types.Part]] = []
    for c in candidates:
        dl = _download_image_bytes(c["url"])
        if dl:
            data_bytes, mime = dl
            loaded.append((c, types.Part.from_bytes(data=data_bytes, mime_type=mime)))
        time.sleep(0.2)

    if not loaded:
        return None

    if current_img_part is not None:
        header = (
            "以下のWikipedia記事には現在『元の写真』がありますが、現場の普段の建物・風景しか写っていない可能性があります。\n"
            "添付する候補画像(1〜3)の中に、**この記事の出来事・珍現象・対象物そのものを直接写しており、元の写真より明確に優れている実写真・記録画**があるか厳格に判定してください。\n"
            "【厳守ルール】\n"
            "- 出来事の瞬間・実際の現場の現象・実物そのものがはっきり写っている上位写真があれば、その番号(1〜3)を選ぶこと。\n"
            "- **雰囲気だけの別イベント写真・無関係な風景・単なるイメージ写真・元の写真と同等以下の場所写真しか見当たらない場合は、必ず `chosen_index = 0`（元の写真を維持）を返すこと。**\n\n"
            f"記事名: {title}\n記事概要: {extract[:400]}\n"
        )
        contents: list = [header, "--- 現在の『元の写真』 ---", current_img_part]
    else:
        header = (
            "以下のWikipedia記事について、添付する候補画像の中に『記事の主題・対象物・実物・現場・歴史資料を直接表す関連実画像』があるか厳格に判定してください。\n"
            "【厳守ルール】\n"
            "- 主題そのものや中心となるモノ（例：騒動の原因となった人形そのもの）を写した実写真・当時の記録画であれば最も適切な番号（1〜3）を選ぶこと。\n"
            "- **雰囲気だけのイメージ写真・無関係な風景・単なるロゴ・別物・文脈不明な写真しか見当たらない場合は、迷わず `chosen_index = 0` を返すこと**（不合格時は専用AIイラストを生成します）。\n\n"
            f"記事名: {title}\n記事概要: {extract[:400]}\n"
        )
        contents = [header]

    for idx, (c, part) in enumerate(loaded, 1):
        contents.append(f"--- 候補画像 {idx}（ファイル名: {c.get('file_title', '')} / 説明: {c.get('description', '')}） ---")
        contents.append(part)

    try:
        choice = _call_gemini_structured(contents, RelatedImageChoice, temperature=0.1, timeout_ms=45_000)
        if 1 <= choice.chosen_index <= len(loaded):
            picked = loaded[choice.chosen_index - 1][0]
            print(f"[INFO] 関連実画像を採用 (候補{choice.chosen_index}): {choice.reason}", flush=True)
            return picked
        suffix = "元のWikipedia写真を維持" if current_img_part is not None else "AIイラスト枠へ"
        print(f"[INFO] 上位関連実画像なし -> {suffix} ({choice.reason})", flush=True)
    except Exception as e:
        print(f"[WARN] 関連実画像の視覚判定スキップ: {e}", flush=True)
    return None


def _enrich_parent_context_batch(candidates: list[dict]) -> list[dict]:
    """API節約バッチ版：本編3記事の親記事補足要否を1回のGemini呼び出しでまとめて判定"""
    if not candidates:
        return candidates

    blocks = []
    for idx, cand in enumerate(candidates, 1):
        blocks.append(
            f"[ID:{idx}] 言語: {cand['effective_lang']} / 記事名: {cand['effective_title']}\n"
            f"本文冒頭:\n{cand['full_text'][:800]}"
        )

    prompt = (
        "以下の本編Wikipedia記事それぞれについて、初見の読者が記事を理解するために『中心となる対象物・制度・現象そのものの親記事』の補足が必要か判定し、全件分を返してください。\n"
        "【判定例】\n"
        "- 『キャベツ畑暴動』の記事で、暴動の経緯ばかり書かれていて『そもそもキャベツ畑人形とは何か』の説明が不足 -> needs_parent_context = true / parent_title = 'キャベツ畑人形' / parent_en_query = 'Cabbage Patch Kids doll' / subject_focus_ja = 'キャベツ畑人形'\n"
        "- 記事本文の冒頭自体で対象物や現象の正体が十分に説明されている（例：大悪臭、ノルウェーのバター不足、鳩カメラ） -> needs_parent_context = false\n\n"
        + "\n\n".join(blocks)
    )

    try:
        batch_plan = _call_gemini_structured(prompt, ParentContextBatchPlan, temperature=0.1, timeout_ms=45_000)
        plan_map = {item.article_index: item for item in batch_plan.items}
    except Exception as e:
        print(f"[WARN] 親記事補足バッチ判定スキップ: {e}", flush=True)
        return candidates

    results: list[dict] = []
    for idx, cand in enumerate(candidates, 1):
        plan = plan_map.get(idx)
        if not plan or not plan.needs_parent_context or not plan.parent_title.strip():
            results.append(cand)
            continue

        p_lang = (plan.parent_lang or cand["effective_lang"]).strip().lower()
        if p_lang not in ("ja", "en", "fr", "de", "es", "it"):
            p_lang = cand["effective_lang"]

        parent_art = _fetch_wiki_article(p_lang, plan.parent_title.strip(), fetch_extract=True)
        if not parent_art and plan.parent_en_query.strip():
            parent_art = _fetch_wiki_article("en", plan.parent_en_query.strip(), fetch_extract=True)
        if not parent_art:
            resolved = _resolve_wiki_title_fallback(p_lang, plan.parent_title.strip())
            if resolved:
                parent_art = _fetch_wiki_article(p_lang, resolved, fetch_extract=True)

        updated = dict(cand)
        updated["subject_focus_ja"] = (plan.subject_focus_ja or plan.parent_title).strip()
        if plan.parent_en_query.strip():
            updated["parent_en_query"] = plan.parent_en_query.strip()

        if parent_art and parent_art.get("extract"):
            updated["parent_context_title"] = parent_art["title"]
            updated["parent_context_extract"] = parent_art["extract"][:650]
            print(
                f"[INFO] 親記事補足を付与: [{cand['effective_title']}] <- [{parent_art['lang']}] {parent_art['title']}",
                flush=True,
            )

        if not updated.get("image_url"):
            parent_img = None
            if parent_art:
                parent_img = _find_wiki_article_image(parent_art["lang"], parent_art["title"], parent_art["raw_page"])
                if not parent_img and parent_art["lang"] == "ja" and parent_art.get("en_title"):
                    en_parent = _fetch_wiki_article("en", parent_art["en_title"], fetch_extract=False)
                    time.sleep(0.25)
                    if en_parent:
                        parent_img = _find_wiki_article_image("en", en_parent["title"], en_parent["raw_page"])

            if not parent_img:
                p_queries = []
                if plan.parent_en_query.strip():
                    p_queries.append(plan.parent_en_query.strip())
                if parent_art and parent_art.get("en_title"):
                    p_queries.append(parent_art["en_title"])
                elif parent_art and parent_art["lang"] == "en":
                    p_queries.append(parent_art["title"])
                if p_queries:
                    p_cands = _collect_related_image_candidates(p_queries, max_total=3)
                    context_text = (updated.get("parent_context_extract") or "") + "\n" + updated["full_text"][:300]
                    parent_img = _pick_matching_related_image(
                        updated["subject_focus_ja"] or updated["effective_title"],
                        context_text,
                        p_cands,
                    )

            if parent_img:
                w, h = parent_img.get("width") or 800, parent_img.get("height") or 600
                updated.update({
                    "image_url": parent_img["url"],
                    "image_width": w,
                    "image_height": h,
                    "image_aspect": round(w / h, 3),
                    "image_artist": parent_img.get("artist", ""),
                    "image_license": parent_img.get("license", ""),
                    "image_description": parent_img.get("description", ""),
                    "image_file_title": parent_img.get("file_title", ""),
                    "image_source_site": parent_img.get("source_site", "Wikimedia Commons"),
                    "image_source_kind": "related",
                    "is_external_image": True,
                    "needs_illustration": False,
                })
                print(
                    f"[INFO] 親記事経由で実画像を取得: [{updated['effective_title']}] ({updated['image_source_site']})",
                    flush=True,
                )

        results.append(updated)
    return results


def _maybe_upgrade_weak_wiki_images_batch(candidates: list[dict]) -> list[dict]:
    """API節約バッチ版（案B）：Wikipedia実写真を持つ最大3記事を1回の視覚判定でまとめて審査"""
    targets: list[tuple[int, dict, types.Part]] = []
    for idx, cand in enumerate(candidates):
        orig_url = cand.get("image_url", "")
        if not orig_url or cand.get("image_source_kind") != "wiki":
            continue
        dl = _download_image_bytes(orig_url)
        if dl:
            orig_bytes, orig_mime = dl
            targets.append((idx, cand, types.Part.from_bytes(data=orig_bytes, mime_type=orig_mime)))
        time.sleep(0.2)

    if not targets:
        return candidates

    contents: list = [
        "以下に示す各Wikipedia記事と添付の実写真（[ID:n] ごとに1枚）を確認し、それぞれ差し替え探索が必要か判定して全件分を返してください。\n"
        "【判定基準】\n"
        "- `is_weak_generic_place = true` にするのは、記事の核心が視覚的な珍事件・珍現象・物体・行動なのに、"
        "写真が『事件と無関係な普段のビル・広場・看板・風景だけ』で出来事や対象物の要素が何も写っていない場合のみ。\n"
        "- 発案者・当事者の肖像写真、当時の歴史資料・記録画、事件や祭りの瞬間、対象となる動植物・乗り物・発明品そのもの、大会ロゴ等の写真なら、"
        "必ず `is_weak_generic_place = false` にしてそのまま維持すること。\n"
    ]

    for pos, (_, cand, part) in enumerate(targets, 1):
        contents.append(
            f"\n--- [ID:{pos}] 記事名: {cand['effective_title']} ---\n"
            f"画像ファイル名: {cand.get('image_file_title', '')}\n"
            f"画像説明: {cand.get('image_description', '')}\n"
            f"記事概要: {cand['full_text'][:360]}\n"
        )
        contents.append(part)

    try:
        batch_judge = _call_gemini_structured(contents, WikiImageStrengthBatch, temperature=0.1, timeout_ms=50_000)
        judge_map = {item.article_index: item for item in batch_judge.items}
    except Exception as e:
        print(f"[WARN] 案B写真強度バッチ判定スキップ: {e}", flush=True)
        return candidates

    updated_list = list(candidates)
    for pos, (cand_idx, cand, orig_part) in enumerate(targets, 1):
        judge = judge_map.get(pos)
        if not judge or not judge.is_weak_generic_place:
            reason = judge.reason if judge else "判定結果なしのため維持"
            print(f"[INFO] 案B判定: Wikipedia実写真を維持 [{cand['effective_title']}] ({reason})", flush=True)
            continue

        print(f"[INFO] 案B判定: 弱い場所写真のため権利クリア別実写真を再探索 [{cand['effective_title']}] ({judge.reason})", flush=True)
        queries: list[str] = []
        for q in list(judge.better_search_queries or []) + list(cand.get("image_search_queries") or []):
            q_clean = (q or "").strip()
            if q_clean and q_clean not in queries:
                queries.append(q_clean)
        if not queries:
            queries = [cand["effective_title"]]

        orig_url = cand.get("image_url", "")
        alt_cands = _collect_related_image_candidates(queries, max_total=3, exclude_urls={orig_url})
        if not alt_cands:
            print(f"[INFO] 案B結果: 候補なし -> 元のWikipedia写真を維持 [{cand['effective_title']}]", flush=True)
            continue

        better = _pick_matching_related_image(
            cand["effective_title"], cand["full_text"], alt_cands, current_img_part=orig_part
        )
        if not better:
            continue

        w, h = better.get("width") or 800, better.get("height") or 600
        upgraded = dict(cand)
        upgraded.update({
            "image_url": better["url"],
            "image_width": w,
            "image_height": h,
            "image_aspect": round(w / h, 3),
            "image_artist": better.get("artist", ""),
            "image_license": better.get("license", ""),
            "image_description": better.get("description", ""),
            "image_file_title": better.get("file_title", ""),
            "image_source_site": better.get("source_site", "Wikimedia Commons"),
            "image_source_kind": "related",
            "is_external_image": True,
            "needs_illustration": False,
        })
        updated_list[cand_idx] = upgraded
        print(f"[INFO] 案B結果: 関連実写真へ差し替え採用 [{cand['effective_title']}] ({upgraded['image_source_site']})", flush=True)

    return updated_list


# ==========================================
# 詳細調査・検証（日本語版←→英語版の相互重複チェック＆相互画像補完）
# ==========================================
def _fetch_wiki_article(lang: str, title: str, fetch_extract: bool = True) -> dict | None:
    target_ll = "en" if lang == "ja" else "ja"
    params = {
        "action": "query", "format": "json", "titles": title,
        "prop": "extracts|pageimages|info|langlinks|pageprops" if fetch_extract else "pageimages|info",
        "pithumbsize": 1000, "piprop": "thumbnail|name", "inprop": "url", "redirects": 1,
    }
    if fetch_extract:
        params.update({"explaintext": 1, "exchars": 7500, "lllang": target_ll, "ppprop": "wikibase_item"})

    data = _wiki_get_json(f"https://{lang}.wikipedia.org/w/api.php", params, timeout=12)
    if not data:
        return None
    for pid, page in data.get("query", {}).get("pages", {}).items():
        if str(pid) == "-1" or "missing" in page:
            continue
        lls = page.get("langlinks") or []
        linked_title = (lls[0].get("*") or lls[0].get("title")) if lls else None
        return {
            "lang": lang,
            "title": page.get("title", title),
            "url": page.get("fullurl", ""),
            "extract": (page.get("extract") or "").strip(),
            "qid": (page.get("pageprops", {}).get("wikibase_item") or "").strip().upper(),
            "ja_title": linked_title if target_ll == "ja" else None,
            "en_title": linked_title if target_ll == "en" else None,
            "raw_page": page,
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


def verify_and_enrich_candidate(
    cand: dict,
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    min_extract_len: int = 240,
    fetch_image: bool = True,
    failure_info: dict | None = None,
) -> dict | None:
    def _set_fail(kind: str, detail: str):
        if failure_info is not None:
            failure_info["kind"] = kind
            failure_info["detail"] = detail

    lang, title = cand["lang"], cand["wiki_title"]
    article = _fetch_wiki_article(lang, title)
    if not article:
        resolved = _resolve_wiki_title_fallback(lang, title)
        if resolved:
            article = _fetch_wiki_article(lang, resolved)
    time.sleep(0.3)
    if not article:
        print(f"[INFO] 除外(記事未取得): [{lang}] {title}", flush=True)
        _set_fail("fetch_error", "Wikipedia記事未取得")
        return None

    qid = (article.get("qid") or "").strip().upper()
    dup_reason = _is_mechanically_used(article["url"], qid, article["title"], used_urls, used_qids, used_wiki_keys)
    if dup_reason:
        print(f"[INFO] 除外({dup_reason}): [{lang}] {article['title']}", flush=True)
        _set_fail("duplicate", dup_reason)
        return None

    effective, secondary = article, None
    has_ja_wiki = (lang == "ja") or bool(article.get("ja_title"))
    if lang != "ja" and article.get("ja_title"):
        if normalize_title_key(article["ja_title"]) in used_wiki_keys:
            print(f"[INFO] 除外(日本語版記事名が既出): [{lang}] {article['title']} -> ja:{article['ja_title']}", flush=True)
            _set_fail("duplicate", "日本語版記事名が既出")
            return None
        ja_art = _fetch_wiki_article("ja", article["ja_title"])
        time.sleep(0.3)
        if ja_art:
            ja_qid = (ja_art.get("qid") or "").strip().upper()
            ja_dup = _is_mechanically_used(ja_art["url"], ja_qid, ja_art["title"], used_urls, used_qids, used_wiki_keys)
            if ja_dup:
                print(f"[INFO] 除外(リンク先日本語版が{ja_dup}): {ja_art['title']}", flush=True)
                _set_fail("duplicate", f"リンク先日本語版が{ja_dup}")
                return None
            if len(ja_art["extract"]) >= min_extract_len:
                if not qid or not ja_qid or ja_qid == qid:
                    secondary, effective = article, ja_art
                    qid = ja_qid or qid

    if not effective["url"]:
        print(f"[INFO] 除外(URL空): {effective['title']}", flush=True)
        _set_fail("fetch_error", "記事URLが空")
        return None
    if len(effective["extract"]) < min_extract_len:
        print(f"[INFO] 除外(本文不足 {len(effective['extract'])}字): {effective['title']}", flush=True)
        _set_fail("short_extract", f"本文不足({len(effective['extract'])}字)")
        return None

    img_info = None
    img_origin = "なし(親記事/AIイラスト探索へ)"
    if fetch_image:
        img_info = _find_wiki_article_image(effective["lang"], effective["title"], effective["raw_page"])
        if img_info:
            img_origin = f"第1段階:{effective['lang']}記事内"

        if not img_info:
            if secondary is None and effective["lang"] == "ja" and effective.get("en_title"):
                en_art = _fetch_wiki_article("en", effective["en_title"], fetch_extract=False)
                time.sleep(0.25)
                if en_art:
                    secondary = en_art
            if secondary:
                img_info = _find_wiki_article_image(secondary["lang"], secondary["title"], secondary["raw_page"])
                if img_info:
                    img_origin = f"第1段階:{secondary['lang']}記事内"

        if not img_info:
            q = []
            if effective["lang"] == "en":
                q.append(effective["title"])
            elif secondary and secondary["lang"] == "en":
                q.append(secondary["title"])
            elif effective.get("en_title"):
                q.append(effective["en_title"])
            for sq in (cand.get("image_search_queries") or []):
                if sq and sq not in q:
                    q.append(sq)
            related_cands = _collect_related_image_candidates(q, max_total=3)
            img_info = _pick_matching_related_image(effective["title"], effective["extract"], related_cands)
            if img_info:
                img_origin = f"第2段階:関連実画像({img_info['source_site']})"

        print(f"[INFO] 画像探索結果 [{effective['lang']}] {effective['title']} -> {img_origin}", flush=True)

    enriched = dict(cand)
    enriched["has_ja_wiki"] = has_ja_wiki
    enriched["is_foreign_only"] = not has_ja_wiki
    enriched["secondary_title"] = secondary["title"] if secondary else (effective.get("en_title") or effective.get("ja_title") or "")
    enriched["secondary_url"] = secondary["url"] if secondary else ""
    if img_info:
        w, h = img_info.get("width") or 800, img_info.get("height") or 600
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
            "image_source_kind": img_info.get("image_source_kind", "wiki"),
            "is_external_image": img_info.get("is_external", False),
            "needs_illustration": False,
        })
    else:
        enriched.update({
            "effective_lang": effective["lang"],
            "effective_title": effective["title"],
            "effective_url": effective["url"],
            "qid": qid,
            "full_text": effective["extract"],
            "image_url": "",
            "image_width": 1024,
            "image_height": 1024,
            "image_aspect": 1.0,
            "image_artist": "",
            "image_license": "",
            "image_description": "",
            "image_file_title": "",
            "image_source_site": "",
            "image_source_kind": "illustration",
            "is_external_image": False,
            "needs_illustration": True,
        })
    return enriched


def _fallback_random_wiki_candidates(
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    past_topic_records: list[str],
    needed: int,
    used_cats: set[str],
) -> list[dict]:
    print(f"[WARN] 最終安全網を発動：Wikipediaランダム記事から {needed}件 を補完します", flush=True)
    results = []
    for _ in range(12):
        if len(results) >= needed:
            break
        hit = _fetch_true_random_wiki(random.choice(["en", "ja"]), used_urls, used_qids, used_wiki_keys, relaxed=True)
        if not hit:
            continue
        cand = {
            "candidate_id": 900 + len(results),
            "discovery_mode": "fallback",
            "lang": hit["lang"],
            "wiki_title": hit["wiki_title"],
            "category": next((c for c in CATEGORIES if c not in used_cats), "奇妙な事物・珍現象"),
            "region": "不明",
            "era": "不明",
            "is_true_story": False,
            "is_foreign_only": not hit.get("has_ja_wiki", True),
            "depth_10": 6.0,
            "image_search_queries": [hit["wiki_title"]],
            "total_score": 50.0,
        }
        res = verify_and_enrich_candidate(cand, used_urls, used_qids, used_wiki_keys, min_extract_len=180)
        if res:
            res["selection_slot"] = "安全網補完"
            results.append(res)
            used_cats.add(res["category"])
            _register_used_item(res, used_urls, used_qids, used_wiki_keys, past_topic_records)
    return results


def select_main_and_mini_and_tomorrow(
    scheduled_items: list[dict],
    past_topic_records: list[str],
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    recent_categories: list[str],
) -> tuple[list[dict], dict | None, list[dict], list[int], list[int]]:
    verified_main: list[dict] = []
    adopted_scheduled_rows: list[int] = []
    skipped_scheduled_rows: list[int] = []

    local_urls = set(used_urls)
    local_qids = set(used_qids)
    local_wiki_keys = set(used_wiki_keys)
    local_past_topics = list(past_topic_records)
    used_cats: set[str] = set()

    # Step A: 予約キューの詳細ログ出力＋検証（明確な重複のみ重複スキップ、一時エラーは予約済みのまま温存）
    if scheduled_items:
        print(f"[INFO] 予約キュー読み込み: {len(scheduled_items)}件（優先順に表示）", flush=True)
        for pos, sch in enumerate(scheduled_items[:6], 1):
            print(
                f"[INFO]   予約#{pos} (行{sch['row_idx']} / 予定日:{sch.get('date', '-')}) "
                f"[{sch['lang']}] {sch['wiki_title']}（予告: {sch.get('preview_title', '-')}）",
                flush=True,
            )
    else:
        print("[INFO] 予約キュー読み込み: 0件（新規候補から3題を選定します）", flush=True)

    tentative_scheduled: list[dict] = []
    batch_urls = set(local_urls)
    batch_qids = set(local_qids)
    batch_wiki_keys = set(local_wiki_keys)

    for idx, sch in enumerate(scheduled_items, 1):
        if len(tentative_scheduled) >= 3:
            break
        print(f"[INFO] 予約記事を検証中 ({idx}/{len(scheduled_items)}): [{sch['lang']}] {sch['wiki_title']}", flush=True)
        pre_dup = _is_mechanically_used(
            sch.get("url", ""), "", sch.get("wiki_title", ""), batch_urls, batch_qids, batch_wiki_keys
        )
        if pre_dup:
            print(
                f"[INFO] 予約記事を自動重複スキップ({pre_dup}): 行{sch['row_idx']} [{sch['lang']}] {sch['wiki_title']}",
                flush=True,
            )
            skipped_scheduled_rows.append(sch["row_idx"])
            continue

        cand = {
            "candidate_id": 100 + idx,
            "discovery_mode": "scheduled",
            "scheduled_row_idx": sch["row_idx"],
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
        fail_info: dict = {}
        res = verify_and_enrich_candidate(cand, batch_urls, batch_qids, batch_wiki_keys, failure_info=fail_info)
        if res:
            res["selection_slot"] = "翌日予約"
            res["scheduled_row_idx"] = sch["row_idx"]
            tentative_scheduled.append(res)
            _register_used_item(res, batch_urls, batch_qids, batch_wiki_keys, [])
        elif fail_info.get("kind") == "duplicate":
            print(
                f"[INFO] 予約記事を自動重複スキップ({fail_info.get('detail')}): 行{sch['row_idx']} [{sch['lang']}] {sch['wiki_title']}",
                flush=True,
            )
            skipped_scheduled_rows.append(sch["row_idx"])
        else:
            print(
                f"[WARN] 予約記事(行{sch['row_idx']})は一時エラー/取得不足のため『予約済み』のまま温存します: "
                f"[{sch['lang']}] {sch['wiki_title']} ({fail_info.get('detail', '理由不明')})",
                flush=True,
            )

    if tentative_scheduled:
        kept_sched, sem_skipped = _filter_semantic_duplicate_scheduled(tentative_scheduled, local_past_topics)
        for sk in sem_skipped:
            skipped_scheduled_rows.append(sk["scheduled_row_idx"])
        for ok in kept_sched:
            verified_main.append(ok)
            adopted_scheduled_rows.append(ok["scheduled_row_idx"])
            used_cats.add(ok["category"])
            _register_used_item(ok, local_urls, local_qids, local_wiki_keys, local_past_topics)
            print(f"[INFO] 予約記事を本編に採用: [{ok['effective_lang']}] {ok['effective_title']}", flush=True)

    unconsumed_sched_urls = set()
    unconsumed_sched_keys = set()
    touched_rows = set(adopted_scheduled_rows) | set(skipped_scheduled_rows)
    for sch in scheduled_items:
        if sch["row_idx"] not in touched_rows:
            nu = normalize_wiki_url(sch.get("url", ""))
            if nu:
                unconsumed_sched_urls.add(nu)
            tk = normalize_title_key(sch.get("wiki_title", ""))
            if tk:
                unconsumed_sched_keys.add(tk)

    # Step B: 新規候補探索・採点（採点API全滅時もフォールバック完走）
    pool_target = 8 if len(verified_main) == 3 else 11
    pool = discover_and_score_candidates(
        past_topic_records=local_past_topics,
        used_urls=local_urls | unconsumed_sched_urls,
        used_qids=local_qids,
        used_wiki_keys=local_wiki_keys | unconsumed_sched_keys,
        recent_categories=recent_categories + list(used_cats),
        target_count=pool_target,
    )
    pool.sort(key=lambda x: x["total_score"], reverse=True)
    tried_ids: set[int] = set()

    def _try_pick(c: dict, slot: str, min_extract_len: int = 240, fetch_image: bool = True) -> dict | None:
        tried_ids.add(c["candidate_id"])
        res = verify_and_enrich_candidate(
            c, local_urls, local_qids, local_wiki_keys, min_extract_len=min_extract_len, fetch_image=fetch_image
        )
        if res:
            res["selection_slot"] = slot
            _register_used_item(res, local_urls, local_qids, local_wiki_keys, local_past_topics)
            return res
        return None

    def _fill_main_from_pool(target_pool: list[dict], local_tried: set[int]):
        while len(verified_main) < 3:
            has_foreign_in_main = any(v.get("is_foreign_only") for v in verified_main)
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

            foreign_cands = [c for c in remaining if c.get("is_foreign_only")]
            if not has_foreign_in_main and foreign_cands:
                pick = foreign_cands[0]
                slot_label = "外国語限定枠"
            else:
                pick = remaining[0] if len(verified_main) < 2 else random.choice(remaining)
                slot_label = "得点枠" if len(verified_main) < 2 else "ランダム枠"

            local_tried.add(pick["candidate_id"])
            res = verify_and_enrich_candidate(pick, local_urls, local_qids, local_wiki_keys)
            if res:
                res["selection_slot"] = slot_label
                verified_main.append(res)
                used_cats.add(res["category"])
                _register_used_item(res, local_urls, local_qids, local_wiki_keys, local_past_topics)

    _fill_main_from_pool(pool, tried_ids)

    if len(verified_main) < 3:
        print(f"[WARN] 本編が {len(verified_main)}件 のため、追加探索を実行します...", flush=True)
        extra = discover_and_score_candidates(
            past_topic_records=local_past_topics,
            used_urls=local_urls | unconsumed_sched_urls,
            used_qids=local_qids,
            used_wiki_keys=local_wiki_keys | unconsumed_sched_keys,
            recent_categories=recent_categories + list(used_cats),
            target_count=8,
        )
        for idx, c in enumerate(extra, 200):
            c["candidate_id"] = idx
        extra.sort(key=lambda x: x["total_score"], reverse=True)
        extra_tried: set[int] = set()
        _fill_main_from_pool(extra, extra_tried)
        pool.extend([c for c in extra if c["candidate_id"] not in extra_tried])

    if len(verified_main) < 3:
        verified_main.extend(
            _fallback_random_wiki_candidates(
                local_urls, local_qids, local_wiki_keys, local_past_topics, 3 - len(verified_main), used_cats
            )
        )

    if len(verified_main) < 3:
        raise RuntimeError(f"本編3題を確定できませんでした（確定: {len(verified_main)}件）")

    # 派生記事の親記事補足（3記事まとめて1回で判定）
    verified_main = _enrich_parent_context_batch(verified_main)

    # 案B：弱い場所写真の判定（最大3記事まとめて1回で視覚判定）
    verified_main = _maybe_upgrade_weak_wiki_images_batch(verified_main)

    # 実写真優先＋最横長記事を上段01へ配置
    kind_rank = {"wiki": 1, "related": 1, "illustration": 0}
    best_top_idx = max(
        range(len(verified_main)),
        key=lambda i: (kind_rank.get(verified_main[i].get("image_source_kind", ""), 0), verified_main[i]["image_aspect"]),
    )
    if best_top_idx != 0:
        verified_main[0], verified_main[best_top_idx] = verified_main[best_top_idx], verified_main[0]

    for i, v in enumerate(verified_main, 1):
        img_tag = f"{v['image_source_kind']} / 比率={v['image_aspect']}" if v["image_url"] else "AIイラスト予定"
        ja_tag = " [日本語版なし]" if v.get("is_foreign_only") else ""
        parent_tag = f" [親補足:{v['parent_context_title']}]" if v.get("parent_context_title") else ""
        print(f"[INFO] 確定0{i} ({v['selection_slot']}): [{v['effective_lang']}] {v['effective_title']}{ja_tag}{parent_tag} | {v['category']} | {img_tag}", flush=True)

    # Step C: ちょこっと雑学
    mini_candidate = None
    mini_pool = [
        c for c in pool
        if c["candidate_id"] not in tried_ids
        and not c.get("is_plain_fiction_synopsis", False)
        and c.get("has_clear_trivia_hook", True)
    ]
    if not mini_pool:
        mini_pool = [c for c in pool if c["candidate_id"] not in tried_ids and not c.get("is_plain_fiction_synopsis", False)]
    mini_pool.sort(key=lambda x: (x.get("depth_10", 5.0), -(x.get("surprise_10", 5.0) + x.get("fun_10", 5.0))))
    for c in mini_pool:
        res = _try_pick(c, "ちょこっと雑学", min_extract_len=160, fetch_image=True)
        if res:
            mini_candidate = res
            print(f"[INFO] ちょこっと雑学確定: [{res['effective_lang']}] {res['effective_title']} (depth={c.get('depth_10')})", flush=True)
            break

    # Step D: 明日予約3件
    local_urls |= unconsumed_sched_urls
    local_wiki_keys |= unconsumed_sched_keys
    tomorrow_reserved: list[dict] = []
    tm_cats: set[str] = set()
    remaining_for_tm = [
        c for c in pool
        if c["candidate_id"] not in tried_ids and not c.get("is_plain_fiction_synopsis", False)
    ]
    foreign_tm = [c for c in remaining_for_tm if c.get("is_foreign_only")]
    ordered_tm = foreign_tm[:2] + [c for c in remaining_for_tm if c not in foreign_tm[:2]]

    for c in ordered_tm:
        if len(tomorrow_reserved) == 3:
            break
        if c["candidate_id"] in tried_ids:
            continue
        if c["category"] in tm_cats and len(ordered_tm) > 4:
            continue
        res = _try_pick(c, "明日予約", min_extract_len=240, fetch_image=False)
        if res:
            tomorrow_reserved.append(res)
            tm_cats.add(res["category"])

    if len(tomorrow_reserved) < 3:
        extra_tm = discover_and_score_candidates(
            past_topic_records=local_past_topics,
            used_urls=local_urls,
            used_qids=local_qids,
            used_wiki_keys=local_wiki_keys,
            recent_categories=recent_categories + list(used_cats) + list(tm_cats),
            target_count=7,
        )
        for idx, c in enumerate(extra_tm, 400):
            c["candidate_id"] = idx
            if len(tomorrow_reserved) == 3:
                break
            res = _try_pick(c, "明日予約", min_extract_len=240, fetch_image=False)
            if res:
                tomorrow_reserved.append(res)

    if len(tomorrow_reserved) < 3:
        for fb in _fallback_random_wiki_candidates(
            local_urls, local_qids, local_wiki_keys, local_past_topics, 3 - len(tomorrow_reserved), tm_cats
        ):
            tomorrow_reserved.append(fb)

    for idx, t in enumerate(tomorrow_reserved[:3], 1):
        ja_tag = " [日本語版なし]" if t.get("is_foreign_only") else ""
        print(f"[INFO] 明日予約確定 ({idx}/3): [{t['effective_lang']}] {t['effective_title']}{ja_tag} ({t['category']})", flush=True)

    for idx, art in enumerate(verified_main, 1):
        art["candidate_id"] = idx
    if mini_candidate:
        mini_candidate["candidate_id"] = 99

    return verified_main, mini_candidate, tomorrow_reserved[:3], adopted_scheduled_rows, skipped_scheduled_rows
