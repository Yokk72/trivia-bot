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
    "User-Agent": "TriviaMorningBot/7.3 (https://github.com/Yokk72/trivia-bot; bot)"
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
    """機械一致による既出判定。該当すれば理由文字列、未出なら None を返す。"""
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
    """確定・採用済み記事のURL・リンク先URL・Q-ID・記事名をすべて即時登録"""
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


class WikiImageStrength(BaseModel):
    is_weak_generic_place: bool = Field(
        description=(
            "記事の核心は珍事件・珍現象・物体・行動なのに、写真が『普段の建物・街並み・看板・風景だけ』で"
            "出来事や主題そのものが写っていない弱い写真なら true。"
            "発案者や当事者の肖像写真、当時の記録画・資料、祭りや事件の瞬間、対象物そのものの写真なら必ず false"
        )
    )
    better_search_queries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="is_weak_generic_place が true の場合のみ、出来事や主題そのものの実写真をCommons/Openverseで探す具体的な英語検索語1〜2個"
    )
    reason: str = Field(description="判定理由を15〜30文字で簡潔に記述")


class ParentContextPlan(BaseModel):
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


# ==========================================
# 共通リトライヘルパー
# ==========================================
def _make_client(timeout_ms: int = 35_000):
    api_key = os.environ["GEMINI_API_KEY"]
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    except Exception:
        return genai.Client(api_key=api_key)


def _call_gemini_structured(contents, schema, temperature: float = 0.4, timeout_ms: int = 35_000):
    client = _make_client(timeout_ms=timeout_ms)
    last_err = None
    backoff_seconds = [2, 5]

    for round_idx in range(2):
        for model_name in MODELS_TO_TRY:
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
                    if "504" in err_str or "DEADLINE_EXCEEDED" in err_str:
                        break
                    if any(code in err_str for code in RETRYABLE_GEMINI_ERRORS) and attempt < len(backoff_seconds):
                        sleep_for = wait_sec + random.uniform(0.3, 1.0)
                        print(f"[INFO] 一時エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                        time.sleep(sleep_for)
                        continue
                    break
        if round_idx == 0:
            print("[INFO] 全モデルで失敗したため、10秒待機してもう1周リトライします...", flush=True)
            time.sleep(10)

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
