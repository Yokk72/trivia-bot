import base64
import os
import random
import time
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    from searcher import (
        EXHAUSTED_DAILY_MODELS,
        extract_retry_delay_seconds,
        is_daily_quota_error,
        is_minute_quota_error,
    )
except Exception:
    EXHAUSTED_DAILY_MODELS = set()

    def is_daily_quota_error(err_str: str) -> bool:
        low = (err_str or "").lower()
        return ("429" in low or "resource_exhausted" in low) and ("requestsperday" in low or "per day limit" in low)

    def is_minute_quota_error(err_str: str) -> bool:
        low = (err_str or "").lower()
        return ("429" in low or "resource_exhausted" in low) and ("requestsperminute" in low or "per minute limit" in low)

    def extract_retry_delay_seconds(err_str: str, default_sec: float = 15.0, max_sec: float = 32.0) -> float:
        return default_sec

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
RETRYABLE_ERRORS = (
    "429", "500", "502", "503", "504",
    "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"
)
CF_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
MIN_ARTICLE_CHARS = 350
MIN_MINI_CHARS = 90
MAX_CHAR_DIFF = 90
# 選択肢2.A：1〜3文字程度の軽微なキャプション超過はrenderer.pyの自動字詰めに任せ、極端な長文暴走のみリトライ
MAX_TOP_CAPTION_RETRY_LEN = 26
MAX_BOTTOM_CAPTION_RETRY_LEN = 19
HEADERS = {"User-Agent": "TriviaMorningBot/7.4 (https://github.com/Yokk72/trivia-bot; bot)"}

# 添付参考画像準拠：平面的・シンプル・細い均一輪郭線・パステル無地背景・主役1〜3点の図解風スポットイラスト
ILLUSTRATION_STYLE_SUFFIX = (
    ", minimalist 2D flat vector spot illustration in a clean Japanese informational graphic style, "
    "simple crisp geometric shapes with thin uniform dark-brown outlines, flat solid muted pastel fills, "
    "single soft solid pastel background with a simple flat horizontal ground strip at the bottom, "
    "only 1 to 3 iconic main objects drawn large and clearly in the center with generous empty space, "
    "strictly flat 2D, no 3D shading, no realism, no heavy texture, no cluttered crowds, no complex background, "
    "strictly no text, no letters, no numbers, no watermark"
)


class ParagraphBlock(BaseModel):
    text: str = Field(
        description="だ・である調のプレーンテキスト段落（1段落110〜135文字目安。西暦・年代・数量は半角アラビア数字を基本とする）"
    )
    highlighted_phrases: list[str] = Field(
        default_factory=list,
        description="黄色マーカー強調する重要語句（原文と完全一致。記事全体で3〜5箇所）"
    )


class ArticleDraft(BaseModel):
    selected_candidate_id: int = Field(description="対応資料のcandidate_idをそのまま返す")
    category: str
    title: str = Field(description="9〜15文字の具体的な日本語大見出し（1行目安）")
    keyfact_col1: str = Field(description="縦書き右列（7〜10文字・漢数字原則）。大見出し・小見出しと語句重複禁止")
    keyfact_col2: str = Field(description="縦書き左列（7〜10文字・漢数字原則）。大見出し・小見出しと語句重複禁止")
    intro_paragraphs: list[ParagraphBlock] = Field(
        min_length=2, max_length=2,
        description="前半本文（必ず2段落・各110〜130文字・計220〜260文字。親記事補足がある場合は第1段落で対象物の正体をわかりやすく解説すること）"
    )
    subhead: str = Field(
        min_length=4, max_length=18,
        description="途中の小見出し（6〜13文字）。大見出し・キーファクトと主要語句や動詞を絶対に被らせないこと"
    )
    detail_paragraphs: list[ParagraphBlock] = Field(
        min_length=1, max_length=2,
        description="後半本文（1〜2段落・計190〜230文字）。具体的な事実・後日談・面白い仮説（あれば）・オチで締める"
    )
    image_matches_article: bool = Field(
        description=(
            "Wikipedia記事本体の実画像や視覚検閲済みの関連実画像がある場合は原則 true（明らかな出版社ロゴ・無関係画像のみ false）。"
            "画像未取得の場合のみ false にする"
        )
    )
    illustration_prompt_en: str = Field(
        default="",
        description=(
            "image_matches_article が false の場合に必須。群衆や複雑な風景は絶対に避け、記事の中心となる『象徴的なモノ・対象物』を"
            "1〜3個だけ大きくシンプルに配置する簡潔な英語描写（15〜35語・文字や数字なし）。"
            "例: 'A cute chubby-cheeked cloth doll with yarn hair and a small paper tag sitting on a simple beige shelf, soft mint green background'"
            "／ 'A glass funnel dripping a single black drop into a beaker next to a small camera on a table, soft sage green background'。"
            "実画像が true の場合は空文字"
        )
    )
    caption: str = Field(
        description=(
            "1行キャプション。記事01は20文字以内、記事02・03は必ず14文字以内。"
            "数字は必ず半角アラビア数字（例:1961年）。本文に出ない人名は入れず体言止め。"
            "AIイラスト（image_matches_article=false）の場合は末尾に『（イラスト）』を付ける"
        )
    )


class MiniTriviaDraft(BaseModel):
    title: str = Field(description="ちょこっと雑学の見出し（7〜13文字）。資料の事実・媒体種別と完全に一致させること")
    text: str = Field(
        description=(
            "読み応えのあるミニ解説（必ず110〜150文字・2〜3文、だ・である調、最低でも95文字以上）。"
            "単なる概要紹介や『独特な世界観が特徴』のような感想文は禁止。必ず『へぇ〜』と驚く具体的な由来・仕組み・意外なオチで締めること。"
            "西暦・年代・数量は半角アラビア数字を使うこと"
        )
    )
    image_matches_article: bool = Field(
        description=(
            "添付された実画像が、書いた豆知識（text）の中心対象と一致していれば true。"
            "無関係な出版社ロゴや別物、画像なしの場合のみ false にする"
        )
    )
    image_caption: str = Field(
        description="画像の短い説明（括弧なしで6〜10文字・半角数字・体言止め。見出し・本文の用語と矛盾させないこと）"
    )
    illustration_prompt_en: str = Field(
        default="",
        description=(
            "image_matches_article が false の場合に必須。豆知識の主役オブジェクト1〜2個だけを簡潔に描く英語プロンプト（12〜30語・文字や群衆なし）。"
            "true なら空文字"
        )
    )


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    mini_trivia: MiniTriviaDraft | None = None
    tomorrow_preview_titles: list[str] = Field(
        min_length=3, max_length=3,
        description="指定された『明日予約3件』それぞれの簡潔で引きの強い予告見出し（各10〜14文字）"
    )


def _make_client(timeout_ms: int = 45_000):
    api_key = os.environ["GEMINI_API_KEY"]
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    except Exception:
        return genai.Client(api_key=api_key)


def _article_char_count(art: ArticleDraft) -> int:
    return sum(len(p.text) for p in art.intro_paragraphs) + sum(len(p.text) for p in art.detail_paragraphs)


def _download_image_part(url: str) -> types.Part | None:
    if not url:
        return None
    for attempt in range(1, 3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code == 200 and len(r.content) < 4_000_000:
                mime = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
                if mime.startswith("image/"):
                    time.sleep(0.3)
                    return types.Part.from_bytes(data=r.content, mime_type=mime)
            print(f"[WARN] 画像プレビューDL失敗 (HTTP {r.status_code} / 試行{attempt}): {url[:80]}", flush=True)
        except Exception as e:
            print(f"[WARN] 画像プレビューDL例外 (試行{attempt}): {e}", flush=True)
        if attempt == 1:
            time.sleep(1.5)
    return None


def _generate_cloudflare_illustration(prompt_en: str, fallback_subject: str) -> str:
    """Cloudflare Workers AI (FLUX.1 [schnell]) 無料枠で平面的なシンプル図解イラストを生成し Data URI で返す"""
    account_id = (os.environ.get("CLOUDFLARE_ACCOUNT_ID") or "").strip()
    api_token = (os.environ.get("CLOUDFLARE_API_TOKEN") or "").strip()
    if not account_id or not api_token:
        print("[WARN] CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN が未設定のためAIイラスト生成をスキップします", flush=True)
        return ""

    base_prompt = (prompt_en or "").strip() or f"A single simple iconic object representing {fallback_subject} centered on a soft pastel background"
    full_prompt = (base_prompt + ILLUSTRATION_STYLE_SUFFIX)[:1900]
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_FLUX_MODEL}"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}

    for attempt in range(1, 3):
        try:
            resp = requests.post(
                url,
                headers=headers,
                json={"prompt": full_prompt, "steps": 4},
                timeout=45,
            )
            if resp.status_code == 200:
                ctype = resp.headers.get("Content-Type", "").lower()
                if "application/json" in ctype:
                    payload = resp.json()
                    b64_img = (payload.get("result") or {}).get("image", "")
                    if b64_img:
                        return f"data:image/jpeg;base64,{b64_img}"
                elif ctype.startswith("image/"):
                    b64_img = base64.b64encode(resp.content).decode("ascii")
                    mime = ctype.split(";")[0].strip()
                    return f"data:{mime};base64,{b64_img}"
            print(f"[WARN] Cloudflareイラスト生成失敗 (HTTP {resp.status_code} / 試行{attempt}): {resp.text[:200]}", flush=True)
        except Exception as e:
            print(f"[WARN] Cloudflareイラスト生成例外 (試行{attempt}): {e}", flush=True)
        if attempt == 1:
            time.sleep(3.0)
    return ""


def _call_gemini_with_fallback(contents, schema, temperature: float = 0.45, timeout_ms: int = 45_000):
    """日次上限モデル自動スキップ＋503一時混雑に対する2ラウンド粘りリトライ"""
    client = _make_client(timeout_ms=timeout_ms)
    last_err = None
    backoff_seconds = [4, 10]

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
                    print(f"[WARN] 原稿生成失敗 (round {round_idx + 1} / {model_name} / 試行{attempt}): {e}", flush=True)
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
                            sleep_for = extract_retry_delay_seconds(err_str, default_sec=15.0)
                            print(f"[INFO] 分次上限(RPM)のため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                            time.sleep(sleep_for)
                            continue
                        break

                    if any(code in err_str for code in RETRYABLE_ERRORS) and attempt < len(backoff_seconds):
                        sleep_for = wait_sec + random.uniform(0.5, 1.5)
                        print(f"[INFO] 一時混雑/エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                        time.sleep(sleep_for)
                        continue
                    break

        remaining_after_round = [m for m in MODELS_TO_TRY if m not in EXHAUSTED_DAILY_MODELS]
        if round_idx == 0 and remaining_after_round:
            print("[INFO] 全稼働モデルで一時失敗したため、15秒待機して2周目の原稿生成リトライを実行します...", flush=True)
            time.sleep(15)
        elif not remaining_after_round:
            break

    raise RuntimeError(f"原稿生成に失敗しました: {last_err}")


def generate_bundle_with_gemini(
    main_candidates: list[dict],
    mini_candidate: dict | None,
    tomorrow_reserved: list[dict],
) -> TriviaBundle:
    lang_map = {
        "ja": "日本語版", "en": "英語版", "fr": "フランス語版",
        "de": "ドイツ語版", "es": "スペイン語版", "it": "イタリア語版"
    }

    prompt_header = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の編集長兼アートディレクターです。\n"
        "提供するWikipedia本文資料（および親記事の補足資料）と、添付する実画像をもとに、正確で読み応えのある新聞原稿を作成してください。\n\n"
        "【厳守ルール】\n"
        "1. **【事実厳守・創作禁止】** 提供された資料に記載のない事実・年号・心情推測は一切書かないこと。\n"
        "2. **【親記事補足がある場合の構成（重要）】** 記事に『前提対象（親記事）の補足資料』が付いている場合（例：『キャベツ畑暴動』に対する『キャベツ畑人形』）、"
        "**必ず第1段落の中で『そもそも中心対象（例：キャベツ畑人形）とは何なのか・なぜ人気だったのか』を補足資料に基づきわかりやすく説明したうえで**、事件や騒動の経緯へ展開すること。\n"
        "3. **【面白い仮説・異説は歓迎】** 資料に「〜とも言われている」「〜という説がある」等の面白い仮説・伝承がある場合は、確実性を明示して取り入れてよい。\n"
        "4. **【数字表記（誤記防止）】** 本文中の西暦・年代・数量（例：`1940年代`、`1983年`、`2000万リットル`）は**必ず半角アラビア数字**を使うこと。縦書きキーファクトのみ漢数字を原則とする。\n"
        "5. **【3アングル原則（重複禁止）】** 各記事で大見出し（title）・キーファクト（col1/col2）・小見出し（subhead）の主要語句や動詞を絶対に被らせないこと。\n"
        "6. **【本編の文字数】** 本編各記事の本文合計文字数は**410〜470文字（最低370文字以上）**にすること。\n"
        "   - `intro_paragraphs`: 2段落合計で220〜250文字（1段落110〜130文字）\n"
        "   - `detail_paragraphs`: 1〜2段落合計で190〜220文字\n"
        "7. **【ちょこっと雑学の品質と文字数（超重要）】** `mini_trivia.text` は必ず**110〜150文字（2〜3文・最低95文字以上）**で書くこと。\n"
        "   - 単なる作品紹介や『独特な世界観が特徴』のような感想文で終わらせず、**必ず『へぇ〜』と驚く具体的な由来・仕組み・意外なオチ**で締めること。\n"
        "   - 見出し・本文・画像キャプションで媒体名（小説／映画等）や用語を絶対に矛盾させないこと。\n"
        "8. **【実画像の優先採用＆平面的シンプルイラストのプロンプト】**\n"
        "   - Wikipedia記事本体や視覚検閲済みの関連実画像がある場合は、原則 `image_matches_article = true` にすること。\n"
        "   - 画像未取得、または明らかなロゴ・無関係画像の場合のみ `image_matches_article = false` にし、`illustration_prompt_en` を書くこと。\n"
        "   - **イラスト構図の絶対ルール**：群衆・暴動・街並みなどのごちゃごちゃした場面は絶対に描かないこと。代わりに**『記事の中心となるモノ・象徴物（親記事補足があればその対象物）』を1〜3個だけ、簡素な平面的図解アイコンのように中央へ大きく描く英語描写**にすること（例：ビール瓶2本とジョッキ1つ、漏斗とカメラ、1体の特徴的な布製人形、灯台のある小さな島など）。\n"
        "9. **【1行キャプション厳守】**\n"
        "   - 本編01は**20文字以内**、本編02・03は**14文字以内**、ちょこっと雑学の `image_caption` は括弧なしで**6〜10文字**。\n"
        "   - 数字は半角アラビア数字、本文に出ない人名は入れず体言止め。AIイラスト時のみ本編末尾に`（イラスト）`を付ける。\n"
        "10. **【明日予告の一致】** `tomorrow_preview_titles` は、最後に示す『明日予約3件』それぞれの内容を正確に表す10〜14文字の見出しにすること。\n\n"
    )

    contents: list = [prompt_header]
    main_dl_flags: list[bool] = []

    for idx, c in enumerate(main_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        cap_limit = "20文字以内" if idx == 1 else "14文字以内（厳守）"
        has_url = bool(c.get("image_url"))
        img_part = _download_image_part(c.get("image_url", "")) if has_url else None
        main_dl_flags.append(img_part is not None)

        focus_hint = f"（特に『{c['subject_focus_ja']}』そのものを1〜2点の簡素な平面オブジェクトとして大きく描くこと）" if c.get("subject_focus_ja") else ""
        if img_part:
            if c.get("image_source_kind") == "related":
                img_status = "事前視覚チェック済みの関連実画像を添付（原則trueとしてそのまま採用し、内容に沿ってcaptionを書くこと）"
            else:
                img_status = "Wikipedia記事本体の実画像を添付（原則trueとしてそのまま採用。明確なロゴや無関係画像のみfalseにしてillustration_prompt_enを書くこと）"
        elif has_url:
            img_status = "実画像URLを取得済み（プレビューDL一時スキップ。原則 image_matches_article=true とし、ファイル名・メタ説明と本文から正確なcaptionを書くこと）"
        else:
            img_status = f"実画像なし（必ず image_matches_article=false とし、illustration_prompt_en に主役のモノ1〜3個だけを簡素な2D平面図解で描く英語プロンプトを書くこと{focus_hint}）"

        parent_block = ""
        if c.get("parent_context_extract"):
            parent_block = (
                f"【前提対象（親記事）の補足資料：{c.get('parent_context_title', '')}】\n"
                f"※第1段落で『{c.get('subject_focus_ja', c.get('parent_context_title', ''))}』とはそもそも何かを必ず解説すること。\n"
                f"{c['parent_context_extract']}\n"
            )

        block = (
            f"=== 本編記事0{idx}（candidate_id: {c['candidate_id']} / キャプション上限: {cap_limit}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"画像状況: {img_status}\n"
            f"画像ファイル名: {c.get('image_file_title', '')}\n"
            f"画像メタ説明: {c.get('image_description', '')}\n"
            f"{parent_block}"
            f"本文資料:\n{c['full_text']}\n"
        )
        contents.append(block)
        if img_part:
            contents.append(f"（↑ 記事0{idx}の掲載実画像。内容に沿って正確にcaptionを書いてください）")
            contents.append(img_part)

    mini_dl_ok = False
    if mini_candidate:
        mini_has_url = bool(mini_candidate.get("image_url"))
        mini_img_part = _download_image_part(mini_candidate.get("image_url", "")) if mini_has_url else None
        mini_dl_ok = mini_img_part is not None

        if mini_img_part:
            mini_img_status = "候補実画像を添付（書いた豆知識の主題と一致すればtrue。無関係なロゴや別物ならfalseにしてillustration_prompt_enを書くこと）"
        elif mini_has_url:
            mini_img_status = "実画像URLを取得済み（プレビューDL一時スキップ。原則 image_matches_article=true とし、ファイル名・メタ説明に沿ってimage_captionを書くこと）"
        else:
            mini_img_status = "実画像なし（必ず image_matches_article=false とし、illustration_prompt_en に主役のモノ1〜2個だけを簡素な2D平面図解で描く英語プロンプトを書くこと）"

        contents.append(
            f"=== ちょこっと雑学（mini_trivia：必ず110〜150文字・2〜3文で、明確なオチ・意外な事実を入れて書くこと） ===\n"
            f"記事名: {mini_candidate['effective_title']}\n"
            f"画像状況: {mini_img_status}\n"
            f"画像ファイル名: {mini_candidate.get('image_file_title', '')}\n"
            f"画像メタ説明: {mini_candidate.get('image_description', '')}\n"
            f"本文資料:\n{mini_candidate['full_text'][:1800]}\n"
        )
        if mini_img_part:
            contents.append("（↑ ちょこっと雑学の候補画像）")
            contents.append(mini_img_part)

    tm_lines = [
        f"- 予約{i}: [{t.get('effective_lang', t['lang'])}] {t.get('effective_title', t['wiki_title'])}（抜粋: {(t.get('full_text') or t.get('extract', ''))[:150]}）"
        for i, t in enumerate(tomorrow_reserved, 1)
    ]
    contents.append("=== 明日予約3件（tomorrow_preview_titles は必ずこの3件に対応させること） ===\n" + "\n".join(tm_lines))

    time.sleep(1.0)
    bundle = _call_gemini_with_fallback(contents, TriviaBundle, temperature=0.45, timeout_ms=45_000)

    def _apply_real_image_guard(b: TriviaBundle):
        for art, cand, dl_ok in zip(b.articles, main_candidates, main_dl_flags):
            if cand.get("image_url") and not dl_ok:
                art.image_matches_article = True
                art.illustration_prompt_en = ""
                art.caption = art.caption.replace("（イラスト）", "").strip()
        if mini_candidate and b.mini_trivia:
            if mini_candidate.get("image_url") and not mini_dl_ok:
                b.mini_trivia.image_matches_article = True
                b.mini_trivia.illustration_prompt_en = ""

    _apply_real_image_guard(bundle)

    lengths = [_article_char_count(a) for a in bundle.articles]
    cap_lens = [len(a.caption) for a in bundle.articles]
    mini_len = len(bundle.mini_trivia.text) if bundle.mini_trivia else 0
    match_flags = [a.image_matches_article for a in bundle.articles]
    diff = max(lengths) - min(lengths)
    print(
        f"[INFO] 原稿生成(1回目)完了（本文: {lengths} / 最大差: {diff}字 / ちょこっと: {mini_len}字 / キャプション: {cap_lens} / 実画像採用: {match_flags}）",
        flush=True,
    )

    # 選択肢2.A：本文不足・ちょこっと不足・極端なキャプション暴走など重大な欠陥のみ自動修正リトライ
    issues = []
    for idx, (art, ln, cln) in enumerate(zip(bundle.articles, lengths, cap_lens), 1):
        if ln < MIN_ARTICLE_CHARS:
            issues.append(f"- 記事0{idx}の本文が{ln}文字と不足しています。資料の具体的な事実・経緯を補い410〜450文字にしてください。")
        retry_cap_limit = MAX_TOP_CAPTION_RETRY_LEN if idx == 1 else MAX_BOTTOM_CAPTION_RETRY_LEN
        if cln > retry_cap_limit:
            target_cap = 20 if idx == 1 else 14
            issues.append(
                f"- 記事0{idx}のcaption「{art.caption}」({cln}文字)が大幅に長すぎます。"
                f"半角数字を使い**{target_cap}文字以内**の簡潔な体言止めにしてください。"
            )
    if diff > MAX_CHAR_DIFF:
        issues.append(f"- 3記事の文字数差が{diff}文字です。全記事400〜450文字に揃えてください。")
    if mini_candidate and bundle.mini_trivia and mini_len < MIN_MINI_CHARS:
        issues.append(
            f"- ちょこっと雑学（mini_trivia.text）が現在 {mini_len}文字 と短すぎます。"
            f"資料にある由来・具体的な特徴・意外なオチを補って、必ず **115〜145文字（2〜3文）** に増やしてください。"
        )

    if issues:
        contents.append("【修正指示（該当箇所を必ず直して再出力）】\n" + "\n".join(issues))
        print("[INFO] 重大な文字数・キャプション基準未達のため、自動修正リトライを実行します...", flush=True)
        time.sleep(2.0)
        try:
            bundle_retry = _call_gemini_with_fallback(contents, TriviaBundle, temperature=0.4, timeout_ms=45_000)
            _apply_real_image_guard(bundle_retry)
            retry_lens = [_article_char_count(a) for a in bundle_retry.articles]
            retry_caps = [len(a.caption) for a in bundle_retry.articles]
            retry_mini_len = len(bundle_retry.mini_trivia.text) if bundle_retry.mini_trivia else 0
            print(
                f"[INFO] 原稿生成(リトライ)完了（本文: {retry_lens} / ちょこっと: {retry_mini_len}字 / キャプション: {retry_caps}）",
                flush=True,
            )
            if min(retry_lens) >= min(lengths) - 20 and retry_mini_len >= mini_len:
                bundle = bundle_retry
        except Exception as e:
            print(f"[WARN] 自動修正リトライに失敗したため、1回目の完成原稿をそのまま採用して続行します: {e}", flush=True)

    # 最終段階：実画像がない・不一致の項目のみ Cloudflare Workers AI で平面シンプル図解イラストを生成
    for idx, (art, cand) in enumerate(zip(bundle.articles, main_candidates), 1):
        need_illus = (not cand.get("image_url")) or (not art.image_matches_article)
        if need_illus:
            print(f"[INFO] 記事0{idx}の2Dフラット図解イラストをCloudflare Workers AIで生成中...", flush=True)
            fallback_subj = cand.get("parent_en_query") or cand["effective_title"]
            data_uri = _generate_cloudflare_illustration(art.illustration_prompt_en, fallback_subj)
            if data_uri:
                cand["generated_image_data_uri"] = data_uri
                cand["image_source_kind"] = "illustration"
                print(f"[INFO] 記事0{idx}のAIイラスト生成完了", flush=True)

    if mini_candidate and bundle.mini_trivia:
        m = bundle.mini_trivia
        mini_need_illus = (not mini_candidate.get("image_url")) or (not m.image_matches_article)
        if mini_need_illus:
            print("[INFO] ちょこっと雑学の2Dフラット図解イラストをCloudflare Workers AIで生成中...", flush=True)
            data_uri = _generate_cloudflare_illustration(m.illustration_prompt_en, mini_candidate["effective_title"])
            if data_uri:
                mini_candidate["generated_image_data_uri"] = data_uri
                mini_candidate["image_source_kind"] = "illustration"
                print("[INFO] ちょこっと雑学のAIイラスト生成完了", flush=True)

    return bundle
