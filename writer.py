import os
import random
import time
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
RETRYABLE_ERRORS = (
    "429", "500", "502", "503", "504",
    "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"
)
MIN_ARTICLE_CHARS = 350
MAX_CHAR_DIFF = 90
MAX_TOP_CAPTION_LEN = 22
MAX_BOTTOM_CAPTION_LEN = 15
HEADERS = {"User-Agent": "TriviaMorningBot/5.6 (https://github.com/; contact@example.com)"}


class ParagraphBlock(BaseModel):
    text: str = Field(description="だ・である調のプレーンテキスト段落（1段落110〜135文字目安）")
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
        description="前半本文（必ず2段落・各110〜130文字・計220〜260文字）"
    )
    subhead: str = Field(
        min_length=4, max_length=18,
        description="途中の小見出し（6〜13文字）。大見出し・キーファクトと主要語句や動詞を絶対に被らせないこと"
    )
    detail_paragraphs: list[ParagraphBlock] = Field(
        min_length=1, max_length=2,
        description="後半本文（1〜2段落・計190〜230文字）。具体的な事実・後日談・面白い仮説（あれば）・オチで締める"
    )
    caption: str = Field(
        description=(
            "添付画像の簡潔な1行キャプション。記事01は20文字以内、記事02・03は必ず14文字以内。"
            "数字は必ず半角アラビア数字（例:1961年）。本文に出ない人名は入れず体言止めで短く書く"
        )
    )


class MiniTriviaDraft(BaseModel):
    title: str = Field(description="ちょこっと雑学の見出し（7〜13文字）")
    text: str = Field(
        description="ひとことで『へぇ〜』と終わる短い豆知識（50〜85文字・1〜2文、だ・である調）。資料の事実のみ記述"
    )


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    mini_trivia: MiniTriviaDraft | None = None
    tomorrow_preview_titles: list[str] = Field(
        min_length=3, max_length=3,
        description="指定された『明日予約3件』それぞれの簡潔で引きの強い予告見出し（各10〜14文字）"
    )


def _make_client(timeout_ms: int = 90_000):
    api_key = os.environ["GEMINI_API_KEY"]
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    except Exception:
        return genai.Client(api_key=api_key)


def _article_char_count(art: ArticleDraft) -> int:
    return sum(len(p.text) for p in art.intro_paragraphs) + sum(len(p.text) for p in art.detail_paragraphs)


def _download_image_part(url: str) -> types.Part | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200 and len(r.content) < 4_000_000:
            mime = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
            if mime.startswith("image/"):
                return types.Part.from_bytes(data=r.content, mime_type=mime)
    except Exception:
        pass
    return None


def _call_writer_api(contents: list, temperature: float = 0.45) -> TriviaBundle:
    client = _make_client(timeout_ms=90_000)
    last_err = None
    backoff_seconds = [4, 10]

    for model_name in MODELS_TO_TRY:
        for attempt, wait_sec in enumerate(backoff_seconds, start=1):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TriviaBundle,
                        temperature=temperature,
                    ),
                )
                if resp.parsed is not None:
                    return resp.parsed
                raise RuntimeError("response.parsed が None でした")
            except Exception as e:
                err_str = str(e)
                print(f"[WARN] 原稿生成失敗 ({model_name} / 試行{attempt}): {e}", flush=True)
                last_err = e
                if any(code in err_str for code in RETRYABLE_ERRORS) and attempt < len(backoff_seconds):
                    sleep_for = wait_sec + random.uniform(0.5, 1.5)
                    print(f"[INFO] 一時エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                    time.sleep(sleep_for)
                    continue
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
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の編集長です。\n"
        "提供するWikipedia本文資料と、実際に添付する画像をもとに、正確で読み応えのある新聞原稿を作成してください。\n\n"
        "【厳守ルール】\n"
        "1. **【事実厳守・創作禁止】** 提供されたWikipedia本文資料に記載のない事実・年号・心情推測は一切書かないこと。\n"
        "2. **【面白い仮説・異説は歓迎】** 本文資料に「〜とも言われている」「〜という説がある」「〜と伝わる」といった面白い仮説や伝承が書かれている場合は、確実性を明示したうえで積極的に取り入れてよい。\n"
        "3. **【3アングル原則（重複禁止）】** 各記事で大見出し（title）・キーファクト（col1/col2）・小見出し（subhead）の主要語句や動詞を絶対に被らせないこと。\n"
        "4. **【文字数を1回目で必ず満たす】** 本編各記事の本文合計文字数は必ず**410〜470文字（最低370文字以上）**にすること。\n"
        "   - `intro_paragraphs`: 2段落合計で220〜250文字（1段落あたり110〜130文字）\n"
        "   - `detail_paragraphs`: 1〜2段落合計で190〜220文字\n"
        "5. **【ちょこっと雑学】** `mini_trivia` は長い物語にせず、ひとことで「へぇ〜」と終わる**50〜85文字（1〜2文）**の軽い豆知識にまとめること。\n"
        "6. **【1行キャプション厳守（超重要）】** 各記事の添付画像を見て正確に、かつ**必ず1行で収まる短さ**で書くこと。\n"
        "   - **文字数上限**：記事01（上段）は**20文字以内**、記事02・03（下段）は**必ず14文字以内**。\n"
        "   - **短縮ルール**：①数字は漢数字ではなく必ず**半角アラビア数字**（例: `1961年`）にする。②**本文に登場しない人名・著者名・細かな固有名詞は省く**。③「〜された」「〜の様子」等を削り、短い体言止めにする。\n"
        "   - **良い例**：`1961年撮影のテネレの木`（12字）／`過食症を記した医学論文`（11字）／`支えられ歩く優勝者ヒックス`（13字）\n"
        "   - **悪い例**：`一九六一年に撮影された生前のテネレの木`（長すぎ・漢数字）／`ペルシー男爵が著した過食症に関する医学論文の挿絵`（本文にない人名・長すぎ）\n"
        "   - 外部参考画像の場合は末尾に`（参考）`と短く添えること（含めて上限内）。\n"
        "7. **【明日予告の一致】** `tomorrow_preview_titles` は、最後に示す『明日予約3件』それぞれの内容を正確に表す10〜14文字の見出しにすること。\n\n"
    )

    contents: list = [prompt_header]

    for idx, c in enumerate(main_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        img_kind = "外部検索の参考写真（キャプション末尾に『（参考）』）" if c.get("is_external_image") else "Wikipedia記事内の実画像"
        cap_limit = "20文字以内" if idx == 1 else "14文字以内（厳守）"
        block = (
            f"=== 本編記事0{idx}（candidate_id: {c['candidate_id']} / キャプション上限: {cap_limit}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"画像区分: {img_kind}\n"
            f"画像ファイル名: {c.get('image_file_title', '')}\n"
            f"画像メタ説明: {c.get('image_description', '')}\n"
            f"本文資料:\n{c['full_text']}\n"
        )
        contents.append(block)
        img_part = _download_image_part(c["image_url"])
        if img_part:
            contents.append(f"（↑ 記事0{idx}の実際の掲載画像。{cap_limit}で正確にcaptionを書いてください）")
            contents.append(img_part)

    if mini_candidate:
        contents.append(
            f"=== ちょこっと雑学（mini_trivia：50〜85文字・1〜2文のひとこと豆知識） ===\n"
            f"記事名: {mini_candidate['effective_title']}\n"
            f"本文資料:\n{mini_candidate['full_text'][:1200]}\n"
        )

    tm_lines = [
        f"- 予約{i}: [{t['lang']}] {t['wiki_title']}（抜粋: {t['extract'][:140]}）"
        for i, t in enumerate(tomorrow_reserved, 1)
    ]
    contents.append("=== 明日予約3件（tomorrow_preview_titles は必ずこの3件に対応させること） ===\n" + "\n".join(tm_lines))

    time.sleep(1.5)
    bundle = _call_writer_api(contents, temperature=0.45)
    lengths = [_article_char_count(a) for a in bundle.articles]
    cap_lens = [len(a.caption) for a in bundle.articles]
    diff = max(lengths) - min(lengths)
    print(f"[INFO] 原稿生成(1回目)完了（本文文字数: {lengths} / 最大差: {diff}字 / キャプション長: {cap_lens}）", flush=True)

    # 本文文字数またはキャプション長が基準未達なら最大1回だけ修正リトライ
    issues = []
    for idx, (art, ln, cln) in enumerate(zip(bundle.articles, lengths, cap_lens), 1):
        if ln < MIN_ARTICLE_CHARS:
            issues.append(f"- 記事0{idx}の本文が{ln}文字と不足しています。資料の具体的な事実・経緯を補い410〜450文字にしてください。")
        limit = MAX_TOP_CAPTION_LEN if idx == 1 else MAX_BOTTOM_CAPTION_LEN
        if cln > limit:
            issues.append(
                f"- 記事0{idx}のcaption「{art.caption}」({cln}文字)が長すぎます。"
                f"半角数字を使い、本文にない人名や冗長表現を削って**{limit - 1}文字以内**の簡潔な体言止めにしてください。"
            )
    if diff > MAX_CHAR_DIFF:
        issues.append(f"- 3記事の文字数差が{diff}文字です。全記事400〜450文字に揃えてください。")

    if issues:
        contents.append("【修正指示（該当箇所を必ず直して再出力）】\n" + "\n".join(issues))
        print("[INFO] 文字数・キャプション基準未達のため、自動修正リトライを実行します...", flush=True)
        time.sleep(2.5)
        bundle_retry = _call_writer_api(contents, temperature=0.4)
        retry_lens = [_article_char_count(a) for a in bundle_retry.articles]
        retry_caps = [len(a.caption) for a in bundle_retry.articles]
        print(f"[INFO] 原稿生成(リトライ)完了（本文文字数: {retry_lens} / キャプション長: {retry_caps}）", flush=True)
        # 本文の下限が悪化していない、またはキャプションが改善していれば採用
        if min(retry_lens) >= min(lengths) - 15:
            bundle = bundle_retry

    return bundle
