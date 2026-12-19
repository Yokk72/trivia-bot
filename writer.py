import os
import time
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
MIN_ARTICLE_CHARS = 340
MAX_CHAR_DIFF = 90
HEADERS = {"User-Agent": "TriviaMorningBot/5.3 (https://github.com/; contact@example.com)"}


class ParagraphBlock(BaseModel):
    text: str = Field(description="だ・である調のプレーンテキスト段落")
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
        description="前半本文（必ず2段落・計210〜250文字）"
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
        description="添付された実画像に写っている内容（写真/地図/肖像/記録画など）を正確に説明する短いキャプション（12〜26文字）"
    )


class MiniTriviaDraft(BaseModel):
    title: str = Field(description="ちょこっと雑学の見出し（8〜15文字）")
    text: str = Field(description="だ・である調で簡潔にまとめた解説（75〜115文字）。資料の事実のみ記述")


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    mini_trivia: MiniTriviaDraft | None = None
    tomorrow_preview_titles: list[str] = Field(
        min_length=3, max_length=3,
        description="指定された『明日予約3件』それぞれの簡潔で引きの強い予告見出し（各10〜14文字）"
    )


def _article_char_count(art: ArticleDraft) -> int:
    return sum(len(p.text) for p in art.intro_paragraphs) + sum(len(p.text) for p in art.detail_paragraphs)


def _download_image_part(url: str) -> types.Part | None:
    """実画像をGeminiに見せて誤キャプションを防ぐ（無料枠でそのまま動作）"""
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200 and len(r.content) < 4_000_000:
            mime = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
            if mime.startswith("image/"):
                return types.Part.from_bytes(data=r.content, mime_type=mime)
    except Exception:
        pass
    return None


def _call_writer_api(contents: list, temperature: float = 0.45) -> TriviaBundle:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_err = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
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
                return resp.parsed
            except Exception as e:
                err_str = str(e)
                print(f"[WARN] 原稿生成失敗 ({model_name} / 試行{attempt + 1}): {e}")
                last_err = e
                if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt == 0:
                    time.sleep(15)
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
        "1. **【事実厳守・創作禁止】** 提供されたWikipedia本文資料に記載のない事実・年号・心情推測（「嬉しそうに」「静かに」「〜の愚を避けて」等）は一切書かないこと。\n"
        "2. **【面白い仮説・異説は歓迎】** 本文資料に「〜とも言われている」「〜という説がある」「〜と伝わる」といった面白い仮説や伝承が書かれている場合は、確実性を明示したうえで積極的に取り入れてよい。\n"
        "3. **【3アングル原則（重複禁止）】** 各記事で以下の3つの切り口・主要語句・動詞を**絶対に被らせない**こと。\n"
        "   - 大見出し（title）：記事全体の象徴的なフック（9〜15文字）\n"
        "   - キーファクト（col1/col2）：大見出しとは別の意外な数値・ギャップ（例：大見出しが「砲弾を運んだ兵隊ヒグマ」なら、キーファクトは「階級は正式な伍長／好物はビールと煙草」のように別角度にする）\n"
        "   - 小見出し（subhead）：後半の転機・後日談・別の側面（6〜13文字）\n"
        "4. **【文字数厳守】** 本編各記事の本文合計文字数は必ず**400〜480文字（最低360文字以上）**にすること。\n"
        "   - `intro_paragraphs`: 必ず2段落（各105〜130文字）\n"
        "   - `subhead`: 途中に必ず1つ\n"
        "   - `detail_paragraphs`: 1〜2段落（計190〜230文字）\n"
        "5. **【画像キャプションの正確性】** 各記事に添付した実画像とファイル名・説明文を見て、実際に写っているもの（写真・地図・図版・肖像など）を正確に記述すること。本文内容から想像で誤ったキャプションを書かないこと。外部参考画像の場合は末尾に『（参考写真）』を付けること。\n"
        "6. **【明日予告の一致】** `tomorrow_preview_titles` は、最後に示す『明日予約3件』それぞれの内容を正確に表す10〜14文字の見出しにすること（架空の別テーマを作らないこと）。\n\n"
    )

    contents: list = [prompt_header]

    for idx, c in enumerate(main_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        img_kind = "外部検索の参考写真" if c.get("is_external_image") else "Wikipedia記事内の実画像"
        block = (
            f"=== 本編記事0{idx}（candidate_id: {c['candidate_id']}） ===\n"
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
            contents.append(f"（↑ 記事0{idx}の実際の掲載画像です。この画像の内容に沿ってcaptionを書いてください）")
            contents.append(img_part)

    if mini_candidate:
        contents.append(
            f"=== ちょこっと雑学（mini_trivia） ===\n"
            f"記事名: {mini_candidate['effective_title']}\n"
            f"本文資料:\n{mini_candidate['full_text'][:1800]}\n"
        )

    tm_lines = [
        f"- 予約{i}: [{t['lang']}] {t['wiki_title']}（抜粋: {t['extract'][:140]}）"
        for i, t in enumerate(tomorrow_reserved, 1)
    ]
    contents.append("=== 明日予約3件（tomorrow_preview_titles は必ずこの3件に対応させること） ===\n" + "\n".join(tm_lines))

    time.sleep(3)
    bundle = _call_writer_api(contents, temperature=0.45)
    lengths = [_article_char_count(a) for a in bundle.articles]
    diff = max(lengths) - min(lengths)
    print(f"[INFO] 原稿生成(1回目)完了（本文文字数: {lengths} / 最大差: {diff}文字）")

    if min(lengths) < MIN_ARTICLE_CHARS or diff > MAX_CHAR_DIFF:
        issues = []
        for idx, (art, ln) in enumerate(zip(bundle.articles, lengths), 1):
            if ln < MIN_ARTICLE_CHARS:
                issues.append(f"- 記事0{idx}は現在{ln}文字です。資料の具体的な事実・仮説・経緯を補い410〜450文字にしてください。")
        if diff > MAX_CHAR_DIFF:
            issues.append(f"- 3記事の文字数差が{diff}文字です。全記事400〜450文字に揃えてください。")
        contents.append("【加筆修正指示】\n" + "\n".join(issues))
        print("[INFO] 文字数基準未達のため、加筆リトライを実行します...")
        time.sleep(5)
        bundle_retry = _call_writer_api(contents, temperature=0.4)
        retry_lens = [_article_char_count(a) for a in bundle_retry.articles]
        print(f"[INFO] 原稿生成(リトライ)完了（本文文字数: {retry_lens}）")
        if min(retry_lens) >= min(lengths):
            bundle = bundle_retry

    return bundle
