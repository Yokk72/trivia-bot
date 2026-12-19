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
HEADERS = {"User-Agent": "TriviaMorningBot/6.0 (https://github.com/; contact@example.com)"}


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
    image_matches_article: bool = Field(
        description=(
            "添付された実画像がこの記事の主題・登場物・場所と本当に一致していれば true。"
            "画像が未添付、無関係な写真・単なるロゴ・別物・文脈不明な写真なら必ず false にする"
        )
    )
    svg_illustration: str = Field(
        default="",
        description=(
            "image_matches_article が false の場合に必須。記事の象徴的な場面やモノを描くレトロ新聞風フラット／版画調の"
            "完全な <svg viewBox='0 0 400 280' xmlns='http://www.w3.org/2000/svg'>...</svg> コード。"
            "<text>タグは一切使わず図形(rect/circle/ellipse/path/polygon/line)だけで描く。実画像が true の場合は空文字"
        )
    )
    caption: str = Field(
        description=(
            "1行キャプション。記事01は20文字以内、記事02・03は必ず14文字以内。"
            "数字は必ず半角アラビア数字（例:1961年）。本文に出ない人名は入れず体言止め。"
            "SVG挿絵（image_matches_article=false）の場合は末尾に『（挿絵）』を付ける"
        )
    )


class MiniTriviaDraft(BaseModel):
    title: str = Field(description="ちょこっと雑学の見出し（7〜13文字）")
    text: str = Field(
        description="ひとことで『へぇ〜』と終わる短い豆知識（50〜85文字・1〜2文、だ・である調）。資料の事実のみ記述"
    )
    image_matches_article: bool = Field(
        description=(
            "添付された実画像が、書いた豆知識（text）の中心対象そのものを正しく写していれば true。"
            "例：文章が『ピカソの絵』の話なのに画像がただの出版社の別マーク等なら必ず false にする"
        )
    )
    image_caption: str = Field(
        description="画像の短い説明（括弧なしで6〜10文字・半角数字・体言止め。SVG挿絵時は例：『中世の裁判の挿絵』）"
    )
    svg_illustration: str = Field(
        default="",
        description=(
            "image_matches_article が false の場合に必須。豆知識の主題を描くレトロ新聞風"
            "<svg viewBox='0 0 260 185' xmlns='http://www.w3.org/2000/svg'>...</svg> コード（<text>タグ禁止）。trueなら空文字"
        )
    )


class SvgOnlyResult(BaseModel):
    svg_code: str = Field(description="<svg viewBox='...' xmlns='http://www.w3.org/2000/svg'>...</svg> の完全なSVG文字列（<text>禁止）")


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


def _is_valid_svg(svg_text: str) -> bool:
    if not svg_text:
        return False
    low = svg_text.lower()
    return "<svg" in low and "</svg>" in low and len(svg_text.strip()) >= 80


def _download_image_part(url: str) -> types.Part | None:
    if not url:
        return None
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200 and len(r.content) < 4_000_000:
            mime = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
            if mime.startswith("image/"):
                return types.Part.from_bytes(data=r.content, mime_type=mime)
    except Exception:
        pass
    return None


def _call_gemini_with_fallback(contents, schema, temperature: float = 0.45, timeout_ms: int = 45_000):
    """45秒タイムアウト＋504時は即フォールバックし、長時間ハングを防止"""
    client = _make_client(timeout_ms=timeout_ms)
    last_err = None

    for model_name in MODELS_TO_TRY:
        for attempt in range(1, 3):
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
                print(f"[WARN] 原稿生成失敗 ({model_name} / 試行{attempt}): {e}", flush=True)
                last_err = e
                # 504タイムアウト時は同モデルで粘らず即座に高速な次モデルへ切替
                if "504" in err_str or "DEADLINE_EXCEEDED" in err_str:
                    break
                if any(code in err_str for code in RETRYABLE_ERRORS) and attempt == 1:
                    sleep_for = 3.0 + random.uniform(0.3, 1.0)
                    print(f"[INFO] 一時エラーのため {sleep_for:.1f}秒待機して再試行します...", flush=True)
                    time.sleep(sleep_for)
                    continue
                break
    raise RuntimeError(f"原稿生成に失敗しました: {last_err}")


def _generate_fallback_svg(title: str, summary: str, vb_w: int, vb_h: int) -> str:
    """SVG生成が漏れた場合のみ呼ぶ軽量フォールバック"""
    prompt = (
        f"レトロな日本の新聞1面（クリーム紙 #F6F0E3・墨色 #302D27）に載せる挿絵SVGを1点描いてください。\n"
        f"題材: {title}\n概要: {summary[:220]}\n"
        f"条件:\n"
        f"- ルートは <svg viewBox='0 0 {vb_w} {vb_h}' xmlns='http://www.w3.org/2000/svg'> で始めること。\n"
        f"- 背景矩形(#EFE6D2)の上に、墨色(#302D27)・セピア(#6B6150 / #B9AB8C)・差し色(#B86B43 / #5C7366)で情景や象徴物を分かりやすく構成すること。\n"
        f"- 文字化け防止のため <text> タグは一切使用禁止。\n"
    )
    try:
        res = _call_gemini_with_fallback(prompt, SvgOnlyResult, temperature=0.5, timeout_ms=30_000)
        if _is_valid_svg(res.svg_code):
            return res.svg_code
    except Exception as e:
        print(f"[WARN] フォールバックSVG生成失敗: {e}", flush=True)
    return ""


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
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の編集長兼イラストディレクターです。\n"
        "提供するWikipedia本文資料と、実際に添付する画像をもとに、正確で読み応えのある新聞原稿を作成してください。\n\n"
        "【厳守ルール】\n"
        "1. **【事実厳守・創作禁止】** 提供されたWikipedia本文資料に記載のない事実・年号・心情推測は一切書かないこと。\n"
        "2. **【面白い仮説・異説は歓迎】** 本文資料に「〜とも言われている」「〜という説がある」「〜と伝わる」といった面白い仮説や伝承が書かれている場合は、確実性を明示したうえで積極的に取り入れてよい。\n"
        "3. **【3アングル原則（重複禁止）】** 各記事で大見出し（title）・キーファクト（col1/col2）・小見出し（subhead）の主要語句や動詞を絶対に被らせないこと。\n"
        "4. **【文字数】** 本編各記事の本文合計文字数は**410〜470文字（最低370文字以上）**にすること。\n"
        "   - `intro_paragraphs`: 2段落合計で220〜250文字（1段落110〜130文字）\n"
        "   - `detail_paragraphs`: 1〜2段落合計で190〜220文字\n"
        "5. **【ちょこっと雑学】** `mini_trivia` は長い物語にせず、ひとことで「へぇ〜」と終わる**50〜85文字（1〜2文）**にまとめること。\n"
        "6. **【画像の厳格な一致判定＆新聞風SVG挿絵（超重要）】**\n"
        "   - 本編01〜03およびちょこっと雑学それぞれについて、添付画像が「記事や豆知識の主題そのもの」を正しく表しているか厳格にチェックすること。\n"
        "   - **無関係な写真・単なる出版社ロゴ・別作品・意味の分からない写真・画像未添付**の場合は、ためらわず `image_matches_article = false` にすること。\n"
        "   - `image_matches_article = false` にした項目では、必ず **`svg_illustration`** に新聞紙面（`#F6F0E3`）に馴染む**レトロな版画／フラット調のSVGイラスト**を描くこと。\n"
        "   - SVG描画ルール：背景 `#EFE6D2`、線・陰影 `#302D27` / `#5C5346` / `#B9AB8C`、落ち着いた差し色（`#B86B43` や `#5C7366` 等）を使い、対象物や場面がひと目で伝わる10〜25個程度の図形パスで構成する。**`<text>`タグは文字化けするため絶対に使わないこと。**\n"
        "7. **【1行キャプション厳守】**\n"
        "   - 本編01は**20文字以内**、本編02・03は**14文字以内**、ちょこっと雑学の `image_caption` は括弧なしで**6〜10文字**。\n"
        "   - 数字は必ず**半角アラビア数字**（例: `1961年`）、本文に出ない人名は入れず体言止めにする。\n"
        "   - 本編でSVG挿絵（`image_matches_article=false`）を使う場合は、キャプション末尾に`（挿絵）`を付ける（含めて上限内）。\n"
        "8. **【明日予告の一致】** `tomorrow_preview_titles` は、最後に示す『明日予約3件』それぞれの内容を正確に表す10〜14文字の見出しにすること。\n\n"
    )

    contents: list = [prompt_header]

    for idx, c in enumerate(main_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        cap_limit = "20文字以内" if idx == 1 else "14文字以内（厳守）"
        img_part = _download_image_part(c.get("image_url", ""))
        img_status = (
            "Wikipedia/Commonsの実画像を添付（記事内容と本当に一致しているか厳格に判定し、無関係ならfalseにしてSVG挿絵を描くこと）"
            if img_part else
            "実画像なし（必ず image_matches_article=false にして、新聞風SVG挿絵 viewBox='0 0 400 280' を描くこと）"
        )
        block = (
            f"=== 本編記事0{idx}（candidate_id: {c['candidate_id']} / キャプション上限: {cap_limit}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"画像状況: {img_status}\n"
            f"画像ファイル名: {c.get('image_file_title', '')}\n"
            f"画像メタ説明: {c.get('image_description', '')}\n"
            f"本文資料:\n{c['full_text']}\n"
        )
        contents.append(block)
        if img_part:
            contents.append(f"（↑ 記事0{idx}の候補画像。内容と一致すればtrue、無関係・別物ならfalseにしてSVG挿絵を描画）")
            contents.append(img_part)

    if mini_candidate:
        mini_img_part = _download_image_part(mini_candidate.get("image_url", ""))
        mini_img_status = (
            "候補画像を添付（書いた豆知識の主題と本当に一致するか厳格判定。無関係なロゴや別物なら必ずfalseにしてSVG挿絵 viewBox='0 0 260 185' を描くこと）"
            if mini_img_part else
            "実画像なし（必ず image_matches_article=false にしてSVG挿絵 viewBox='0 0 260 185' を描くこと）"
        )
        contents.append(
            f"=== ちょこっと雑学（mini_trivia：50〜85文字・1〜2文のひとこと豆知識） ===\n"
            f"記事名: {mini_candidate['effective_title']}\n"
            f"画像状況: {mini_img_status}\n"
            f"画像ファイル名: {mini_candidate.get('image_file_title', '')}\n"
            f"画像メタ説明: {mini_candidate.get('image_description', '')}\n"
            f"本文資料:\n{mini_candidate['full_text'][:1200]}\n"
        )
        if mini_img_part:
            contents.append("（↑ ちょこっと雑学の候補画像。本文で触れる対象そのものでなければ必ずfalseにしてSVG挿絵を描画）")
            contents.append(mini_img_part)

    tm_lines = [
        f"- 予約{i}: [{t.get('effective_lang', t['lang'])}] {t.get('effective_title', t['wiki_title'])}（抜粋: {(t.get('full_text') or t.get('extract', ''))[:150]}）"
        for i, t in enumerate(tomorrow_reserved, 1)
    ]
    contents.append("=== 明日予約3件（tomorrow_preview_titles は必ずこの3件に対応させること） ===\n" + "\n".join(tm_lines))

    time.sleep(1.0)
    bundle = _call_gemini_with_fallback(contents, TriviaBundle, temperature=0.45, timeout_ms=45_000)
    lengths = [_article_char_count(a) for a in bundle.articles]
    cap_lens = [len(a.caption) for a in bundle.articles]
    match_flags = [a.image_matches_article for a in bundle.articles]
    diff = max(lengths) - min(lengths)
    print(
        f"[INFO] 原稿生成(1回目)完了（本文文字数: {lengths} / 最大差: {diff}字 / キャプション長: {cap_lens} / 画像一致: {match_flags}）",
        flush=True,
    )

    # 本文文字数またはキャプション長が基準未達なら最大1回だけ修正リトライ
    issues = []
    for idx, (art, ln, cln) in enumerate(zip(bundle.articles, lengths, cap_lens), 1):
        if ln < MIN_ARTICLE_CHARS:
            issues.append(f"- 記事0{idx}の本文が{ln}文字と不足しています。資料の具体的な事実・経緯を補い410〜450文字にしてください。")
        limit = MAX_TOP_CAPTION_LEN if idx == 1 else MAX_BOTTOM_CAPTION_LEN
        if cln > limit:
            issues.append(
                f"- 記事0{idx}のcaption「{art.caption}」({cln}文字)が長すぎます。"
                f"半角数字を使い**{limit - 1}文字以内**の簡潔な体言止めにしてください。"
            )
    if diff > MAX_CHAR_DIFF:
        issues.append(f"- 3記事の文字数差が{diff}文字です。全記事400〜450文字に揃えてください。")

    if issues:
        contents.append("【修正指示（該当箇所を必ず直して再出力）】\n" + "\n".join(issues))
        print("[INFO] 文字数・キャプション基準未達のため、自動修正リトライを実行します...", flush=True)
        time.sleep(2.0)
        bundle_retry = _call_gemini_with_fallback(contents, TriviaBundle, temperature=0.4, timeout_ms=45_000)
        retry_lens = [_article_char_count(a) for a in bundle_retry.articles]
        retry_caps = [len(a.caption) for a in bundle_retry.articles]
        print(f"[INFO] 原稿生成(リトライ)完了（本文文字数: {retry_lens} / キャプション長: {retry_caps}）", flush=True)
        if min(retry_lens) >= min(lengths) - 15:
            bundle = bundle_retry

    # 安全網：SVGが必要な項目でSVGが未生成／不完全なら軽量フォールバックで確実に補完
    for idx, (art, cand) in enumerate(zip(bundle.articles, main_candidates), 1):
        need_svg = (not cand.get("image_url")) or (not art.image_matches_article)
        if need_svg and not _is_valid_svg(art.svg_illustration):
            print(f"[INFO] 記事0{idx}の新聞風SVG挿絵を補完生成します...", flush=True)
            art.svg_illustration = _generate_fallback_svg(art.title, cand["full_text"], 400, 280)

    if mini_candidate and bundle.mini_trivia:
        m = bundle.mini_trivia
        mini_need_svg = (not mini_candidate.get("image_url")) or (not m.image_matches_article)
        if mini_need_svg and not _is_valid_svg(m.svg_illustration):
            print("[INFO] ちょこっと雑学の新聞風SVG挿絵を補完生成します...", flush=True)
            m.svg_illustration = _generate_fallback_svg(m.title, m.text, 260, 185)

    return bundle
