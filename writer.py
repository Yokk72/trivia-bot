import os
import time
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
MIN_ARTICLE_CHARS = 340
MAX_CHAR_DIFF = 90


class ParagraphBlock(BaseModel):
    text: str = Field(description="だ・である調のプレーンテキスト段落（1段落あたり100〜145文字を目安に具体的に記述）")
    highlighted_phrases: list[str] = Field(
        default_factory=list,
        description="黄色マーカー強調する重要語句（原文と完全一致。記事全体で3〜5箇所になるよう配分）"
    )


class ArticleDraft(BaseModel):
    selected_candidate_id: int = Field(description="対応資料のcandidate_idを必ずそのまま返す")
    category: str = Field(description="指定カテゴリ")
    title: str = Field(
        description="9〜15文字の簡潔で具体的な日本語大見出し（1行で収まる長さ。具体物や動詞を入れ、『驚きの〜』等は禁止）"
    )
    keyfact_col1: str = Field(
        description="縦書きキーファクト右列（前振り・状況・比較対象、7〜10文字。大見出しと語句重複禁止、数字は原則漢数字）"
    )
    keyfact_col2: str = Field(
        description="縦書きキーファクト左列（驚き・意外な数値・結末への引き、7〜10文字。数字は原則漢数字）"
    )
    intro_paragraphs: list[ParagraphBlock] = Field(
        min_length=2, max_length=2,
        description="前半本文（必ず2段落構成・合計210〜250文字）。1段落目で時代・場所・導入、2段落目で中心となる出来事や仕組みを具体的に描く"
    )
    subhead: str = Field(
        min_length=4, max_length=18,
        description="本文途中に必ず入る小見出し（6〜13文字。後日談・経緯・裏話等を整理する短い見出し）"
    )
    detail_paragraphs: list[ParagraphBlock] = Field(
        min_length=1, max_length=2,
        description="後半本文（1〜2段落・合計190〜230文字）。展開・結果・後日談を描き、口頭で話したくなる具体的な事実・オチで締める"
    )
    caption: str = Field(
        description="掲載画像の簡潔なキャプション（15〜28文字、1行目安。外部参考画像の場合は末尾に『（参考写真）』と明記）"
    )


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    tomorrow_titles: list[str] = Field(
        min_length=3, max_length=3,
        description="明日の雑学3選の簡潔で引きの強い題名（各10〜14文字で揃える）"
    )


def _article_char_count(art: ArticleDraft) -> int:
    return sum(len(p.text) for p in art.intro_paragraphs) + sum(len(p.text) for p in art.detail_paragraphs)


def _call_writer_api(prompt: str, temperature: float = 0.5) -> TriviaBundle:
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
                    print("[INFO] レート制限回避のため15秒待機して再試行します...")
                    time.sleep(15)
                    continue
                break
    raise RuntimeError(f"原稿生成に失敗しました: {last_err}")


def generate_bundle_with_gemini(selected_candidates: list[dict]) -> TriviaBundle:
    cand_blocks = []
    lang_map = {
        "ja": "日本語版", "en": "英語版", "fr": "フランス語版",
        "de": "ドイツ語版", "es": "スペイン語版", "it": "イタリア語版"
    }
    for idx, c in enumerate(selected_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        img_note = "外部検索による参考写真（キャプション末尾に『（参考写真）』を付けること）" if c.get("is_external_image") else "Wikipedia記事内の実画像"
        cand_blocks.append(
            f"=== 記事0{idx}（candidate_id: {c['candidate_id']}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"画像区分: {img_note}\n"
            f"本文資料:\n{c['full_text']}\n"
        )

    base_prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の敏腕編集長です。\n"
        "以下の確定済み3件のWikipedia資料に基づき、読後に思わず誰かに話したくなる濃密な新聞原稿を作成してください。\n\n"
        "【品質基準・表現のお手本（Few-Shot）】\n"
        "- 大見出し（9〜15文字）の例：「砂漠の一本木が金属に」「同じ曲を840回弾く夜」「拾った石で宮殿を建てた」「ゾウ一頭に二人でポロ」\n"
        "- 縦書きキーファクト（7〜10文字×2列・大見出しと別の切り口）の例：\n"
        "  ・大見出し「砂漠の一本木が金属に」→ 右列「砂漠の道しるべ」／左列「根は三十メートル超」\n"
        "  ・大見出し「拾った石で宮殿を建てた」→ 右列「配達帰りに石拾い」／左列「庭に三十三年の大作」\n"
        "  ・大見出し「ゾウ一頭に二人でポロ」→ 右列「乗っているのに」／左列「選手は操縦しない」\n"
        "- 途中の小見出し（6〜13文字）の例：「倒れた木の行方」「年越しした日本初演」「国が守る建造物に」「氷の下からスコットランドへ」\n"
        "- 末尾の締め（オチ）の例：「残った紙を見れば、同じ曲をあと何回弾くかが分かる仕掛けだった。」「ゾウの背の上では操縦と打球まで分業する。」\n\n"
        "【最重要：文字数・構成の厳守ルール】\n"
        "1. **各記事の本文合計文字数は必ず400〜480文字（最低でも360文字以上）**にすること。短すぎる要約（250〜300文字）は不合格。\n"
        "   - `intro_paragraphs` は**必ず2段落（各105〜130文字、計210〜250文字）**で書くこと。\n"
        "   - 間に必ず `subhead`（途中の小見出し）を1つ入れること。\n"
        "   - `detail_paragraphs` は**1〜2段落（計190〜230文字）**で経緯・後日談・具体的なオチまで十分に描くこと。\n"
        "2. 3記事間の文字数差は60文字以内に揃え、新聞1面として左右・上下の密度を均一にすること。\n"
        "3. `selected_candidate_id` は対応資料の `candidate_id` を必ずそのまま順番通り（記事01→02→03）に返すこと。\n"
        "4. 文体はテンポのよい「だ・である」調。年号・場所・人物・具体的な数値・エピソードを省略せず盛り込むこと。\n"
        "5. 大見出しに「驚きの〜」「思わぬ〜」「歴史的な〜」等の抽象語を使わず、具体的な事物・行動・数字で見せること。\n"
        "6. キーファクトは大見出しの言い換えを厳禁とし、数字は原則漢数字を使うこと。\n"
        "7. 末尾に「〜語り継がれている」「〜人々を魅了した」「〜歩んでいる」等の陳腐な定型句を使わず、資料で確認できる具体的なオチ・後日談・対比で締めること。\n"
        "8. 事実の誇張・創作・人物の心情推測は禁止。推定・説は確実性を明示すること。\n"
        "9. `tomorrow_titles` は10〜14文字の具体的で引きの強い題名を3本揃えること。\n\n"
        + "\n".join(cand_blocks)
    )

    time.sleep(3)
    bundle = _call_writer_api(base_prompt, temperature=0.5)
    lengths = [_article_char_count(a) for a in bundle.articles]
    diff = max(lengths) - min(lengths)
    print(f"[INFO] 原稿生成(1回目)完了（本文文字数: {lengths} / 最大差: {diff}文字）")

    # 要件③：340文字未満の記事がある、または最大差90文字超なら自動リトライ（最大1回）
    if min(lengths) < MIN_ARTICLE_CHARS or diff > MAX_CHAR_DIFF:
        issues = []
        for idx, (art, ln) in enumerate(zip(bundle.articles, lengths), 1):
            if ln < MIN_ARTICLE_CHARS:
                issues.append(f"- 記事0{idx}「{art.title}」は現在 {ln}文字 しかありません。資料の具体的な経緯・数値・後日談を補って **410〜450文字** に増やしてください。")
        if diff > MAX_CHAR_DIFF:
            issues.append(f"- 3記事の文字数差が {diff}文字 と大きすぎます。全記事を **400〜450文字** で揃えてください。")

        retry_prompt = (
            base_prompt
            + "\n\n【重要：前回のドラフトは文字数基準を満たしていませんでした。以下の指摘を必ず修正して再出力してください】\n"
            + "\n".join(issues)
            + "\n※水増し表現は避け、提供されたWikipedia本文資料に含まれる具体的な時期・経緯・数値・関連事実を追加して読み応えを高めてください。"
        )
        print("[INFO] 文字数基準未達のため、自動で加筆リトライを実行します...")
        time.sleep(5)
        bundle_retry = _call_writer_api(retry_prompt, temperature=0.45)
        lengths_retry = [_article_char_count(a) for a in bundle_retry.articles]
        print(f"[INFO] 原稿生成(リトライ)完了（本文文字数: {lengths_retry} / 最大差: {max(lengths_retry) - min(lengths_retry)}文字）")
        if min(lengths_retry) >= min(lengths):
            bundle = bundle_retry

    return bundle
