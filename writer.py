import os
import time
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


class ParagraphBlock(BaseModel):
    text: str = Field(description="だ・である調のプレーンテキスト段落")
    highlighted_phrases: list[str] = Field(
        default_factory=list,
        description="黄色マーカー強調する重要語句（原文と完全一致。記事全体で3〜5箇所になるよう配分）"
    )


class ArticleDraft(BaseModel):
    selected_candidate_id: int = Field(description="対応資料のcandidate_idを必ずそのまま返す")
    category: str = Field(description="指定カテゴリ")
    title: str = Field(
        description="9〜15文字の簡潔で具体的な日本語大見出し（1行で収まる長さ。具体物や動詞を入れ、安易な『驚きの〜』等は禁止）"
    )
    keyfact_col1: str = Field(
        description="縦書きキーファクト右列（前振り・状況・比較対象、7〜10文字。大見出しと語句重複禁止、数字は原則漢数字）"
    )
    keyfact_col2: str = Field(
        description="縦書きキーファクト左列（驚き・意外な数値・結末への引き、7〜10文字。数字は原則漢数字）"
    )
    intro_paragraphs: list[ParagraphBlock] = Field(
        min_length=1, max_length=2,
        description="前半本文（小見出しの前。180〜230文字目安。背景・導入・中心となる出来事を具体的に描く）"
    )
    subhead: str = Field(
        min_length=4, max_length=18,
        description="本文途中に必ず入る小見出し（6〜13文字。展開・後日談・仕組み等を整理する短い見出し）"
    )
    detail_paragraphs: list[ParagraphBlock] = Field(
        min_length=1, max_length=2,
        description="後半本文（小見出しの後。150〜210文字目安。経緯・結果・後日談を描き、口頭で話したくなる具体的な事実・オチで締める）"
    )
    caption: str = Field(description="掲載画像の簡潔なキャプション（15〜28文字、1行目安）")


class TriviaBundle(BaseModel):
    articles: list[ArticleDraft] = Field(min_length=3, max_length=3)
    tomorrow_titles: list[str] = Field(
        min_length=3, max_length=3,
        description="明日の雑学3選の簡潔で引きの強い題名（各10〜14文字で揃える）"
    )


def generate_bundle_with_gemini(selected_candidates: list[dict]) -> TriviaBundle:
    cand_blocks = []
    lang_map = {
        "ja": "日本語版", "en": "英語版", "fr": "フランス語版",
        "de": "ドイツ語版", "es": "スペイン語版", "it": "イタリア語版"
    }
    for idx, c in enumerate(selected_candidates, 1):
        lang_label = lang_map.get(c["effective_lang"], f"{c['effective_lang']}語版")
        cand_blocks.append(
            f"=== 記事{idx}（candidate_id: {c['candidate_id']}） ===\n"
            f"指定カテゴリ: {c['category']}\n"
            f"参照言語版: {lang_label}\n"
            f"記事名: {c['effective_title']}\n"
            f"URL: {c['effective_url']}\n"
            f"本文資料:\n{c['full_text']}\n"
        )

    prompt = (
        "あなたは朝の雑学新聞『Wikipediaで見つけた 雑学3選』の敏腕編集長です。\n"
        "以下の確定済み3件のWikipedia資料に基づき、読後に思わず誰かに話したくなる新聞原稿を作成してください。\n\n"
        "【品質基準・表現のお手本（Few-Shot）】\n"
        "- 大見出し（9〜15文字）の例：「砂漠の一本木が金属に」「同じ曲を840回弾く夜」「拾った石で宮殿を建てた」「ゾウ一頭に二人でポロ」\n"
        "- 縦書きキーファクト（7〜10文字×2列・大見出しと別の切り口）の例：\n"
        "  ・大見出し「砂漠の一本木が金属に」→ 右列「砂漠の道しるべ」／左列「根は三十メートル超」\n"
        "  ・大見出し「拾った石で宮殿を建てた」→ 右列「配達帰りに石拾い」／左列「庭に三十三年の大作」\n"
        "  ・大見出し「ゾウ一頭に二人でポロ」→ 右列「乗っているのに」／左列「選手は操縦しない」\n"
        "- 途中の小見出し（6〜13文字）の例：「倒れた木の行方」「年越しした日本初演」「国が守る建造物に」「氷の下からスコットランドへ」\n"
        "- 末尾の締め（オチ）の例：「残った紙を見れば、同じ曲をあと何回弾くかが分かる仕掛けだった。」「ゾウの背の上では操縦と打球まで分業する。」\n\n"
        "【厳守ルール】\n"
        "1. `selected_candidate_id` は対応資料の `candidate_id` を必ずそのまま返すこと。\n"
        "2. 文体はテンポのよい「だ・である」調。単なる百科事典の定義や箇条書き要約で終えず、具体的な年号・場所・人物・経緯・数字で面白さを伝えること。\n"
        "3. 各記事の本文合計文字数（`intro_paragraphs`＋`detail_paragraphs`）は**350〜440文字（中心390文字）**とし、**3記事間の文字数差を60文字以内**に揃えること。\n"
        "4. 冒頭の小見出しは置かず、必ず `intro_paragraphs` → `subhead` → `detail_paragraphs` の構成を守ること。\n"
        "5. 大見出しに「驚きの〜」「歴史的な〜」「異色の〜」「知られざる〜」のような抽象的な煽り語を使わず、具体的な事物・行動・数字で見せること。\n"
        "6. キーファクトは大見出しの言い換えを厳禁とし、縦書き映えするよう数字は原則漢数字を使うこと。\n"
        "7. 末尾に「〜と語り継がれている」「〜人々を魅了した」「〜大きな足跡を残した」等の陳腐な定型句を使わず、資料で確認できる具体的なオチ・後日談・対比で締めること。\n"
        "8. 事実の誇張・創作・人物の心情推測は禁止。推定・説は「〜と推定されている」「〜という説がある」と確実性を明示すること。\n"
        "9. `tomorrow_titles` は10〜14文字の具体的で引きの強い題名を3本揃えること。\n\n"
        + "\n".join(cand_blocks)
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_err = None
    time.sleep(3)
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TriviaBundle,
                        temperature=0.5,
                    ),
                )
                bundle = resp.parsed
                lengths = [
                    sum(len(p.text) for p in a.intro_paragraphs) + sum(len(p.text) for p in a.detail_paragraphs)
                    for a in bundle.articles
                ]
                print(f"[INFO] 原稿生成完了（本文文字数: {lengths} / 最大差: {max(lengths) - min(lengths)}文字）")
                return bundle
            except Exception as e:
                err_str = str(e)
                print(f"[WARN] 原稿生成失敗 ({model_name} / 試行{attempt + 1}): {e}")
                last_err = e
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    if attempt == 0:
                        print("[INFO] レート制限回避のため15秒待機して再試行します...")
                        time.sleep(15)
                        continue
                break
    raise RuntimeError(f"原稿生成に失敗しました: {last_err}")
