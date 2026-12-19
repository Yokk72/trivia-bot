import datetime
import glob
import json
import os
import re
import sys
from zoneinfo import ZoneInfo

import gspread
import requests
from google.oauth2.service_account import Credentials

from renderer import build_render_data, render_png_from_data
from searcher import (
    extract_wiki_title_from_url,
    normalize_title_key,
    normalize_wiki_url,
    select_main_and_mini_and_tomorrow,
)
from writer import generate_bundle_with_gemini

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

JST = ZoneInfo("Asia/Tokyo")
RENDER_DATA_PATH = os.path.join("output", "latest_render_data.json")
MAX_KEEP_PNGS = 14
QID_PATTERN = re.compile(r"^Q\d+$", re.IGNORECASE)


def get_sheets_client():
    sa_info = json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"])
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    return gspread.authorize(Credentials.from_service_account_info(sa_info, scopes=scopes))


def _append_unique_ordered(lst: list[str], val: str):
    cleaned = (val or "").strip()
    if cleaned and cleaned not in lst:
        lst.append(cleaned)


def _scan_row_for_used_identifiers(
    row: list[str],
    used_urls: set[str],
    used_qids: set[str],
    used_wiki_keys: set[str],
    past_topic_records: list[str],
    headline_hint: str = "",
    wiki_title_hint: str = "",
):
    """列位置がズレていても行内の全セルから Wikipedia URL・Q-ID・記事名を自動回収"""
    found_wiki_title = (wiki_title_hint or "").strip()

    for cell in row:
        c = (cell or "").strip()
        if not c:
            continue
        if "wikipedia.org/wiki/" in c.lower():
            nu = normalize_wiki_url(c)
            if nu:
                used_urls.add(nu)
            extracted = extract_wiki_title_from_url(c)
            if extracted:
                used_wiki_keys.add(normalize_title_key(extracted))
                if not found_wiki_title:
                    found_wiki_title = extracted
        elif QID_PATTERN.match(c):
            used_qids.add(c.upper())

    if found_wiki_title:
        used_wiki_keys.add(normalize_title_key(found_wiki_title))

    hl = (headline_hint or "").strip()
    if hl:
        used_wiki_keys.add(normalize_title_key(hl))

    if hl and found_wiki_title and normalize_title_key(hl) != normalize_title_key(found_wiki_title):
        _append_unique_ordered(past_topic_records, f"{hl}（{found_wiki_title}）")
    elif found_wiki_title:
        _append_unique_ordered(past_topic_records, found_wiki_title)
    elif hl:
        _append_unique_ordered(past_topic_records, hl)


def init_and_read_ledger(spreadsheet_id: str, today_str: str):
    used_urls: set[str] = set()
    used_qids: set[str] = set()
    used_wiki_keys: set[str] = set()
    past_topic_records: list[str] = []
    recent_categories: list[str] = []
    scheduled_items: list[dict] = []
    history_ws, schedule_ws = None, None

    try:
        gc = get_sheets_client()
        sh = gc.open_by_key(spreadsheet_id)
        existing_titles = [ws.title for ws in sh.worksheets()]

        if "配信履歴" not in existing_titles:
            history_ws = sh.add_worksheet(title="配信履歴", rows=500, cols=8)
            history_ws.append_row(["配信日(JST)", "カテゴリ", "タイトル", "記事URL", "画像URL", "Wikidata_QID"])
        else:
            history_ws = sh.worksheet("配信履歴")

        if "配信予定" not in existing_titles:
            schedule_ws = sh.add_worksheet(title="配信予定", rows=300, cols=9)
            schedule_ws.append_row(["配信予定日(JST)", "カテゴリ", "予告タイトル", "言語", "Wikipedia記事名", "記事URL", "状態", "画像検索クエリJSON"])
        else:
            schedule_ws = sh.worksheet("配信予定")

        # 1) 「配信履歴」タブから全列スキャンで既出データを回収（時系列順を保持）
        for r in history_ws.get_all_values()[1:]:
            if not any((c or "").strip() for c in r):
                continue
            if len(r) >= 2 and r[1].strip():
                recent_categories.append(r[1].strip())
            headline = r[2].strip() if len(r) >= 3 else ""
            _scan_row_for_used_identifiers(
                r, used_urls, used_qids, used_wiki_keys, past_topic_records, headline_hint=headline
            )

        # 2) 「配信予定」タブ：『配信済み』行も既出へ回収し、『予約済み』行をスケジュール候補へ取得
        sched_rows = schedule_ws.get_all_values()
        for row_idx, r in enumerate(sched_rows[1:], start=2):
            if not any((c or "").strip() for c in r):
                continue
            status = r[6].strip() if len(r) >= 7 else ""
            if status == "配信済み":
                preview_hl = r[2].strip() if len(r) >= 3 else ""
                wiki_t = r[4].strip() if len(r) >= 5 else ""
                _scan_row_for_used_identifiers(
                    r, used_urls, used_qids, used_wiki_keys, past_topic_records,
                    headline_hint=preview_hl, wiki_title_hint=wiki_t,
                )
            elif status == "予約済み" and len(r) >= 6 and r[3].strip() and r[4].strip():
                queries = []
                if len(r) >= 8 and r[7].strip():
                    try:
                        queries = json.loads(r[7])
                    except Exception:
                        queries = []
                scheduled_items.append({
                    "row_idx": row_idx,
                    "date": r[0].strip(),
                    "category": r[1].strip(),
                    "preview_title": r[2].strip(),
                    "lang": r[3].strip(),
                    "wiki_title": r[4].strip(),
                    "url": r[5].strip(),
                    "image_search_queries": queries,
                })
        scheduled_items.sort(key=lambda x: (x["date"] != today_str, x["date"]))
        print(
            f"[INFO] 台帳読込完了: 既出URL={len(used_urls)}件 / Q-ID={len(used_qids)}件 / "
            f"既出トピック={len(past_topic_records)}件 / 予約済み={len(scheduled_items)}件",
            flush=True,
        )
    except Exception as e:
        print(f"[WARN] 台帳読み込み/初期化スキップ（重複判定が空になる恐れあり）: {e}", flush=True)

    return history_ws, schedule_ws, past_topic_records, used_urls, used_qids, used_wiki_keys, recent_categories[-21:], scheduled_items


def send_line_broadcast_image(image_url: str):
    token = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    payload = {
        "messages": [{"type": "image", "originalContentUrl": image_url, "previewImageUrl": image_url}]
    }
    resp = requests.post("https://api.line.me/v2/bot/message/broadcast", headers=headers, json=payload, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"LINE Broadcast送信失敗 ({resp.status_code}): {resp.text}")
    print(f"[INFO] LINE Broadcast画像配信に成功しました: {image_url}", flush=True)


def _format_ledger_image_val(image_url: str) -> str:
    if not image_url:
        return "画像なし"
    if image_url.startswith("data:"):
        return "AIイラスト"
    return image_url


def record_to_ledger(
    history_ws,
    schedule_ws,
    now_jst: datetime.datetime,
    render_data: dict,
    adopted_scheduled_rows: list[int],
    skipped_scheduled_rows: list[int],
    tomorrow_reserved: list[dict],
    tomorrow_preview_titles: list[str],
):
    date_only = now_jst.strftime("%Y-%m-%d")
    tomorrow_only = (now_jst + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        if history_ws is not None:
            for art in render_data["articles"]:
                history_ws.append_row([
                    date_only, art["category"], art["title"], art["url"],
                    _format_ledger_image_val(art.get("image_url", "")), art.get("qid", "")
                ])
            if render_data.get("mini_trivia"):
                m = render_data["mini_trivia"]
                history_ws.append_row([
                    date_only, "ちょこっと雑学", m["title"], m["url"],
                    _format_ledger_image_val(m.get("image_url", "")), m.get("qid", "")
                ])

        if schedule_ws is not None:
            for row_idx in adopted_scheduled_rows:
                try:
                    schedule_ws.update_cell(row_idx, 7, "配信済み")
                except Exception:
                    pass
            for row_idx in skipped_scheduled_rows:
                try:
                    schedule_ws.update_cell(row_idx, 7, "重複スキップ")
                except Exception:
                    pass
            for idx, item in enumerate(tomorrow_reserved[:3]):
                lang = item.get("effective_lang", item["lang"])
                wiki_title = item.get("effective_title", item["wiki_title"])
                url = item.get("effective_url", item.get("url", ""))
                p_title = tomorrow_preview_titles[idx] if idx < len(tomorrow_preview_titles) else wiki_title
                schedule_ws.append_row([
                    tomorrow_only,
                    item.get("category", "奇妙な事物・珍現象"),
                    p_title,
                    lang,
                    wiki_title,
                    url,
                    "予約済み",
                    json.dumps(item.get("image_search_queries", []), ensure_ascii=False),
                ])
        print(
            f"[INFO] スプレッドシート台帳を更新しました（予約採用:{len(adopted_scheduled_rows)}件 / 重複スキップ:{len(skipped_scheduled_rows)}件）。",
            flush=True,
        )
    except Exception as e:
        print(f"[WARN] 台帳への記録に失敗しました: {e}", flush=True)


def cleanup_old_pngs(output_dir: str = "output", keep_count: int = MAX_KEEP_PNGS):
    files = sorted(glob.glob(os.path.join(output_dir, "trivia_*.png")))
    for old_path in files[:-keep_count]:
        try:
            os.remove(old_path)
        except Exception:
            pass


def main():
    os.makedirs("output", exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] == "--send-line":
        with open("output/latest_filename.txt", "r", encoding="utf-8") as f:
            filename = f.read().strip()
        repo = os.environ["GITHUB_REPOSITORY"]
        branch = os.environ.get("GITHUB_REF_NAME", "main")
        send_line_broadcast_image(f"https://raw.githubusercontent.com/{repo}/{branch}/output/{filename}")
        return

    if len(sys.argv) > 1 and sys.argv[1] == "--render-only":
        with open(RENDER_DATA_PATH, "r", encoding="utf-8") as f:
            render_data = json.load(f)
        out_path = os.path.join("output", "preview_render.png")
        render_png_from_data(render_data, out_path)
        print(f"[INFO] 描画のみ再実行完了: {out_path}", flush=True)
        return

    now_jst = datetime.datetime.now(JST)
    today_str = now_jst.strftime("%Y-%m-%d")
    spreadsheet_id = os.environ["SPREADSHEET_ID"]

    (
        history_ws,
        schedule_ws,
        past_topic_records,
        used_urls,
        used_qids,
        used_wiki_keys,
        recent_cats,
        scheduled_items,
    ) = init_and_read_ledger(spreadsheet_id, today_str)

    (
        main_candidates,
        mini_candidate,
        tomorrow_reserved,
        adopted_scheduled_rows,
        skipped_scheduled_rows,
    ) = select_main_and_mini_and_tomorrow(
        scheduled_items=scheduled_items,
        past_topic_records=past_topic_records,
        used_urls=used_urls,
        used_qids=used_qids,
        used_wiki_keys=used_wiki_keys,
        recent_categories=recent_cats,
    )

    bundle = generate_bundle_with_gemini(main_candidates, mini_candidate, tomorrow_reserved)

    render_data = build_render_data(bundle, main_candidates, mini_candidate, now_jst)
    with open(RENDER_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(render_data, f, ensure_ascii=False, indent=2)

    filename = f"trivia_{now_jst.strftime('%Y%m%d_%H%M%S')}.png"
    out_path = os.path.join("output", filename)
    render_png_from_data(render_data, out_path)

    with open("output/latest_filename.txt", "w", encoding="utf-8") as f:
        f.write(filename)

    cleanup_old_pngs()
    record_to_ledger(
        history_ws,
        schedule_ws,
        now_jst,
        render_data,
        adopted_scheduled_rows,
        skipped_scheduled_rows,
        tomorrow_reserved,
        bundle.tomorrow_preview_titles,
    )
    print(f"[INFO] 画像生成完了: {out_path}", flush=True)


if __name__ == "__main__":
    main()
