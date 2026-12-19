import datetime
import glob
import json
import os
import sys
from zoneinfo import ZoneInfo

import gspread
import requests
from google.oauth2.service_account import Credentials

from renderer import build_render_data, render_png_from_data
from searcher import discover_and_score_candidates, select_and_verify_three
from writer import generate_bundle_with_gemini

JST = ZoneInfo("Asia/Tokyo")
RENDER_DATA_PATH = os.path.join("output", "latest_render_data.json")
MAX_KEEP_PNGS = 14


def get_sheets_client():
    sa_json_str = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
    sa_info = json.loads(sa_json_str)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(sa_info, scopes=scopes)
    return gspread.authorize(creds)


def init_and_read_ledger(spreadsheet_id: str):
    used_titles = set()
    used_urls = set()
    used_qids = set()
    recent_categories = []
    history_ws = None
    schedule_ws = None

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
            schedule_ws = sh.add_worksheet(title="配信予定", rows=200, cols=5)
            schedule_ws.append_row(["配信予定日(JST)", "カテゴリ", "タイトル", "記事URL", "状態"])
        else:
            schedule_ws = sh.worksheet("配信予定")

        rows = history_ws.get_all_values()[1:]
        for r in rows:
            if len(r) >= 4:
                if r[1]:
                    recent_categories.append(r[1])
                if r[2]:
                    used_titles.add(r[2])
                if r[3]:
                    used_urls.add(r[3])
            if len(r) >= 6 and r[5]:
                used_qids.add(r[5])
    except Exception as e:
        print(f"[WARN] 台帳読み込み/初期化スキップ: {e}")

    return history_ws, schedule_ws, used_titles, used_urls, used_qids, recent_categories[-21:]


def send_line_broadcast_image(image_url: str):
    token = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    payload = {
        "messages": [
            {
                "type": "image",
                "originalContentUrl": image_url,
                "previewImageUrl": image_url,
            }
        ]
    }
    resp = requests.post(
        "https://api.line.me/v2/bot/message/broadcast",
        headers=headers,
        json=payload,
        timeout=20,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"LINE Broadcast送信失敗 ({resp.status_code}): {resp.text}")
    print(f"[INFO] LINE Broadcast画像配信に成功しました: {image_url}")


def record_to_ledger(history_ws, schedule_ws, now_jst: datetime.datetime, rendered_articles: list[dict], tomorrow_titles: list[str]):
    date_only = now_jst.strftime("%Y-%m-%d")
    tomorrow_only = (now_jst + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        if history_ws is not None:
            for art in rendered_articles:
                history_ws.append_row([
                    date_only,
                    art["category"],
                    art["title"],
                    art["url"],
                    art["image_url"],
                    art.get("qid", ""),
                ])
        if schedule_ws is not None:
            for t in tomorrow_titles:
                schedule_ws.append_row([
                    tomorrow_only,
                    "予約",
                    t,
                    "",
                    "予約済み",
                ])
        print("[INFO] スプレッドシート台帳へ記録しました。")
    except Exception as e:
        print(f"[WARN] 台帳への記録に失敗しました: {e}")


def cleanup_old_pngs(output_dir: str = "output", keep_count: int = MAX_KEEP_PNGS):
    """GitHubリポジトリ肥大化防止：古い生成PNGを自動削除し直近keep_count枚だけ残す"""
    files = sorted(glob.glob(os.path.join(output_dir, "trivia_*.png")))
    if len(files) <= keep_count:
        return
    for old_path in files[:-keep_count]:
        try:
            os.remove(old_path)
            print(f"[INFO] 古いPNG画像を削除しました: {old_path}")
        except Exception as e:
            print(f"[WARN] 古いPNG削除スキップ ({old_path}): {e}")


def main():
    os.makedirs("output", exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] == "--send-line":
        with open("output/latest_filename.txt", "r", encoding="utf-8") as f:
            filename = f.read().strip()
        repo = os.environ["GITHUB_REPOSITORY"]
        branch = os.environ.get("GITHUB_REF_NAME", "main")
        raw_image_url = f"https://raw.githubusercontent.com/{repo}/{branch}/output/{filename}"
        send_line_broadcast_image(raw_image_url)
        return

    if len(sys.argv) > 1 and sys.argv[1] == "--render-only":
        if not os.path.exists(RENDER_DATA_PATH):
            raise FileNotFoundError(f"{RENDER_DATA_PATH} が見つかりません。")
        with open(RENDER_DATA_PATH, "r", encoding="utf-8") as f:
            render_data = json.load(f)
        out_path = os.path.join("output", "preview_render.png")
        render_png_from_data(render_data, out_path)
        print(f"[INFO] 描画のみ再実行完了: {out_path}")
        return

    now_jst = datetime.datetime.now(JST)
    spreadsheet_id = os.environ["SPREADSHEET_ID"]

    history_ws, schedule_ws, used_titles, used_urls, used_qids, recent_cats = init_and_read_ledger(spreadsheet_id)

    # Step 1 & 2: Gemini無料枠＋Wikipedia公式APIで最大9件を実在確認＆4軸10点評価
    candidates = discover_and_score_candidates(
        used_titles=used_titles,
        used_urls=used_urls,
        recent_categories=recent_cats,
    )

    # Step 3: 上位2題＋Python乱数1題を選定し、確定3題のみ詳細調査（日本語版優先・実画像探索・代替補充）
    selected = select_and_verify_three(
        candidates,
        used_urls=used_urls,
        used_qids=used_qids,
        recent_categories=recent_cats,
    )

    # Step 4: 原稿執筆（小見出し必須・キーファクト5原則・Few-Shot反映）
    bundle = generate_bundle_with_gemini(selected)

    # Step 5: Auto-Layout によるPNG描画
    render_data = build_render_data(bundle, selected, now_jst)
    with open(RENDER_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(render_data, f, ensure_ascii=False, indent=2)

    filename = f"trivia_{now_jst.strftime('%Y%m%d_%H%M%S')}.png"
    out_path = os.path.join("output", filename)
    render_png_from_data(render_data, out_path)

    with open("output/latest_filename.txt", "w", encoding="utf-8") as f:
        f.write(filename)

    cleanup_old_pngs()
    record_to_ledger(history_ws, schedule_ws, now_jst, render_data["articles"], bundle.tomorrow_titles)
    print(f"[INFO] 画像生成完了: {out_path}")


if __name__ == "__main__":
    main()
