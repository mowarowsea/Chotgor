"""プッシュ通知ユーティリティ。

キャラクターがユーザー宛に「発話」を届けたタイミング（＝キャラクター回答到着完了）で、
LocalLauncher のハブ（`POST /api/hub/notify`）へ通知を渡す薄い層。

届け先と見た目はハブが決める。スマホの ntfy のどのトピックへ送るか・PC にトーストを
出すかは LocalLauncher の config.yaml（`chotgor-back` の `notify`）、アプリ名とアイコンは
ハブが決める（スマホの専用トピックでは購読名「Chotgor」が名前の代わりになる）。
ここが渡すのは中身（誰がどこで発話したか）だけ。

設計方針:
- **ベストエフォート**。通知の失敗はチャット本流を絶対に止めない（例外は握り潰す）。
  ハブは受け取った時点で台帳に残し、ntfy が落ちていれば後から送り直す。
- **fire-and-forget**。呼び出し元（同期・非同期どちらの文脈でも）をブロックしないよう、
  送信はデーモンスレッドへ逃がす。backend の「ブロッキング I/O はスレッドへ」方針に沿う。
- **設定は環境変数で上書き可能**。既定値は同じ PC の LocalLauncher。
"""

import logging
import os
import threading

import httpx

_log = logging.getLogger("chotgor.notify")

# LocalLauncher の URL。pinax / PowerDowner と同じ環境変数で上書きできる。
HUB_URL = os.environ.get("LOCALLAUNCHER_URL", "http://127.0.0.1:8765").rstrip("/")
# ハブの名簿上のこのサービスの ID（LocalLauncher の config.yaml の services[].id）。
# 届け先と見た目はこの ID のサービス定義で決まる。
SOURCE = "chotgor-back"
# 通知機能の有効/無効トグル。"0" / "false" / 空文字で無効化できる。
NOTIFY_ENABLED = os.environ.get("NOTIFY_ENABLED", "1").strip().lower() not in ("", "0", "false", "no")


def _send(payload: dict) -> None:
    """ハブへ 1 件の通知を同期 POST する（ワーカースレッド上で実行）。

    失敗しても本流に影響を与えないよう、あらゆる例外を握り潰して警告ログに留める。
    """
    url = f"{HUB_URL}/api/hub/notify"
    try:
        httpx.post(url, json=payload, timeout=5.0).raise_for_status()
    except Exception as e:
        # 通知はベストエフォート。LocalLauncher 停止中でもチャット応答は止めない。
        _log.warning("通知をハブへ渡せませんでした: %s (%s)", e, url)


def notify_character_spoke(
    character_name: str, *, source: str, session_id: str, message_id: str | None = None,
) -> None:
    """キャラクターがユーザー宛に発話したことをハブへ非同期通知する。

    「キャラクター回答到着完了」の各経路（1on1 同期返信・預かり配達の遅延返信・
    能動 push・シナリオ/うつつの本人発話）から共通で呼ぶ入口。送信はデーモンスレッドへ
    投げるため、呼び出し元（同期・非同期どちらでも）をブロックしない。

    Args:
        character_name: 発話したキャラクター名。通知タイトルに埋め込む。
        source: 発話経路のラベル。タイトル末尾に付けて「どこでの発話か」を区別する。
            - "1on1": ユーザ宛メッセージ全般（同期返信・預かり配達・能動 push / reach_out）。
              ユーザ発への返信とキャラ発の話しかけは区別しない（2026-07-18 裁定）。
            - "うつつ": 無人日常シーン内の本人発話（ユーザ宛ではない）。
            - "シナリオ": 対面シナリオプレイの PC 発話。
            必須キーワード引数にしているのは、将来の呼び出し元追加時に
            ラベル指定漏れで経路不明の通知が飛ぶのを防ぐため。
        session_id: 発話のあったセッション（1on1 / シナリオ / うつつ）。押したらここを開く。
        message_id: 届いた発話（シナリオ・うつつはターン ID）。押したらこの位置で開く。
            リアクションだけの返事は指す発話が無いので None。
    """
    if not NOTIFY_ENABLED or not character_name:
        return
    payload = {
        "source": SOURCE,
        # 「Chotgor」は書かない。名前の出し方はハブが決める（書くとスマホで二重になる）
        "title": f"{character_name}が発話（{source}）",
        "emoji": "💬",
        # 押したら発話のあったセッションをその発話の位置で開く（SPA がハッシュを読む）。
        # ハブが名簿の公開 URL を基準に絶対 URL にする
        "click": f"/app/#{session_id}" + (f"/{message_id}" if message_id else ""),
    }
    threading.Thread(target=_send, args=(payload,), daemon=True).start()
