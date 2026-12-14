"""計器 Tier 1 — インバリアント（機械・真偽確定）の巡回チェック。

即時系（usual_scene_error / embedding_degraded）は
発生点のフックが lib/instrument_recorder.fire_alarm を直接呼ぶため、
本モジュールは **巡回系** のチェックだけを持つ:

    - night_batch_heartbeat : night.chronicle / night.forget が前日〜当日に発生済みか
    - usual_slot_completion : うつつ有効キャラの生活が前日丸ごと止まっていないか
    - chronicle_backlog     : chronicled_at IS NULL の3日超滞留がないか
    - envelope_integrity    : 源テーブルと封筒の件数突合（ID 突合はしない）
    - scheduler_error       : 直近24時間の決定ログの error（無人の処理の失敗）
    - tool_call_error       : 直近24時間のツール実行の error

巡回は 05:00（Chronicle 03:00 → Forget 04:00 の後）に main.py のスケジューラから
呼ばれる。各チェックは真偽確定 — 発火したら幻想の穴が開いた証拠であり調査する。
"""

import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def _check_night_batch_heartbeat(sqlite) -> list[dict]:
    """夜の営みの停止を見張る — ghost_model 持ちキャラに当日の night.* 封筒があるか。

    巡回（05:00）は Chronicle（03:00）・Forget（04:00）の後に走るため、
    正常なら当日 0 時以降に night.chronicle / night.forget 封筒が存在するはず。
    ghost_model 未設定キャラは夜間バッチの対象外なのでチェックしない。
    Forget は候補ゼロで skip される日があり、その夜は封筒が残らない。skip は決定ログ
    （scheduler="forget", outcome="skipped"）に残るので、3日以内に封筒も skip 記録も
    無いときだけ発火する。

    Returns:
        発火したアラームの details リスト（発火なしなら空）。
    """
    fired: list[dict] = []
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    three_days_ago = datetime.now() - timedelta(days=3)
    for char in sqlite.list_characters():
        if not getattr(char, "ghost_model", None):
            continue
        chronicles = sqlite.list_timeline_events(
            char.id, since=today_start, event_type_prefixes=["night.chronicle"], limit=1,
        )
        if not chronicles:
            fired.append({
                "character": char.name,
                "missing": "night.chronicle",
                "note": "当日の Chronicle 封筒が無い（夜の営みが止まっている疑い）",
            })
            continue
        forgets = sqlite.list_timeline_events(
            char.id, since=three_days_ago, event_type_prefixes=["night.forget"], limit=1,
        )
        if forgets:
            continue
        skipped = sqlite.list_scheduler_decisions(
            character_id=char.id, scheduler="forget", outcome="skipped",
            since=three_days_ago, limit=1,
        )
        if not skipped:
            fired.append({
                "character": char.name,
                "missing": "night.forget",
                "note": "3日以上 Forget 封筒も候補ゼロの記録も無い（Forget が止まっている疑い）",
            })
    return fired


def _check_usual_slot_completion(sqlite) -> list[dict]:
    """生活の連続性を見張る — うつつ有効キャラの前日が丸ごと無音でないか。

    個々のスロットには正当なスキップ（対面中・日次上限）があるため、
    スロット単位ではなく「前日、スロットが設定されているのに scene.closed 封筒が
    1件も無い」ことを発火条件にする（誤検知の抑制を優先した粗い判定）。

    Returns:
        発火したアラームの details リスト。
    """
    fired: list[dict] = []
    now = datetime.now()
    yesterday_start = (now - timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for scenario in sqlite.list_usual_scenarios():
        cfg = getattr(scenario, "usual_config", None) or {}
        if not cfg.get("enabled") or not (cfg.get("slots") or []):
            continue
        owner_id = getattr(scenario, "owner_character_id", None)
        if not owner_id:
            continue
        closed = sqlite.list_timeline_events(
            owner_id,
            since=yesterday_start,
            until=today_start,
            event_type_prefixes=["scene.closed"],
            limit=1,
        )
        if not closed:
            owner = sqlite.get_character(owner_id)
            fired.append({
                "character": getattr(owner, "name", owner_id),
                "slots": cfg.get("slots"),
                "note": "前日にうつつシーンが1件も完走していない（生活の中断疑い）",
            })
    return fired


def _check_weekly_batch_heartbeat(sqlite) -> list[dict]:
    """生活カレンダーの停止を見張る — 有効キャラに当週の実現層エントリがあるか（§13）。

    週次バッチ（日曜夜・コールドスタート即時）が正常なら、生活カレンダー有効キャラには
    当週（月曜起点）に template 由来の planned エントリが存在するはず。1件も無ければ、
    バッチが回っていない（生活が編まれていない）疑い。フォールバック連鎖が最悪でも
    テンプレ裸変換まで保証するため、空 = 明確な異常。

    Returns:
        発火したアラームの details リスト。
    """
    fired: list[dict] = []
    now = datetime.now()
    week_start = (now - timedelta(days=now.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    week_end = week_start + timedelta(days=7)
    for char in sqlite.list_characters():
        if not int(getattr(char, "living_schedule_enabled", 0) or 0):
            continue
        entries = sqlite.list_schedule_entries(
            char.id, since=week_start, until=week_end,
            statuses=["planned"], origins=["template"],
        )
        if not entries:
            fired.append({
                "character": char.name,
                "week_start": week_start.date().isoformat(),
                "note": "当週の実現層エントリが無い（週次バッチが回っていない疑い）",
            })
    return fired


def _check_scheduler_heartbeat(sqlite) -> list[dict]:
    """無人ループの停止を見張る — scheduler_heartbeat_* の鮮度が保たれているか。

    main.py の各スケジューラはループ1周（60秒）ごとに settings キー
    scheduler_heartbeat_{name} を上書きする（_beat_scheduler）。巡回時点で
    どれかの鮮度が1時間を超えていたら、そのループは例外死・ハング等で
    止まっている疑い（発火機会の少なさでは説明できない — 決定ログと違い
    heartbeat は評価対象ゼロでも毎分打たれる）。

    一度も記録が無いキーは発火しない（機能未使用・旧バージョンからの起動直後を許容）。

    Returns:
        発火したアラームの details リスト。
    """
    fired: list[dict] = []
    now = datetime.now()
    schedulers = [
        "action", "usual_days", "sudden_event", "escrow_delivery",
        "weekly_schedule", "chronicle", "forget", "instruments",
    ]
    for name in schedulers:
        raw = sqlite.get_setting(f"scheduler_heartbeat_{name}", "")
        if not raw or not isinstance(raw, str):
            continue  # 未記録は「未使用」— 停止とは区別できないので発火しない
        try:
            at = datetime.fromisoformat(raw)
        except ValueError:
            fired.append({
                "scheduler": name, "heartbeat": raw,
                "note": "heartbeat が時刻として読めない（記録の破損疑い）",
            })
            continue
        age_minutes = (now - at).total_seconds() / 60.0
        if age_minutes > 60:
            fired.append({
                "scheduler": name,
                "last_beat": raw,
                "age_minutes": round(age_minutes),
                "note": "スケジューラループが1時間以上沈黙している（停止疑い）",
            })
    return fired


def _check_chronicle_backlog(sqlite) -> list[dict]:
    """蒸留漏れを見張る — chronicled_at IS NULL の3日超滞留がないか。

    Returns:
        発火したアラームの details リスト。
    """
    counts = sqlite.count_chronicle_backlog(days=3)
    if counts["chat_messages"] > 0 or counts["usual_turns"] > 0:
        return [{
            "backlog": counts,
            "note": "3日を超えて未蒸留のまま滞留している発話がある",
        }]
    return []


def _check_envelope_integrity(sqlite) -> list[dict]:
    """正本性の破れを見張る — 源テーブルと封筒の件数突合。

    封筒は削除されない（retracted マークのみ）ため、正常なら常に
    封筒件数 >= 源件数。封筒件数 < 源件数 は dual-write 漏れの証拠。

    Returns:
        発火したアラームの details リスト。
    """
    fired: list[dict] = []
    for table, counts in sqlite.envelope_integrity_counts().items():
        if counts["envelope"] < counts["source"]:
            fired.append({
                "source_table": table,
                "source_count": counts["source"],
                "envelope_count": counts["envelope"],
                "note": "封筒件数が源テーブル件数を下回っている（dual-write 漏れ疑い）",
            })
    return fired


# 巡回の見返し幅。巡回は1日1回なので、前回の巡回以降をほぼ過不足なく見る。
_ERROR_WINDOW = timedelta(hours=24)
# アラーム1件に載せる直近の理由・エラー文の数と長さ
_MAX_SAMPLES = 3
_MAX_SAMPLE_CHARS = 200
# 即時アラームを別に持つスケジューラ（二重に鳴らさない）
_SCHEDULERS_WITH_OWN_ALARM = {"usual_days"}  # usual_scene_error


def _check_scheduler_error(sqlite) -> list[dict]:
    """無人の処理の失敗を見張る — 直近24時間の決定ログに error が無いか。

    遅配・行動・突発イベント・発話予約・リアクション配達・週次バッチ・夜間処理は、
    失敗を決定ログへ outcome="error" で残す。ユーザの見ていないところで起きるので、
    ここで数えてアラームにする。スケジューラ×キャラごとに1件にまとめる。
    """
    rows = sqlite.list_scheduler_decisions(
        outcome="error", since=datetime.now() - _ERROR_WINDOW, limit=500,
    )
    names = {c.id: c.name for c in sqlite.list_characters()}
    groups: dict[tuple, list] = {}
    for r in rows:
        if r.scheduler in _SCHEDULERS_WITH_OWN_ALARM:
            continue
        groups.setdefault((r.scheduler, r.character_id), []).append(r)
    fired: list[dict] = []
    for (scheduler, char_id), items in groups.items():
        fired.append({
            "scheduler": scheduler,
            "character": names.get(char_id, char_id),
            "count": len(items),
            # rows は新しい順
            "reasons": [(r.reason or "")[:_MAX_SAMPLE_CHARS] for r in items[:_MAX_SAMPLES]],
            "note": "直近24時間に無人の処理が失敗している",
        })
    return fired


def _check_tool_call_error(sqlite) -> list[dict]:
    """ツールの失敗を見張る — 直近24時間のツール実行に error が無いか。

    ツールの失敗は本人にだけ返り、ユーザの画面には出ない。会話中のものも含めて数える。
    機能×ツールごとに1件にまとめる。
    """
    rows = sqlite.list_tool_call_errors(since=datetime.now() - _ERROR_WINDOW)
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r.feature, r.tool_name), []).append(r)
    fired: list[dict] = []
    for (feature, tool_name), items in groups.items():
        fired.append({
            "feature": feature,
            "tool": tool_name,
            "count": len(items),
            "targets": sorted({r.target for r in items if r.target}),
            "errors": [(r.error_message or "")[:_MAX_SAMPLE_CHARS] for r in items[:_MAX_SAMPLES]],
            "note": "直近24時間にツールの実行が失敗している",
        })
    return fired


# 巡回チェックの一覧: invariant_id → チェック関数
_PATROL_CHECKS = {
    "night_batch_heartbeat": _check_night_batch_heartbeat,
    "usual_slot_completion": _check_usual_slot_completion,
    "weekly_batch_heartbeat": _check_weekly_batch_heartbeat,
    "scheduler_heartbeat": _check_scheduler_heartbeat,
    "chronicle_backlog": _check_chronicle_backlog,
    "envelope_integrity": _check_envelope_integrity,
    "scheduler_error": _check_scheduler_error,
    "tool_call_error": _check_tool_call_error,
}


def run_patrol_checks(sqlite) -> dict:
    """巡回インバリアントを全件実行し、違反をアラームとして記録する。

    1つのチェックの失敗（例外）が他のチェックを止めないよう、個別に隔離する。
    チェック機構自体の故障もまた異常なので、例外は instrument_error アラームにする。

    Args:
        sqlite: SQLiteStore。

    Returns:
        {invariant_id: 発火件数} の集計 dict（発火ゼロのチェックも 0 で含む）。
    """
    summary: dict[str, int] = {}
    for invariant_id, check in _PATROL_CHECKS.items():
        try:
            violations = check(sqlite)
        except Exception as e:
            logger.exception("巡回チェック自体が失敗 invariant=%s", invariant_id)
            sqlite.fire_alarm(
                "instrument_error",
                details={"invariant_id": invariant_id, "error": str(e)},
            )
            summary[invariant_id] = -1
            continue
        for details in violations:
            sqlite.fire_alarm(invariant_id, details=details)
        summary[invariant_id] = len(violations)
        if violations:
            logger.warning(
                "計器アラーム発火 invariant=%s count=%d", invariant_id, len(violations)
            )
    return summary
