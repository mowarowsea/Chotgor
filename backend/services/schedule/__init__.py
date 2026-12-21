"""生活カレンダー（Living Schedule）サービス層 — 週次バッチと [PLAN] パーサ。

docs/spec/schedule.md の Phase 3 以降の実装置き場。availability の純関数と
配達（escrow）は services/gate/ 側にある（Phase 1–2）。
"""

from backend.services.schedule.events import (
    max_overlapping_occupancy,
    place_weekly_hidden_events,
    run_pending_sudden_events,
)
from backend.services.schedule.plan_parser import (
    PRESSURE_VALUES,
    EventEntry,
    PlanEntry,
    canonical_state,
    entries_from_template,
    format_plan_lines,
    describe_day_override,
    format_template_exceptions,
    layer_has_offline,
    parse_event_line,
    parse_plan_lines,
)
from backend.services.schedule.scene_selection import (
    DEFAULT_SCENES_PER_DAY,
    SceneSlot,
    format_scene_framing,
    resolve_scenes_per_day,
    scene_run_key,
    scene_selection_key,
    scenes_from_entry_ids,
    select_daily_scenes,
)
from backend.services.schedule.weekly_batch import (
    resolve_gm_preset,
    run_pending_weekly_batches,
    run_weekly_schedule_batch,
    week_key,
    week_start_of,
)

__all__ = [
    "PRESSURE_VALUES",
    "EventEntry",
    "PlanEntry",
    "SceneSlot",
    "canonical_state",
    "entries_from_template",
    "format_plan_lines",
    "format_scene_framing",
    "describe_day_override",
    "format_template_exceptions",
    "layer_has_offline",
    "max_overlapping_occupancy",
    "parse_event_line",
    "parse_plan_lines",
    "place_weekly_hidden_events",
    "resolve_gm_preset",
    "resolve_scenes_per_day",
    "DEFAULT_SCENES_PER_DAY",
    "run_pending_sudden_events",
    "run_pending_weekly_batches",
    "run_weekly_schedule_batch",
    "scene_run_key",
    "scene_selection_key",
    "scenes_from_entry_ids",
    "select_daily_scenes",
    "week_key",
    "week_start_of",
]
