"""設定 UI — ダッシュボード＆キャラクター管理ページ。

キャラクターの作成・編集・削除フォームと、それらが使う
フォーム解釈ヘルパーを提供する。
"""

import asyncio
import json
import uuid
from datetime import date

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from backend.api.ui.common import (
    _bubble_color_owners,
    _conflict_response,
    _is_ajax,
    _parse_bubble_color,
    _read_image_data,
    _save_response,
    get_templates,
)
from backend.lib.log_context import current_log_target, new_message_id
from backend.lib.optimistic_lock import character_fingerprint, verify
from backend.providers.registry import PROVIDER_LABELS
from backend.services.character_query import ask_character
from backend.services.estrangement import ESTRANGED_CLONE_MESSAGE, find_estranged_clone
from backend.services.schedule.scene_selection import DEFAULT_SCENES_PER_DAY

router = APIRouter(prefix="/ui", tags=["ui"])


# --- Characters ---

@router.get("/characters", response_class=HTMLResponse)
async def characters_list(request: Request):
    """キャラクター一覧ページ（旧 index。index はダッシュボードに譲った）。"""
    chars = request.app.state.sqlite.list_characters()
    return get_templates().TemplateResponse(
        request,
        "characters.html",
        {"characters": chars},
    )

@router.get("/characters/new", response_class=HTMLResponse)
async def new_character_form(request: Request):
    return _render_new_form(request)


def _render_new_form(request: Request, error: str | None = None, status_code: int = 200):
    model_presets = request.app.state.sqlite.list_model_presets()
    return get_templates().TemplateResponse(
        request,
        "character_edit.html",
        {
            "error": error,
            "character": None,
            "action": "/ui/characters/new",
            "model_presets": model_presets,
            "provider_labels": PROVIDER_LABELS,
            # 新規作成時はまだうつつが存在しない（空の既定値でフォームを描画する）
            "usual_scenario": None,
            "usual_config": {},
            "default_scenes_per_day": DEFAULT_SCENES_PER_DAY,
            # スウォッチUIの「使用中」表示用（色 → その色を選んでいるキャラ名）。
            "bubble_color_owners": _bubble_color_owners(
                request.app.state.sqlite.list_characters()
            ),
        },
        status_code=status_code,
    )


@router.post("/characters/new")
async def create_character(request: Request):
    form = await request.form()
    name = (form.get("name") or "").strip()
    if not name:
        return RedirectResponse(url="/ui/characters/new", status_code=303)

    if await asyncio.to_thread(
        find_estranged_clone,
        getattr(request.app.state, "vector_store", None),
        form.get("system_prompt_block1", ""),
    ):
        return _render_new_form(request, error=ESTRANGED_CLONE_MESSAGE, status_code=409)

    image_data = await _read_image_data(form)

    char_id = str(uuid.uuid4())
    ghost_model = form.get("ghost_model") or None
    judge_preset_id = form.get("judge_preset_id") or None

    request.app.state.sqlite.create_character(
        character_id=char_id,
        name=name,
        system_prompt_block1=form.get("system_prompt_block1", ""),
        ghost_model=ghost_model,
        image_data=image_data,
        judge_preset_id=judge_preset_id,
        user_label=(form.get("user_label") or "").strip(),
        user_position=(form.get("user_position") or "").strip(),
        user_visibility_note=(form.get("user_visibility_note") or "").strip(),
    )
    # 会話外行動メニュー（めぐり Phase 6）: create_character は既定引数を持たないため
    # 作成直後に付け足す（全 OFF なら None のままで何もしない）。
    action_menu = _build_action_menu(form)
    if action_menu:
        request.app.state.sqlite.update_character(char_id, action_menu=action_menu)
    # 生活時間割（めぐり / Aliveness §5.1）も同様に、指定があれば作成直後に付け足す。
    availability_schedule = _parse_availability_schedule(form)
    if availability_schedule:
        request.app.state.sqlite.update_character(
            char_id, availability_schedule=availability_schedule
        )
    # 生活カレンダー（Living Schedule）有効化トグル。既定 OFF なので ON のときだけ付け足す。
    if form.get("living_schedule_enabled"):
        request.app.state.sqlite.update_character(char_id, living_schedule_enabled=1)
    # 発話予約（speak_later）有効化トグルも同様（既定 OFF のオプトイン）。
    if form.get("speak_later_enabled"):
        request.app.state.sqlite.update_character(char_id, speak_later_enabled=1)
    # バブル配色スロット。create_character は引数を持たないので、指定時のみ後追いで入れる。
    bubble_color = _parse_bubble_color(form)
    if bubble_color is not None:
        request.app.state.sqlite.update_character(char_id, bubble_color=bubble_color)
    # 同一フォームに同梱された うつつ（生活世界）設定も併せて保存する。
    _persist_usual_world(request.app.state.sqlite, char_id, name, form)
    return RedirectResponse(url="/ui/characters", status_code=303)


@router.get("/characters/{character_id}", response_class=HTMLResponse)
async def edit_character_form(request: Request, character_id: str):
    char = request.app.state.sqlite.get_character(character_id)
    if not char:
        return RedirectResponse(url="/ui/characters", status_code=303)
    model_presets = request.app.state.sqlite.list_model_presets()
    # うつつ（Usual Days）世界の現在設定。未作成なら None。
    usual_scenario = request.app.state.sqlite.get_usual_scenario(character_id)
    usual_config = (getattr(usual_scenario, "usual_config", None) or {}) if usual_scenario else {}
    return get_templates().TemplateResponse(
        request,
        "character_edit.html",
        {
            "character": char,
            "action": f"/ui/characters/{character_id}",
            "model_presets": model_presets,
            "provider_labels": PROVIDER_LABELS,
            "usual_scenario": usual_scenario,
            "usual_config": usual_config,
            "default_scenes_per_day": DEFAULT_SCENES_PER_DAY,
            # 楽観ロックの指紋（hidden で往復させ、他端末の変更の巻き戻しを検出する）
            "fingerprint": character_fingerprint(request.app.state.sqlite, character_id),
            # スウォッチUIの「使用中」表示用（色 → その色を選んでいるキャラ名）。
            "bubble_color_owners": _bubble_color_owners(
                request.app.state.sqlite.list_characters()
            ),
        },
    )


@router.post("/characters/{character_id}")
async def update_character(request: Request, character_id: str):
    form = await request.form()
    sqlite = request.app.state.sqlite

    # 楽観ロック: 別端末が同じ項目を変えていたら、古いフォーム内容で巻き戻さない。
    # 自動保存はフォーム全体を送るため、放置したタブが他端末の変更を丸ごと潰しうる。
    if not verify(form, character_fingerprint(sqlite, character_id)):
        return _conflict_response(request, form, f"/ui/characters/{character_id}")

    new_definition = form.get("system_prompt_block1", "")
    existing = sqlite.get_character(character_id)
    if (
        existing is not None
        and new_definition.strip() != (existing.system_prompt_block1 or "").strip()
        and await asyncio.to_thread(
            find_estranged_clone,
            getattr(request.app.state, "vector_store", None),
            new_definition,
            character_id,
        )
    ):
        return _estranged_clone_response(request, character_id)

    ghost_model = form.get("ghost_model") or None
    judge_preset_id = form.get("judge_preset_id") or None

    update_kwargs: dict = dict(
        system_prompt_block1=form.get("system_prompt_block1", ""),
        ghost_model=ghost_model,
        judge_preset_id=judge_preset_id,
        user_label=(form.get("user_label") or "").strip(),
        user_position=(form.get("user_position") or "").strip(),
        user_visibility_note=(form.get("user_visibility_note") or "").strip(),
        # 対面モード状態。未チェックなら 0。
        face_to_face_mode=1 if form.get("face_to_face_mode") else 0,
        # 会話外行動メニュー（めぐり Phase 6）: 個別 ON/OFF トグル。全 OFF なら NULL。
        action_menu=_build_action_menu(form),
        # 生活時間割（めぐり / Aliveness §5.1）: 応答できない時間帯。空なら NULL（常時可）。
        availability_schedule=_parse_availability_schedule(form),
        # 生活カレンダー（Living Schedule）有効化トグル。未チェックなら 0（従来挙動）。
        living_schedule_enabled=1 if form.get("living_schedule_enabled") else 0,
        # 発話予約（speak_later）有効化トグル。未チェックなら 0（既定 OFF）。
        speak_later_enabled=1 if form.get("speak_later_enabled") else 0,
        # チャットバブルの配色スロット。「自動」選択なら None に戻す。
        bubble_color=_parse_bubble_color(form),
    )
    # 名前は空欄なら更新しない（自動保存中の一時的な空入力で名前を消さない）。
    name = (form.get("name") or "").strip()
    if name:
        update_kwargs["name"] = name
    new_image = await _read_image_data(form)
    if new_image:
        update_kwargs["image_data"] = new_image
    elif form.get("remove_image"):
        # 削除フラグが立っている場合は画像をクリアする
        update_kwargs["image_data"] = None

    # 対面モード背景画像（複数・ラベル付き）: 既存配列のラベル更新・削除と新規追加を
    # フォームから組み立てる（なりゆき ambience Step 3）。
    # face_bg_form_present マーカーが無い POST（背景セクションを含まない別経路の
    # フォーム）では配列に触らない — keep フィールド欠落を全削除と誤認しないため。
    if form.get("face_bg_form_present"):
        existing_char = sqlite.get_character(character_id)
        update_kwargs["face_to_face_bg_images"] = await _build_face_bg_images(
            form, getattr(existing_char, "face_to_face_bg_images", None) or []
        )

    sqlite.update_character(character_id, **update_kwargs)
    if not update_kwargs["face_to_face_mode"]:
        # 対面を切ったら眠り・起床マーカーも消す（古いマーカーが次の対面へ残らないように）
        from backend.services.gate.face_to_face_sleep import clear_sleep_markers
        clear_sleep_markers(sqlite, character_id)
    # 同一フォームに同梱された うつつ（生活世界）設定も併せて保存する。
    # PC 枠の名前には更新後の最新キャラ名を使う。
    char = sqlite.get_character(character_id)
    if char:
        _persist_usual_world(sqlite, character_id, char.name, form)
    # 保存後の指紋を返し、開いたままのフォームを最新状態に追従させる。
    return _save_response(request, "/ui/characters", character_fingerprint(sqlite, character_id))


def _estranged_clone_response(request: Request, character_id: str):
    """定義を別れを決断したキャラに似せる保存を拒む。何も保存しない。

    自動保存には 422 と文言（autosave.js が状態表示に出す）、通常送信には編集画面へ戻す。
    """
    if _is_ajax(request):
        return JSONResponse({"ok": False, "message": ESTRANGED_CLONE_MESSAGE}, status_code=422)
    return RedirectResponse(url=f"/ui/characters/{character_id}", status_code=303)


async def _build_face_bg_images(form, existing: list) -> list | None:
    """フォームから対面背景画像の配列（[{label, image}]）を組み立てる。

    既存エントリはフォームの face_bg_keep_{idx}（"1"=残す）と face_bg_label_{idx}
    （ラベル編集）を反映する。keep が "1" でないエントリは削除扱い。
    face_bg_new_file + face_bg_new_label があれば末尾に新規追加する。

    落とし穴: 既存エントリの idx はフォーム描画時点の配列位置。削除・追加のたびに
    UI 側でページを再読込して idx を振り直す前提（character_edit.html 参照）。

    Returns:
        新しい配列。空になった場合は None（NULL 保存 = 背景なし）。
    """
    entries: list[dict] = []
    for idx, entry in enumerate(existing):
        if form.get(f"face_bg_keep_{idx}") != "1":
            continue
        label = (form.get(f"face_bg_label_{idx}") or "").strip()
        entries.append({"label": label, "image": entry.get("image", "")})
    new_image = await _read_image_data(form, field="face_bg_new_file")
    if new_image:
        new_label = (form.get("face_bg_new_label") or "").strip()
        entries.append({"label": new_label, "image": new_image})
    return entries or None


def _build_action_menu(form) -> dict | None:
    """フォームから会話外行動メニュー（めぐり Phase 6）の設定 dict を組み立てる。

    Args:
        form: リクエストフォーム（action_menu_<トグルキー> のチェックボックス。キーは行動メニュー台帳）。

    Returns:
        {トグルキー: bool}（キーは services.actions.ACTION_MENU_KEYS）。
        全 OFF なら None（NULL 保存 = オプトインの既定状態）。
    """
    from backend.services.actions import ACTION_MENU_KEYS

    menu = {key: bool(form.get(f"action_menu_{key}")) for key in ACTION_MENU_KEYS}
    return menu if any(menu.values()) else None


# 生活時間割の曜日キー（Python weekday() 順に対応。availability ゲートと同じ並び）。
_SCHEDULE_WEEKDAY_KEYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

# 時間帯ブロックに付与できる state（生活カレンダー Phase 0・schedule.md §2）。
# テンプレ層シードとして週次バッチ（Phase 3）が参照する。既定は active。
_SCHEDULE_STATES = ("OnTime", "active", "busy", "offline")


def _valid_hhmm(value: str) -> bool:
    """"HH:MM" 文字列が 00:00〜23:59 の妥当な時刻かを判定する。"""
    try:
        h, m = map(int, value.split(":"))
    except (ValueError, AttributeError):
        return False
    return 0 <= h < 24 and 0 <= m < 60


def _parse_schedule_exceptions(parsed: dict, today: date) -> dict:
    """例外日（schedule.md §2）を検証・正規化する。過ぎた日付は捨てる。

    「テンプレを書き換えて翌週に戻す」運用をやめるための機構なので、**戻し忘れが
    起きないよう過去日をここで落とす**（保存のたびに掃除される）。

    Args:
        parsed: フォーム由来の生活時間割 dict（"exceptions" を持ちうる）。
        today: 基準日（これより前の例外日は捨てる）。

    Returns:
        {"2026-08-12": {"as": "sun", "label": "お盆休み"}} 形式。該当なしなら空 dict。
    """
    raw = parsed.get("exceptions")
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        try:
            day = date.fromisoformat(str(key))
        except (ValueError, TypeError):
            continue
        if day < today:
            continue  # 過ぎた例外日は自動で消す（戻し忘れ対策）
        as_key = str(value.get("as") or "").strip().lower()
        if as_key not in _SCHEDULE_WEEKDAY_KEYS and as_key != "off":
            continue
        item = {"as": as_key}
        label = str(value.get("label") or "").strip()
        if label:
            item["label"] = label
        out[day.isoformat()] = item
    return out


def _parse_availability_schedule(form) -> dict | None:
    """フォームの生活時間割（めぐり / Aliveness §5.1）を検証して dict へ変換する。

    UI 側の JS が編集内容を availability_schedule_json（隠しフィールド）へ
    直列化して送る。ここでは曜日キー・時刻フォーマットを検証し、壊れた
    ブロックを捨てて正規化する。応答できない時間帯が1つも無ければ None
    （＝常時応答可能。NULL 保存）。

    Args:
        form: リクエストフォーム（availability_schedule_json を持つ）。

    Returns:
        {"mon": [{"from": "09:00", "to": "18:00", "label": "仕事"}], ...,
        "holidays_as": "sun", "exceptions": {"2026-08-12": {"as": "sun"}}} 形式の dict。
        空 / 不正 / 全曜日空なら None。
    """
    raw = (form.get("availability_schedule_json") or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    schedule: dict = {}
    for day in _SCHEDULE_WEEKDAY_KEYS:
        blocks = parsed.get(day)
        if not isinstance(blocks, list):
            continue
        clean_blocks: list = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            frm = str(b.get("from") or "").strip()
            to = str(b.get("to") or "").strip()
            # 開始・終了が両方妥当な時刻のブロックだけ採用（半端な入力は捨てる）。
            if not _valid_hhmm(frm) or not _valid_hhmm(to):
                continue
            block = {"from": frm, "to": to}
            label = str(b.get("label") or "").strip()
            if label:
                block["label"] = label
            # 任意の state（テンプレ層シード用）。既定 active は冗長なので載せない。
            state = str(b.get("state") or "").strip()
            if state in _SCHEDULE_STATES and state != "active":
                block["state"] = state
            clean_blocks.append(block)
        if clean_blocks:
            schedule[day] = clean_blocks
    exceptions = _parse_schedule_exceptions(parsed, date.today())
    # 曜日テンプレが空なら例外日・祝日指定は上書きする相手が無いので載せない
    if exceptions and schedule:
        schedule["exceptions"] = exceptions
    holidays_as = str(parsed.get("holidays_as") or "").strip().lower()
    if schedule and (holidays_as in _SCHEDULE_WEEKDAY_KEYS or holidays_as == "off"):
        schedule["holidays_as"] = holidays_as
    return schedule or None


# ユーザPC枠（不在の人物）の description 先頭に必ず付ける不在マーカー。
# うつつ＝ユーザがそばにいない時間なので、ユーザは「ターンを取らない不在の PC」として
# GM に提示する。format_pc_summary が description を 80 文字で切り詰めるため、最重要の
# 「不在・描かない」を先頭に置き、後続の位置づけ（役職・関係）が切れても指示が残るようにする。
_USUAL_USER_ABSENT_PREFIX = "【この場面に不在・姿/言動を描かない】"


def _compose_usual_user_description(position: str) -> str:
    """ユーザPC枠（不在の人物）の description を「不在マーカー＋位置づけ」で組み立てる。

    Args:
        position: ユーザの位置づけ（役職・関係・接触の仕方などの短い識別情報）。
            別名（例: 太郎＝主任）で呼ばれても GM が同一人物と分かるための手がかり。

    Returns:
        不在マーカーを先頭に、位置づけを後続させた説明文。
    """
    position = (position or "").strip()
    return f"{_USUAL_USER_ABSENT_PREFIX}{position}" if position else _USUAL_USER_ABSENT_PREFIX


def _parse_usual_form(
    form,
    character_name: str,
    user_label: str = "",
    user_position: str = "",
) -> tuple[dict, dict]:
    """うつつ（生活世界）フォームを scenario 更新用 dict と usual_config dict に変換する。

    Args:
        form: FastAPI のフォームデータ。
        character_name: 主人公 PC 枠の名前に使うキャラ名。
        user_label: ユーザの呼称（characters.user_label）。空ならユーザ PC 枠を作らない。
        user_position: ユーザの位置づけ（characters.user_position）。空でも呼称があれば user 枠は作る。

    Returns:
        (scenario_kwargs, usual_config) のタプル。
        scenario_kwargs は create_scenario / update_scenario に渡すフィールド群。
    """
    # スロット時刻: カンマ/改行区切りの "HH:MM" を配列化
    slots_raw = (form.get("usual_slots") or "").replace("\n", ",")
    slots = [s.strip() for s in slots_raw.split(",") if s.strip()]

    # 突発イベントのシード: 1 行 1 件
    cats = [c.strip() for c in (form.get("usual_event_categories") or "").splitlines() if c.strip()]

    def _num(key: str, default):
        """フォーム値を数値化（空・不正なら default）。"""
        raw = (form.get(key) or "").strip()
        if not raw:
            return default
        try:
            return type(default)(raw)
        except (TypeError, ValueError):
            return default

    def _int_or_none(key: str):
        """フォーム値を int 化（空・不正なら None）。

        履歴上限のように「空欄 = 設定既定に委ねる（NULL 保存）」を表したい列で使う。
        既定値を型として持てない _num（type(None) が使えない）と用途が異なる。
        """
        raw = (form.get(key) or "").strip()
        if not raw:
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    usual_config = {
        "enabled": bool(form.get("usual_enabled")),
        "slots": slots,
        # 生活カレンダー有効キャラの1日のシーン回数（Phase 4・§8）。手動 slots に依らず
        # その日の予定からシーンを選ぶ枠数。未入力・0 は既定回数（resolve_scenes_per_day）。
        "scenes_per_day": _num("usual_scenes_per_day", 0),
        "event_categories": cats,
        "event_probability": _num("usual_event_probability", 0.0),
        # キー名は「レスポンス」軸（= LLM 呼出回数の上限）。話者ブロック単位の「ターン」とは別軸。
        # 旧キー max_turns_per_scene は service 側の読み出しで後方互換フォールバック。
        "max_responses_per_scene": _num("usual_max_responses", 8),
        "gm_preset_id": (form.get("usual_gm_preset_id") or "").strip(),
        "pc_preset_id": (form.get("usual_pc_preset_id") or "").strip(),
        # あらすじ蒸留用（空なら GM プリセットに委ねる）。うつつは無人ゆえフロントから
        # 蒸留モデルを選ぶ導線がないため、ここが唯一の設定箇所。
        "synopsis_preset_id": (form.get("usual_synopsis_preset_id") or "").strip(),
    }

    # 主人公 PC 枠（1 枠固定）。description はこの世界での人物像・知っていること。
    pc_slots = [{
        "slot_id": "pc1",
        "name": character_name,
        "description": (form.get("usual_pc_description") or "").strip(),
    }]
    # ユーザ PC 枠（不在の人物）。うつつ＝ユーザがそばにいない時間なので、ユーザは
    # 「レスポンス順を取らない不在の PC」として GM に提示し、GM の「PC を代弁しない」保護を効かせる。
    # 呼称（characters.user_label）が空ならユーザ枠は作らない。位置づけ
    # （characters.user_position）は別名識別のための手がかり。
    user_label_clean = (user_label or "").strip()
    if user_label_clean:
        pc_slots.append({
            "slot_id": "user",
            "name": user_label_clean,
            "description": _compose_usual_user_description(user_position or ""),
        })
    # 履歴上限（あらすじ起稿タイミングの実質的なノブ）。
    # うつつは無人ゆえユーザがプリセットを選んで蒸留を起動できないため、
    # シーン完走ごとに閾値（上限 × SYNOPSIS_AUTO_TRIGGER_RATIO）判定で自動蒸留する。
    # この上限を縮めるほど早く・頻繁にあらすじが起稿される。空欄なら設定既定に委ねる
    # （resolve_history_limits が None を既定値へフォールバック）。
    scenario_kwargs = {
        "scenario": (form.get("usual_world") or "").strip() or None,
        "pc_slots": pc_slots,
        "usual_config": usual_config,
        "history_max_turns": _int_or_none("usual_history_max_turns"),
    }
    return scenario_kwargs, usual_config


def _usual_has_content(scenario_kwargs: dict, usual_config: dict) -> bool:
    """うつつフォームに保存すべき実体があるかを判定する。

    キャラ作成・編集のたびに空のうつつシナリオが量産されるのを防ぐためのガード。
    有効化トグル・世界設定・スロット・イベント種・主人公像のいずれかが入力されていれば
    実体ありとみなす。

    Args:
        scenario_kwargs: _parse_usual_form が返す scenario 更新用フィールド群。
        usual_config: _parse_usual_form が返す usual_config dict。

    Returns:
        保存すべき内容があれば True。
    """
    pc_slots = scenario_kwargs.get("pc_slots") or []
    pc_description = pc_slots[0].get("description") if pc_slots else ""
    # ユーザPC枠（不在の人物）だけが入力された場合も保存対象とみなす。
    has_user_slot = any(s.get("slot_id") == "user" for s in pc_slots)
    return bool(
        usual_config.get("enabled")
        or scenario_kwargs.get("scenario")
        or usual_config.get("slots")
        or usual_config.get("event_categories")
        or pc_description
        or has_user_slot
    )


def _persist_usual_world(sqlite, character_id: str, character_name: str, form) -> None:
    """うつつ（生活世界）設定を find-or-create で保存する。

    キャラクター作成・更新フォームに同梱された うつつ フィールドを解釈し、
    owner_character_id 付きのうつつシナリオを作成・更新する（1 キャラ 1 世界、plan §2）。
    汎用シナリオ一覧には出ない（owner 付き除外）。既存シナリオがあれば常に更新し、
    無ければ実体がある場合のみ作成する（未設定キャラの編集で空シナリオを作らないため）。

    ユーザ PC 枠（不在の人物）は Chapter 1 の characters.user_label/user_position が
    source of truth。この関数は呼び出し時点の characters の値から pc_slots[user] を
    毎回再構築する（form からは読まない）。Chapter 1 を編集したら pc_slots[user] が
    自動同期する。

    Args:
        sqlite: SQLite ストア。
        character_id: オーナーキャラクターID。
        character_name: 主人公 PC 枠の名前に使うキャラ名。
        form: await request.form() の結果。
    """
    # Chapter 1 の characters.user_label/user_position を pc_slots[user] の素材として使う。
    char = sqlite.get_character(character_id)
    user_label = (getattr(char, "user_label", "") or "") if char else ""
    user_position = (getattr(char, "user_position", "") or "") if char else ""
    scenario_kwargs, usual_config = _parse_usual_form(
        form, character_name, user_label=user_label, user_position=user_position,
    )
    existing = sqlite.get_usual_scenario(character_id)
    if existing:
        sqlite.update_scenario(existing.id, **scenario_kwargs)
        # うつつ設定の GM/PC プリセットを既存 active セッションへ追従（後勝ちルール）。
        # 本来 FrontUI からは触れない建付けなので Backend 保存が常に最新値となる。
        from backend.services.scenario_chat.service import sync_usual_session_presets
        refreshed = sqlite.get_scenario(existing.id)
        if refreshed is not None:
            sync_usual_session_presets(sqlite, refreshed)
    elif _usual_has_content(scenario_kwargs, usual_config):
        sqlite.create_scenario(
            scenario_id=str(uuid.uuid4()),
            title=f"{character_name} のうつつ",
            owner_character_id=character_id,
            **scenario_kwargs,
        )


@router.post("/characters/{character_id}/delete")
async def delete_character(request: Request, character_id: str):
    """キャラクターと、紐づく全データをカスケード削除する（SQLite → LanceDB の順）。"""
    # playground の後片付けは docker（WSL）を最大で数十秒待つため、ループを塞がないよう別スレッドで回す
    await asyncio.to_thread(
        request.app.state.memory_manager.delete_character_with_inscribed_memories,
        character_id, uploads_dir=request.app.state.uploads_dir,
    )
    return RedirectResponse(url="/ui/characters", status_code=303)


# キャラ本人に「ユーザを周囲にどう伝えてる？」と問い、返答を user_visibility_note の
# 下書きとして返す問い合わせ用プロンプト。1on1 と同等のシステムプロンプト
# （Working Memory・記憶想起含む）で送る（character_query 原則）。
_ASK_VISIBILITY_PROMPT = (
    "あなたは普段、ユーザ（{user_label}）のことを、周囲の人"
    "（同僚・友人・家族・知人・近所の人など、あなたの日常で関わる人々）に"
    "どんなふうに伝えていますか？\n"
    "\n"
    "もし伝えているなら、3文程度であなたの言葉でそのまま書いてください。"
    "相手によって明かす範囲を変えているなら、それも書いてくれて構いません"
    "（例:「親しい友人には何でも話すが、職場では同居人がいるとだけ伝えている」）。\n"
    "\n"
    "「完全に秘匿していて誰にも明かしていない」も、もちろん答えとしてアリです。"
    "その場合は『完全に秘匿している』と書いてください。\n"
    "\n"
    "ここに書いたあなたの言葉は、あなたが居ない時間の世界（うつつ）で、"
    "周囲の人があなたにユーザのことを聞いてくるか・話題に出すかどうかの"
    "手がかりになります。"
)


@router.post("/characters/{character_id}/ask_visibility")
async def ask_user_visibility(request: Request, character_id: str):
    """キャラ本人に「ユーザを周囲にどう伝えてる？」と問い、返答テキストを JSON で返す。

    キャラ編集画面の `user_visibility_note` 入力欄の「キャラに聞く」ボタンが叩く。
    返答はそのまま下書きとしてフロント側でテキストエリアへ流し込まれ、ユーザは
    内容を確認・編集して保存する（自動上書きはしない）。

    フィールドは原則キャラ自身が決めるべき領分という Chotgor 哲学に従い、
    本人の「声」を引き出す問いかけだけを行う（システムが代筆しない）。
    """
    state = request.app.state
    sqlite = state.sqlite
    char = sqlite.get_character(character_id)
    if not char:
        return JSONResponse({"error": "character_not_found"}, status_code=404)
    # 本人に「ユーザのこと」を聞くため preset は ghost_model を流用する
    # （chronicle / forget と同じ「内省・自己解釈」系の用途）。
    preset_id = (char.ghost_model or "").strip()
    if not preset_id:
        return JSONResponse(
            {"error": "ghost_model_unset",
             "message": "Ghost Model が未設定のため問い合わせできません。models 欄でいずれかのプリセットを ghost に指定してください。"},
            status_code=400,
        )
    settings = sqlite.get_all_settings()
    # この問い合わせは独立した LLM 呼出なので、debug log のフォルダ ID を fresh に切る
    # （chronicle/forget と同じパターン）。これをしないと "--------" の旧ログ溜めへ書かれ、
    # 過去エラーと混ざって /ui/logs が誤検出する。target はキャラ名で識別しやすくする。
    new_message_id()
    current_log_target.set(char.name)
    user_label = (char.user_label or settings.get("user_name") or "").strip() or "ユーザ"
    user_content = _ASK_VISIBILITY_PROMPT.format(user_label=user_label)
    # recall_query にも同じ問いを渡し、ユーザ関連の記憶を heat 想起させる
    # （周囲にどう話してきたか、過去の自分の振る舞いに照らして答えやすくする）。
    response_text = await ask_character(
        character_id=character_id,
        preset_id=preset_id,
        messages=[{"role": "user", "content": user_content}],
        sqlite=sqlite,
        settings=settings,
        memory_manager=getattr(state, "memory_manager", None),
        recall_query=user_content,
        feature_label="ask_visibility",
        working_memory_manager=getattr(state, "working_memory_manager", None),
    )
    if response_text is None:
        return JSONResponse(
            {"error": "llm_failed",
             "message": "LLM 呼び出しに失敗しました。ログを確認してください。"},
            status_code=502,
        )
    return JSONResponse({"text": response_text})


# --- Memories ---

