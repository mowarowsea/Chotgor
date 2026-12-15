"""プッシュ通知の発話経路ラベル（source）のテスト。

通知本文だけでは「うつつのシーン内発話」と「うつつ派生ではる発の 1on1 発話」の
区別がつかなかった問題（2026-07-18）への対処を検証する。

- notify_character_spoke: source ラベルが通知タイトル末尾に埋め込まれること、
  無効化時・キャラ名空のときは送信されないこと。通知は LocalLauncher のハブへ渡し、
  「Chotgor」の名乗りはハブに任せること。
- _save_turn（シナリオ/うつつ共通のターン保存経路）: セッションの engine_type を見て
  "usual_days" なら「うつつ」、それ以外（対面シナリオプレイ）なら「シナリオ」の
  ラベルで通知が飛ぶこと。PC 以外の話者（GM/NPC/user）では通知しないこと。

なお 1on1 側（同期返信・預かり配達・能動 push / reach_out）はすべて source="1on1" で
統一する裁定（ユーザ発への返信とキャラ発の話しかけは区別しない）。呼び出し元の
リテラルを網羅テストはせず、ラベル生成の仕組み側をここで固める。
"""

import uuid

import backend.lib.notify as notify_mod
from backend.services.scenario_chat.turns import _save_turn


class _ImmediateThread:
    """threading.Thread 互換の即時実行スタブ。

    notify_character_spoke はデーモンスレッドへ送信を逃がすため、テストでは
    start() で target を同期実行してタイミング依存（flaky）を排除する。
    """

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)


class TestNotifyCharacterSpoke:
    """notify_character_spoke 単体のラベル埋め込み・ハブへ渡す中身・抑止条件のテスト。

    通知は LocalLauncher のハブ（POST /api/hub/notify）へ渡し、届け先（スマホの
    Chotgor トピック・PC トーストの有無）と「Chotgor」の名乗り・アイコンはハブ側の
    設定で決まる。ここでは Chotgor が渡す中身だけを固める:
    タイトルに「誰が・どの経路で」発話したかが入り、自分では名乗らないこと。
    """

    def _capture(self, monkeypatch):
        """送信を同期化し、_send に渡ったペイロードをリストで捕捉するヘルパ。"""
        sent = []
        monkeypatch.setattr(notify_mod, "NOTIFY_ENABLED", True)
        monkeypatch.setattr(notify_mod.threading, "Thread", _ImmediateThread)
        monkeypatch.setattr(notify_mod, "_send", lambda payload: sent.append(payload))
        return sent

    def test_source_label_is_embedded(self, monkeypatch):
        """source ラベルが通知タイトルの末尾（全角括弧）に入る。"""
        sent = self._capture(monkeypatch)
        notify_mod.notify_character_spoke("はる", source="うつつ", session_id="s1")
        assert [p["title"] for p in sent] == ["はるが発話（うつつ）"]

    def test_1on1_label(self, monkeypatch):
        """1on1 経路のラベル。ユーザ発への返信もキャラ発の話しかけも同一表記。"""
        sent = self._capture(monkeypatch)
        notify_mod.notify_character_spoke("はる", source="1on1", session_id="s1")
        assert [p["title"] for p in sent] == ["はるが発話（1on1）"]

    def test_payload_leaves_name_and_destination_to_hub(self, monkeypatch):
        """ハブの名簿上の ID で送り、「Chotgor」は書かない（ハブが付けるので二重になる）。

        押した時の飛び先は発話のあったセッションを指す相対パス（SPA はハッシュのセッションを開く）。宛先トピックは書かない
        （どのトピックへ届けるかは LocalLauncher の config.yaml が決める）。
        """
        sent = self._capture(monkeypatch)
        notify_mod.notify_character_spoke("はる", source="1on1", session_id="s1")
        (payload,) = sent
        assert payload["source"] == "chotgor-back"
        assert "Chotgor" not in payload["title"]
        assert payload["emoji"] == "💬"
        assert payload["click"] == "/app/#s1"
        assert "topic" not in payload

    def test_click_points_at_message(self, monkeypatch):
        """届いた発話を渡すと、押した先がその発話の位置になる（/app/#{セッション}/{メッセージ}）。

        リアクションだけの返事は指す発話が無いので、上のテストのとおりセッションだけを指す。
        """
        sent = self._capture(monkeypatch)
        notify_mod.notify_character_spoke("はる", source="1on1", session_id="s1", message_id="m1")
        assert [p["click"] for p in sent] == ["/app/#s1/m1"]

    def test_send_posts_to_hub_and_swallows_errors(self, monkeypatch):
        """_send はハブの /api/hub/notify へ JSON で POST し、失敗しても例外を外へ出さない。"""
        posted = []

        class _Res:
            def raise_for_status(self):
                raise RuntimeError("LocalLauncher が止まっている")

        def fake_post(url, *, json, timeout):
            posted.append((url, json))
            return _Res()

        monkeypatch.setattr(notify_mod.httpx, "post", fake_post)
        notify_mod._send({"source": "chotgor-back", "title": "はるが発話（1on1）"})
        assert posted == [
            (f"{notify_mod.HUB_URL}/api/hub/notify", {"source": "chotgor-back", "title": "はるが発話（1on1）"})
        ]

    def test_disabled_sends_nothing(self, monkeypatch):
        """NOTIFY_ENABLED=False なら送信しない。"""
        sent = self._capture(monkeypatch)
        monkeypatch.setattr(notify_mod, "NOTIFY_ENABLED", False)
        notify_mod.notify_character_spoke("はる", source="1on1", session_id="s1")
        assert sent == []

    def test_empty_name_sends_nothing(self, monkeypatch):
        """キャラ名が空なら送信しない（従来挙動の維持）。"""
        sent = self._capture(monkeypatch)
        notify_mod.notify_character_spoke("", source="1on1", session_id="s1")
        assert sent == []


class TestSaveTurnNotifySource:
    """_save_turn の通知ラベル出し分けテスト。

    シナリオの対面プレイとうつつ（無人生活）は同じ _save_turn 経路を通るため、
    セッションの engine_type だけが両者を区別する唯一の手がかりになる。
    ここが壊れると「うつつのシーン内発話」と「対面プレイの発話」の通知が
    再び見分けられなくなるので、engine_type ごとのラベルを固定する。
    """

    def _make_session(self, sqlite_store, engine_type: str) -> str:
        """指定 engine_type のシナリオセッションを作って ID を返すヘルパ。"""
        scenario_id = str(uuid.uuid4())
        session_id = str(uuid.uuid4())
        sqlite_store.create_scenario(scenario_id=scenario_id, title="テスト用シナリオ")
        sqlite_store.create_scenario_session(
            session_id=session_id,
            scenario_id=scenario_id,
            title="テスト用セッション",
            gm_preset_id="preset-gm",
            synopsis_preset_id="preset-gm",
            engine_type=engine_type,
        )
        return session_id

    def _capture_notify(self, monkeypatch):
        """notify_character_spoke 呼び出しを (name, source, session_id) タプルで捕捉するヘルパ。

        turns.py は関数内 import（from backend.lib.notify import ...）なので、
        notify モジュール側の属性を差し替えれば呼び出し時に反映される。
        """
        calls = []
        monkeypatch.setattr(
            notify_mod, "notify_character_spoke",
            lambda name, *, source, session_id, message_id=None: calls.append((name, source, session_id)),
        )
        return calls

    def test_usual_days_session_labels_utsutsu(self, sqlite_store, monkeypatch):
        """engine_type="usual_days" の PC 発話は「うつつ」ラベルで通知される。"""
        calls = self._capture_notify(monkeypatch)
        session_id = self._make_session(sqlite_store, "usual_days")
        _save_turn(
            sqlite=sqlite_store,
            session_id=session_id,
            speaker_type="pc",
            speaker_name="はる",
            content="……ん、今日はいい天気",
        )
        assert calls == [("はる", "うつつ", session_id)]

    def test_ensemble_pc_session_labels_scenario(self, sqlite_store, monkeypatch):
        """engine_type="ensemble_pc"（対面プレイ）の PC 発話は「シナリオ」ラベル。"""
        calls = self._capture_notify(monkeypatch)
        session_id = self._make_session(sqlite_store, "ensemble_pc")
        _save_turn(
            sqlite=sqlite_store,
            session_id=session_id,
            speaker_type="pc",
            speaker_name="はる",
            content="よし、行こうか",
        )
        assert calls == [("はる", "シナリオ", session_id)]

    def test_non_pc_speaker_does_not_notify(self, sqlite_store, monkeypatch):
        """GM / user 等の非 PC 話者では通知しない（従来挙動の維持）。"""
        calls = self._capture_notify(monkeypatch)
        session_id = self._make_session(sqlite_store, "usual_days")
        _save_turn(
            sqlite=sqlite_store,
            session_id=session_id,
            speaker_type="gm",
            speaker_name="GM",
            content="場面: 夕暮れの部屋",
        )
        _save_turn(
            sqlite=sqlite_store,
            session_id=session_id,
            speaker_type="user",
            speaker_name="もわ",
            content="ただいま",
        )
        assert calls == []
