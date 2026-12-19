"""別れを決断したキャラの定義の退避と、似た定義でのキャラ作成・定義変更の阻止のテスト。

正は docs/spec/ARCHITECTURE.md「別れを決断したキャラの定義」。
以前は検査が REST 作成にしか無く、estranged で登録する経路も無いため実質働いていなかった。
ここでは次を保証する:
- mark_estranged が relationship_status を変え、定義を SQLite へ退避し、ベクトルストアへ status=estranged で登録する
- find_estranged_clone はベクトルストアが無い・壊れているときは通す（作成を止めない）
- REST の作成・定義変更、管理UI の作成・保存のどれでも、似た定義を拒む
- 管理UI の保存は、定義が変わっていないときは検査しない（自動保存のたびに embedding を叩かない）
"""

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient

from backend.api.characters import router as rest_router
from backend.api.ui import common as ui_common
from backend.api.ui.characters import router as ui_router
from backend.lib.optimistic_lock import character_fingerprint
from backend.services.estrangement import (
    ESTRANGED_CLONE_MESSAGE,
    find_estranged_clone,
    mark_estranged,
)

_TEMPLATES_DIR = str(Path(__file__).parent.parent / "backend" / "templates")
AJAX = {"X-Requested-With": "fetch"}


def _vector_store(similar: bool) -> MagicMock:
    """find_similar_definition が「似ている」かどうかを固定したベクトルストアの代役。"""
    vs = MagicMock()
    vs.find_similar_definition.return_value = (
        [{"character_id": "old", "distance": 0.01}] if similar else []
    )
    return vs


def _create(sqlite_store, name="はる", definition="ここに人格が書かれている") -> str:
    cid = str(uuid.uuid4())
    sqlite_store.create_character(character_id=cid, name=name, system_prompt_block1=definition)
    return cid


class TestMarkEstranged:
    """mark_estranged（別れの決断の唯一の入口）のテスト。

    なりゆきの退席判定と Chronicle 後の確認の2経路が共有する。管理UIで作ったキャラは
    LanceDB に定義の行を持たないため、status の更新ではなく登録（upsert）でなければ検査が空振りする。
    """

    def test_saves_definition_and_registers_vector(self, sqlite_store):
        """relationship_status が estranged になり、定義が退避され、ベクトルストアへ estranged で載る。"""
        cid = _create(sqlite_store, definition="静かな図書館の司書")
        vs = MagicMock()

        mark_estranged(sqlite_store, vs, cid)

        assert sqlite_store.get_character(cid).relationship_status == "estranged"
        saved = sqlite_store.get_estranged_definition(cid)
        assert saved.definition == "静かな図書館の司書"
        assert saved.character_name == "はる"
        vs.upsert_character_definition.assert_called_once_with(
            cid, "静かな図書館の司書", status="estranged",
        )

    def test_empty_definition_is_not_saved(self, sqlite_store):
        """定義が空なら退避もベクトル登録もしない（比べる中身が無い）。状態だけは estranged になる。"""
        cid = _create(sqlite_store, definition="")
        vs = MagicMock()

        mark_estranged(sqlite_store, vs, cid)

        assert sqlite_store.get_character(cid).relationship_status == "estranged"
        assert sqlite_store.get_estranged_definition(cid) is None
        vs.upsert_character_definition.assert_not_called()

    def test_vector_failure_keeps_sqlite_copy(self, sqlite_store):
        """ベクトル登録が失敗しても SQLite の退避は残る（再インデックスで復元できる）。"""
        cid = _create(sqlite_store)
        vs = MagicMock()
        vs.upsert_character_definition.side_effect = RuntimeError("LanceDB 不調")

        mark_estranged(sqlite_store, vs, cid)

        assert sqlite_store.get_estranged_definition(cid) is not None


class TestFindEstrangedClone:
    """find_estranged_clone（作成・定義変更の前の検査）のテスト。

    ベクトルストアが使えないときは検査せずに通す方針（作成を止めない）を固定する。
    """

    def test_similar_returns_true(self):
        """似た estranged の定義があれば True。"""
        assert find_estranged_clone(_vector_store(similar=True), "定義") is True

    def test_not_similar_returns_false(self):
        """似たものが無ければ False。"""
        assert find_estranged_clone(_vector_store(similar=False), "定義") is False

    def test_no_vector_store_passes(self):
        """ベクトルストアが無ければ False（通す）。"""
        assert find_estranged_clone(None, "定義") is False

    def test_empty_definition_passes(self):
        """空の定義は検索せずに False。"""
        vs = _vector_store(similar=True)
        assert find_estranged_clone(vs, "  ") is False
        vs.find_similar_definition.assert_not_called()

    def test_search_error_passes(self):
        """検索が例外を投げても False（通す）。"""
        vs = MagicMock()
        vs.find_similar_definition.side_effect = RuntimeError("embedding 不調")
        assert find_estranged_clone(vs, "定義") is False

    def test_exclude_self_is_forwarded(self):
        """定義変更では自分自身の行を除くよう exclude_character_id を渡す。"""
        vs = _vector_store(similar=False)
        find_estranged_clone(vs, "定義", exclude_character_id="me")
        vs.find_similar_definition.assert_called_once_with("定義", exclude_character_id="me")


@pytest.fixture
def rest_client(sqlite_store):
    """REST のキャラ API だけを載せたテストクライアント。vector_store は各テストで差し込む。"""
    app = FastAPI()
    app.include_router(rest_router)
    app.state.sqlite = sqlite_store
    return app, TestClient(app)


class TestRestApi:
    """REST（POST /api/characters・PATCH /api/characters/{id}）での阻止のテスト。"""

    def test_create_similar_is_409(self, rest_client, sqlite_store):
        """似た定義での作成は 409 で、キャラは作られない。"""
        app, client = rest_client
        app.state.vector_store = _vector_store(similar=True)

        res = client.post("/api/characters/", json={"name": "ハル", "system_prompt_block1": "似た定義"})

        assert res.status_code == 409
        assert res.json()["detail"] == ESTRANGED_CLONE_MESSAGE
        assert sqlite_store.get_character_by_name("ハル") is None

    def test_create_not_similar_succeeds_without_registering(self, rest_client, sqlite_store):
        """似ていなければ作成でき、通常キャラの定義は LanceDB へ登録しない。"""
        app, client = rest_client
        app.state.vector_store = _vector_store(similar=False)

        res = client.post("/api/characters/", json={"name": "ナツ", "system_prompt_block1": "別の定義"})

        assert res.status_code == 201
        app.state.vector_store.upsert_character_definition.assert_not_called()

    def test_patch_to_similar_definition_is_409(self, rest_client, sqlite_store):
        """既存キャラの定義を似せる変更は 409 で、定義は変わらない。自分自身は検索から除く。"""
        app, client = rest_client
        cid = _create(sqlite_store, definition="元の定義")
        app.state.vector_store = _vector_store(similar=True)

        res = client.patch(f"/api/characters/{cid}", json={"system_prompt_block1": "似た定義"})

        assert res.status_code == 409
        assert sqlite_store.get_character(cid).system_prompt_block1 == "元の定義"
        app.state.vector_store.find_similar_definition.assert_called_once_with(
            "似た定義", exclude_character_id=cid,
        )


@pytest.fixture
def ui_client(sqlite_store, monkeypatch):
    """管理UI のキャラ編集ルーターと実テンプレートを載せたテストクライアント（リダイレクトは追わない）。"""
    monkeypatch.setattr(ui_common, "templates", Jinja2Templates(directory=_TEMPLATES_DIR))
    app = FastAPI()
    app.include_router(ui_router)
    app.state.sqlite = sqlite_store
    return app, TestClient(app, follow_redirects=False)


class TestAdminUi:
    """管理UI（/ui/characters/new・/ui/characters/{id}）での阻止のテスト。

    管理UI はサーバ側で直接 SQLite に書くため REST の検査を通らない。以前はここが抜け道だった。
    """

    def test_create_similar_rerenders_form_with_warning(self, ui_client, sqlite_store):
        """似た定義での作成は 409 でフォームを警告つきで描き直し、キャラは作られない。"""
        app, client = ui_client
        app.state.vector_store = _vector_store(similar=True)

        res = client.post("/ui/characters/new", data={"name": "ハル", "system_prompt_block1": "似た定義"})

        assert res.status_code == 409
        assert ESTRANGED_CLONE_MESSAGE in res.text
        assert sqlite_store.get_character_by_name("ハル") is None

    def test_create_not_similar_succeeds(self, ui_client, sqlite_store):
        """似ていなければ従来どおり作成して一覧へ戻る。"""
        app, client = ui_client
        app.state.vector_store = _vector_store(similar=False)

        res = client.post("/ui/characters/new", data={"name": "ナツ", "system_prompt_block1": "別の定義"})

        assert res.status_code == 303
        assert sqlite_store.get_character_by_name("ナツ") is not None

    def test_autosave_similar_definition_is_422_and_saves_nothing(self, ui_client, sqlite_store):
        """自動保存で定義を似せると 422 と文言を返し、同じ送信のほかの項目も保存しない。"""
        app, client = ui_client
        cid = _create(sqlite_store, definition="元の定義")
        app.state.vector_store = _vector_store(similar=True)

        res = client.post(
            f"/ui/characters/{cid}",
            data={
                "name": "改名",
                "system_prompt_block1": "似た定義",
                "_fp": character_fingerprint(sqlite_store, cid),
            },
            headers=AJAX,
        )

        assert res.status_code == 422
        assert res.json() == {"ok": False, "message": ESTRANGED_CLONE_MESSAGE}
        char = sqlite_store.get_character(cid)
        assert char.system_prompt_block1 == "元の定義"
        assert char.name == "はる"

    def test_autosave_without_definition_change_skips_check(self, ui_client, sqlite_store):
        """定義が変わっていない自動保存では検査（embedding）を呼ばない。"""
        app, client = ui_client
        cid = _create(sqlite_store, definition="元の定義")
        app.state.vector_store = _vector_store(similar=True)

        res = client.post(
            f"/ui/characters/{cid}",
            data={
                "name": "はる",
                "system_prompt_block1": "元の定義",
                "_fp": character_fingerprint(sqlite_store, cid),
            },
            headers=AJAX,
        )

        assert res.status_code == 200
        app.state.vector_store.find_similar_definition.assert_not_called()
