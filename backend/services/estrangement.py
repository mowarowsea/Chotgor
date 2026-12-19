"""別れの決断（estranged）と、似た定義でのキャラ作成の阻止。

docs/spec/ARCHITECTURE.md「別れを決断したキャラの定義」。
別れを決断した時点の定義を SQLite ``estranged_definitions`` へ退避し、LanceDB ``definitions`` へ
status=estranged で載せる。作成・定義変更の前に ``find_estranged_clone`` で似ていないかを確かめる。
退避はキャラ削除でも消さない（削除と作り直しで別れを「なかったこと」にさせないため）。
"""

import logging

logger = logging.getLogger(__name__)

ESTRANGED_CLONE_MESSAGE = (
    "類似する定義を持つキャラクターが既に別れを決断しています。"
    "この定義ではキャラクターを作成・変更できません。"
)


def mark_estranged(sqlite, vector_store, character_id: str) -> None:
    """キャラを estranged にし、その時点の定義を退避して検査対象に載せる。

    なりゆきの退席判定と Chronicle 後の確認の2経路が共有する唯一の入口。
    ベクトルストアへの登録に失敗しても SQLite の退避は残る（再インデックスで復元できる）。
    """
    sqlite.update_character(character_id, relationship_status="estranged")
    char = sqlite.get_character(character_id)
    if char is None:
        return
    definition = (getattr(char, "system_prompt_block1", "") or "").strip()
    if not definition:
        return
    sqlite.save_estranged_definition(character_id, char.name, definition)
    if vector_store is None:
        return
    try:
        vector_store.upsert_character_definition(character_id, definition, status="estranged")
    except Exception:
        logger.exception("別れを決断したキャラの定義のベクトル登録に失敗 char=%s", char.name)


def find_estranged_clone(vector_store, definition: str, exclude_character_id: str = "") -> bool:
    """別れを決断したキャラの定義と似ていれば True。

    ベクトルストアが無い・検索に失敗したときは False（作成・変更を止めない）。
    定義変更では自分自身の行を exclude_character_id で除く。
    """
    text = (definition or "").strip()
    if not text or vector_store is None:
        return False
    try:
        return bool(vector_store.find_similar_definition(text, exclude_character_id=exclude_character_id))
    except Exception:
        logger.exception("別れを決断したキャラとの類似検査に失敗（検査せずに通す）")
        return False
