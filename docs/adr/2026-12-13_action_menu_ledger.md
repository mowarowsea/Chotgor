# 行動メニューを台帳にまとめる

> 状態: 採用
> 日付: 2026-12-13
> 仕様: [spec/aliveness.md](../spec/aliveness.md) §5.3
> 主なコード: `backend/services/actions/runner.py`（`ACTION_MENUS`）

## 背景

ponder を足した時点で、メニューの定義がトグルキー・タグの正規表現・設問の説明行・中身の説明行・
実行の `elif`・counterpart の三項演算子・帰還の方式の7か所に散っていた。トグルキーとタグ値が scene だけ
違う（`impromptu_scene` / `scene`）ため、振り分けにも個別対応が入っていた。

## 決めたこと

- ツール定義の `tool_specs.py`（ToolSpec 台帳）と同じく、メニュー1件を1行で定義する台帳 `ACTION_MENUS` を置き、
  タグの書式・設問文・実行の振り分け・相手・帰還の方式・設定フォームの組み立てをすべてそこから引く。
- research と ponder の実行は「作業ターン」として1つにする（違いは設問だけ）。
