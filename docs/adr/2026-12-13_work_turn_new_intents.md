# 作業ターン（research・ponder）で新しい意図を残せる

> 状態: 採用
> 日付: 2026-12-13
> 仕様: [spec/aliveness.md](../spec/aliveness.md) §4.3・§5.3
> 主なコード: `backend/services/actions/runner.py`

## 背景

ponder だけ `[INTENT_NEW]` を受け、research の返答に
書いたものは黙って捨てていた。「調べたら次にこれがしたくなった」は research でも自然に起きる。

## 決めたこと

- 作業ターン（research・ponder）の返答に書いた `[INTENT_NEW]` は、どちらでも意図になる。
  `born_from` にはメニューのタグ値（`research` / `ponder`）が入る。
