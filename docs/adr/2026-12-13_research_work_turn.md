# 調べもの（research）を本人の作業ターンにし、web_read を足す

> 状態: 採用
> 日付: 2026-12-13
> 仕様: [spec/aliveness.md](../spec/aliveness.md) §5.3
> 主なコード: `backend/services/actions/runner.py`, `backend/character_actions/web_searcher.py`

## 背景

それまでは ACTION タグの中身でシステムが Tavily を1回だけ検索し、結果を見せて帰還を問うていた。
調べる主体が実質システムで、抜粋だけでは「納得するまで」調べられない。research はタグ導入以来6回しか
選ばれず、9-23 を最後に途絶えていた。

## 決めたこと

- research は本人にツール付きの作業ターンを渡し、`web_search` と `web_read` で納得するまで調べさせる。
  作業ターンの返答が帰還を兼ねる。
- 回数の歯止めは設問の目安（合わせて10回くらい）とプリセットのタイムアウトだけにし、費用はログで観察する。
- ページ本文は Tavily の extract（`web_read`）で読む。全文脈の基本ツールにする（1on1 でも使える）。

## 棄却した案

- 機械的な回数上限 — Claude CLI のツールは別プロセス（MCP）経由で実行されるため、回数を数えるには
  env→HTTP のリレーへ相乗りする必要があり改修が重い。
- Claude CLI 組み込みの WebFetch を有効化 — 特定プロバイダーに依存する（LLM 非依存の原則）。Tavily は既に
  契約済みで、全プロバイダー共通のツールになる。
- ツール名 `web_browse` — 「1ページを読む」という操作の単位がぼやける。
