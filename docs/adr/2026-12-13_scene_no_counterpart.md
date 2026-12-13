# 臨時うつつ（scene）の行動に相手を付けない

> 状態: 採用
> 日付: 2026-12-13
> 仕様: [spec/aliveness.md](../spec/aliveness.md) §5.3
> 主なコード: `backend/services/actions/runner.py`

## 背景

意図の相手が user だと、ふらっと出かけただけで社会圧の relief になり、
GM に「ユーザへの働きかけがあった（連絡など）」と伝わっていた。意図して決めた記録が無く、実装の副作用だった。
research の扱い（12-11 の判断）は据え置き。

## 決めたこと

- scene（臨時うつつ）の `action.performed` には相手を付けない。社会圧の relief にも、うつつ GM への
  「働きかけがあった」にも数えない。
- research の扱い（意図の相手を付ける。[2026-12-13_aliveness_legacy](2026-12-13_aliveness_legacy.md)
  「対象がユーザの research も対人接触に数える（2026-12-11）」）は据え置く。
