# フロントの重なり順（レイヤ定義と Overlay）

> 状態: 稼働中
> 最終更新: 2026-12-12（新設）
> 主なコード: `frontend/tailwind.config.js`（`theme.extend.zIndex`）, `frontend/src/components/Overlay.tsx`

## 概要

チャット画面（React フロント）で、要素の重なり順と「画面全体を覆う表示」の出し方を決める規約。
要素を足すたびに z-index の数字が場当たりに増え、`fixed` の表示が祖先の箱に閉じ込められて見切れる、を防ぐ。

## 仕様

### 規約

1. z-index は数字（`z-10`・`z-[100]` 等）で書かず、下のレイヤ名で書く（`z-popover` 等）
2. 画面全体を覆う表示（モーダル・ライトボックス・確認ダイアログ）は必ず `<Overlay>` を通す。
   自前で `fixed inset-0` を書かない（モバイルのサイドバー暗幕だけは例外。下の表）
3. 足りないレイヤが出たら、数字を直書きせず `tailwind.config.js` に名前を足し、この表も更新する

### レイヤ

| 名前 | 値 | 用途 | 使っている所 |
|---|---|---|---|
| `z-raised` | 10 | 部品の中で少し持ち上げる | アバターに重ねるラベル、コードブロックのコピーボタン |
| `z-sticky` | 20 | 画面に浮いて残るバー | 浮遊ヘッダ（`App.tsx`） |
| `z-popover` | 30 | ボタンから開くメニュー・パレット | キャラ／プリセットのメニュー、リアクションのパレット |
| `z-drawer-backdrop` | 40 | モバイルのサイドバーの暗幕 | `App.tsx`（自前の `fixed inset-0`） |
| `z-drawer` | 50 | モバイルのサイドバー本体 | `Sidebar.tsx` |
| `z-modal` | 100 | 画面全体を覆う表示 | `Overlay` 部品だけが使う |

値はそのまま CSS の z-index。z-index は重なりの文脈（stacking context）の中でしか比べられないので、
たとえばヘッダの中のメニュー（`z-popover`）は、実際にはヘッダ（`z-sticky`）の高さで外と比べられる。

### Overlay

- `document.body` 直下へ portal で出す。祖先に `transform`・`filter`・`backdrop-filter`・`contain`・
  `content-visibility` 等があると、`position: fixed` がその祖先の箱を基準にしてしまい、ずれたり見切れたりする
  （サイドバーは transform を、バブルの行は `content-visibility: auto` を持つ）
- 重なり順は全部 `z-modal`。後から開いたものほど body の後ろに付くので上に出る（入れ子でも番号を上げない）
- 暗幕のクリック（中身の外）と Esc で `onClose`。Esc は一番上の1枚だけが受け取る
- `className` で暗幕の中の余白（既定 `p-4`）、`style` で暗幕の見た目（既定 `--ch-overlay`）を変えられる

## 設計判断と棄却案

- **数字の段だけ決める（Overlay を作らない）** — 今回の見切れ（添付画像の拡大）は重なり順でなく `fixed` の閉じ込めが原因で、
  レイヤ定義だけでは防げない。出し方も部品に寄せた
- **入れ子のモーダルに上の段（`z-[10000]` 等）を足す** — body 直下に出せば DOM の順で上に乗るので不要。段の数字が膨らむ元
- **CSS 変数（`--z-*`）で持つ** — Tailwind のクラスで書く流儀に合わせ、`theme.extend.zIndex` に置いた

## 制約・将来枠

- 管理 UI（`backend/templates/` ＋ `chotgor.css`）は対象外（別のデザインシステム）
- バブルの行（`content-visibility: auto`）の中に置いたポップオーバーは、行の外へはみ出すと切れる。
  いまのリアクションのパレットは行の中に収まっている。はみ出すものを作るときは portal で出す

## 変更履歴

- 2026-12-12 新設（レイヤ定義・Overlay 部品。既存のモーダル7つを置き換え）
