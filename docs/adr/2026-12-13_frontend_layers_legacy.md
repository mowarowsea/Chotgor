# フロントの重なり順（レイヤ定義と Overlay） — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/frontend_layers.md](../spec/frontend_layers.md)
> 主なコード: `frontend/tailwind.config.js`（`theme.extend.zIndex`）, `frontend/src/components/Overlay.tsx`

- **数字の段だけ決める（Overlay を作らない）** — 今回の見切れ（添付画像の拡大）は重なり順でなく `fixed` の閉じ込めが原因で、
  レイヤ定義だけでは防げない。出し方も部品に寄せた
- **入れ子のモーダルに上の段（`z-[10000]` 等）を足す** — body 直下に出せば DOM の順で上に乗るので不要。段の数字が膨らむ元
- **CSS 変数（`--z-*`）で持つ** — Tailwind のクラスで書く流儀に合わせ、`theme.extend.zIndex` に置いた
