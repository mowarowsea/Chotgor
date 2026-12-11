/** @type {import('tailwindcss').Config} */

/**
 * CSS 変数（完成形の色）を Tailwind のカラートークンへ変換するヘルパー。
 * 相対色 `oklch(from …)` で `<alpha-value>` を掛けるので、`bg-ch-bg/95` のような透明度修飾子も機能する。
 */
function ch(name) {
  return `oklch(from var(--ch-${name}) l c h / <alpha-value>)`;
}

module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  /* ダークテーマは <html data-dark> 属性で切り替えるため selector 戦略を使う。 */
  darkMode: ["selector", "[data-dark]"],
  theme: {
    extend: {
      /* 字・字の大きさ・角の丸みは自作サービス共通の theme.css の段（--font・--fs-*・--r-*）へ寄せる。
         字の大きさは 4 段: 2xs=いちばん小さい字 / xs=補足 / sm=本文 / base=見出し。
         角は 3 段: rounded・sm=小部品 / md・lg=ボタン・入力欄 / xl・2xl=カード・面。 */
      fontFamily: {
        sans: ["var(--font)"],
        mono: ["var(--font-mono)"],
      },
      fontSize: {
        "2xs": ["var(--fs-xs)", "1rem"],
        xs: ["var(--fs-s)", "1rem"],
        sm: ["var(--fs)", "1.25rem"],
        base: ["var(--fs-l)", "1.5rem"],
      },
      borderRadius: {
        DEFAULT: "var(--r-sm)",
        sm: "var(--r-sm)",
        md: "var(--r-md)",
        lg: "var(--r-md)",
        xl: "var(--r-lg)",
        "2xl": "var(--r-lg)",
      },
      /* 重なり順のレイヤ定義（docs/spec/frontend_layers.md）。数字の z-10 等は使わず、この名前で指定する。
         raised=部品内で少し持ち上げる / sticky=浮遊ヘッダ / popover=メニュー・パレット /
         drawer-backdrop・drawer=モバイルのサイドバー / modal=画面全体を覆う表示（Overlay 部品が使う） */
      zIndex: {
        raised: "10",
        sticky: "20",
        popover: "30",
        "drawer-backdrop": "40",
        drawer: "50",
        modal: "100",
      },
      colors: {
        /* Chotgor デザインシステム：ジェード緑のテーマ色（色は自作サービス共通の theme.css から）。
           実体は index.css の CSS 変数で、ライト/ダークは <html data-dark> で切り替わる。 */
        ch: {
          bg:    ch("bg"),        // 背景
          s1:    ch("s1"),        // 第1サーフェス（サイドバー等）
          s2:    ch("s2"),        // 第2サーフェス（ホバー等）
          s3:    ch("s3"),        // 第3サーフェス（インプット内・パネル）
          accent:       ch("accent"),    // アクセント（面・アイコン）
          "accent-t":   ch("accent-t"),  // アクセントの字
          "accent-dim": ch("accent-dim"),  // 淡いアクセント背景（ボタン用）
          t1:    ch("t1"),        // 最強テキスト
          t2:    ch("t2"),        // 中間テキスト
          t3:    ch("t3"),        // 弱テキスト
          t4:    ch("t4"),        // 最弱テキスト（区切り・ラベル等）
          ub:    ch("ub"),        // ユーザバブル背景
          ut:    ch("ut"),        // ユーザバブル文字色
          "t-emphasis":        ch("emphasis"),         // 強調（斜体）テキスト
          "t-emphasis-mobile": ch("emphasis-mobile"),  // 強調（斜体）テキスト・モバイル用
        },
      },
    },
  },
  plugins: [],
};
