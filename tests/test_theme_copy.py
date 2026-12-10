"""共通の配色（theme.css）の写しが、platform-kit の本体とずれていないかを見張るテスト。

Chotgor は自作サービス共通の配色を 2 か所に写して持つ:
- backend/static/theme.css   … 管理UI（base.html が chotgor.css より先に読む）
- frontend/src/theme.css     … チャットUI（index.css が先頭で読み込む）

本体は隣のフォルダの platform-kit/theme/theme.css。写しは手で直さず、本体を直してから
写し直す決まりなので、ずれていたら「写し直し忘れ」か「写しを直接いじった」のどちらか。
platform-kit が手元に無い環境（別の PC・CI）では比べようがないのでスキップする。
改行コード（CRLF / LF）の違いは git の設定で変わるだけなので、ずれに数えない。
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KIT_THEME = ROOT.parent / "platform-kit" / "theme" / "theme.css"
# theme.css が読み込む字（platform-kit の src/drift.ts の THEME_FONTS と同じ）
THEME_FONTS = ["dm-sans-latin-wght.woff2", "jetbrains-mono-latin-wght.woff2"]
COPIES = [
    ROOT / "backend" / "static" / "theme.css",
    ROOT / "frontend" / "src" / "theme.css",
]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("copy", COPIES, ids=lambda p: str(p.relative_to(ROOT)))
def test_theme_copy_matches_platform_kit(copy: Path) -> None:
    if not KIT_THEME.exists():
        pytest.skip("platform-kit が手元に無いので比べない")
    assert copy.exists(), f"共通の配色の写しがありません: {copy}（{KIT_THEME} を写す）"
    assert _text(copy) == _text(KIT_THEME), (
        f"共通の配色の写しが本体とずれています: {copy}\n"
        f"本体 {KIT_THEME} を直してから写し直す（写しを直接いじらない）"
    )


@pytest.mark.parametrize("copy", COPIES, ids=lambda p: str(p.relative_to(ROOT)))
def test_theme_fonts_match_platform_kit(copy: Path) -> None:
    """theme.css が url(fonts/...) で読む字のファイルも、theme.css の隣の fonts/ に本体と同じ物がある。"""
    if not KIT_THEME.exists():
        pytest.skip("platform-kit が手元に無いので比べない")
    for font in THEME_FONTS:
        real = KIT_THEME.parent / "fonts" / font
        mine = copy.parent / "fonts" / font
        assert mine.exists(), f"共通の字の写しがありません: {mine}（{real} を写す）"
        assert mine.read_bytes() == real.read_bytes(), f"共通の字の写しが本体とずれています: {mine}"
