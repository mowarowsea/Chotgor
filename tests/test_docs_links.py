"""docs/ への参照（パス文字列・Markdown 相対リンク）がリンク切れしていないかを検査する。

仕様書の置き場・ファイル名を変えたときに、コードの docstring・テスト・他の文書に
古いパスが残る「仕様の散逸」を機械的に止めるためのテスト。
運用ルールは docs/README.md の「文書の運用ルール」を参照。
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

# 参照元として走査する範囲（node_modules・worktree・ビルド成果物は含めない）
_SOURCE_GLOBS = [
    ("backend", "**/*.py"),
    ("backend/templates", "**/*.html"),
    ("frontend/src", "**/*.ts"),
    ("frontend/src", "**/*.tsx"),
    ("tests", "**/*.py"),
    ("docs", "**/*.md"),
]
_ROOT_FILES = ["CLAUDE.md", "AGENTS.md", "README.md"]

# history/ は凍結した記録。当時のパスがそのまま残っていてよいので参照元から外す
_EXCLUDED_DIRS = [DOCS / "history"]

# リポジトリルートからの docs パス（例: docs/spec/foo.md）
_REPO_PATH_RE = re.compile(r"docs/[A-Za-z0-9_./-]+?\.(?:md|txt)\b")
# Markdown の相対リンク（例: [x](../spec/foo.md#節)）。http(s) とアンカーのみは除外
_MD_LINK_RE = re.compile(r"\]\(([^)\s]+?\.(?:md|txt))(?:#[^)]*)?\)")


# 節のタイトル参照（例: schedule.md「寝ているところを対面で起こす」、../adr/x.md の「…」）
_TITLE_REF_RE = re.compile(r"((?:[A-Za-z0-9_./-]*/)?[A-Za-z0-9_]+\.md)(?: の)?「([^」<>{}]+)」")
# ファイル名だけで書かれた参照を探す順
_TITLE_SEARCH_DIRS = ["spec", "adr", "design", "explain", ""]


def _resolve_doc(ref: str, source: Path) -> Path | None:
    """参照文字列から文書ファイルを決める。見つからなければ None（パス切れは別テストの担当）。"""
    if "/" in ref:
        for base in (ROOT, source.parent, DOCS):
            cand = (base / ref).resolve()
            if cand.exists():
                return cand
        return None
    for sub in _TITLE_SEARCH_DIRS:
        cand = DOCS / sub / ref
        if cand.exists():
            return cand
    return None


def _broken_title_refs() -> list[str]:
    """`<文書>.md「<タイトル>」` の形の参照で、参照先の文書にそのタイトル（文字列）が無いものを返す。"""
    broken: list[str] = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for m in _TITLE_REF_RE.finditer(line):
                target = _resolve_doc(m.group(1), path)
                if target is None or target.is_dir():
                    continue
                if m.group(2) not in target.read_text(encoding="utf-8", errors="replace"):
                    broken.append(f"{rel}:{lineno} → {m.group(1)}「{m.group(2)}」")
    return broken


def _source_files() -> list[Path]:
    files: list[Path] = []
    for base, pattern in _SOURCE_GLOBS:
        for path in (ROOT / base).glob(pattern):
            if any(ex in path.parents for ex in _EXCLUDED_DIRS):
                continue
            if "node_modules" in path.parts or "__pycache__" in path.parts:
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            files.append(path)
    files.extend(ROOT / name for name in _ROOT_FILES if (ROOT / name).exists())
    return sorted(set(files))


def _broken_links() -> list[str]:
    broken: list[str] = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for m in _REPO_PATH_RE.finditer(line):
                if not (ROOT / m.group(0)).exists():
                    broken.append(f"{rel}:{lineno} → {m.group(0)}")
            if path.suffix != ".md":
                continue
            for m in _MD_LINK_RE.finditer(line):
                target = m.group(1)
                if target.startswith(("http://", "https://")):
                    continue
                # 「docs/...」形式はリポジトリルート基準として上で検査済み
                if target.startswith("docs/"):
                    continue
                if not (path.parent / target).resolve().exists():
                    broken.append(f"{rel}:{lineno} → {target}")
    return broken


class TestDocsLinks:
    """docs/ への参照のリンク切れ検査。

    - 対象: backend / templates / frontend/src / tests の文字列中の ``docs/...md`` と、
      docs 配下 Markdown の相対リンク、ルートの CLAUDE.md / AGENTS.md / README.md
    - 除外: docs/history/（凍結記録なので当時のパスを残してよい）
    - 失敗したら、移動先の新しいパスへ参照を直す。文書を消したなら参照側も消す
    """

    def test_no_broken_docs_references(self):
        broken = _broken_links()
        assert not broken, "docs への参照がリンク切れ:\n" + "\n".join(broken)

    def test_no_broken_title_references(self):
        """節のタイトル参照（`schedule.md「寝ているところを対面で起こす」`）の参照先が残っていること。

        節は番号でなくタイトルで参照する（docs/README.md「節の参照はタイトルで書く」）。
        見出しを改名・削除したのに参照元が古いタイトルのままだと、ここで落ちる。
        判定は「参照先の文書にその文字列があるか」だけで、見出しかどうかまでは見ない
        （「単発の休み・祝日」の表のように、見出し以外の箇所を指す参照もあるため）。
        """
        broken = _broken_title_refs()
        assert not broken, "節のタイトル参照が切れている:\n" + "\n".join(broken)

    @pytest.mark.parametrize("folder", ["spec", "adr", "design", "history", "explain"])
    def test_docs_folders_exist(self, folder):
        """docs/README.md で定義した 4 つの置き場が存在すること（置き場の勝手な増減を検出する）。"""
        assert (DOCS / folder).is_dir()
