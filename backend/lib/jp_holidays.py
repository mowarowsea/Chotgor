"""日本の祝日判定 — 内閣府 syukujitsu.csv の自動取得とキャッシュ（schedule_plan.md §2）。

- 正は内閣府の CSV（Shift_JIS・ヘッダ1行＋ ``1955/1/1,元日`` 形式）。
- ``data/syukujitsu.csv`` に保存し、判定（``holiday_name``）は同期・ファイルのみで完結する
  （ネットワークに触れない）。ファイルの mtime が変わったら読み直す。
- 取得は ``refresh_if_stale``（async）が担う。ファイルが無い／30日より古いときだけ取りに行き、
  失敗しても手元のファイルで動き続ける。失敗時の再試行は1時間おき（毎分 tick から呼ばれるため）。
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

SYUKUJITSU_URL = "https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PATH = _PROJECT_ROOT / "data" / "syukujitsu.csv"

# 内閣府は毎年2月頃に翌年分を追記する。30日周期なら追記から1ヶ月以内に追従できる。
_STALE_SECONDS = 30 * 24 * 3600
_RETRY_SECONDS = 3600

# 読み込みキャッシュ（path, mtime）→ {date: 名称}
_cache_key: tuple[str, float] | None = None
_cache: dict[date, str] = {}
_last_attempt: float = 0.0


def csv_path() -> Path:
    """CSV の保存先。テスト・別環境用に HOLIDAYS_CSV_PATH で差し替えられる。"""
    return Path(os.getenv("HOLIDAYS_CSV_PATH") or _DEFAULT_PATH)


def parse_csv(raw: bytes) -> dict[date, str]:
    """内閣府 CSV のバイト列を {date: 祝日名} へ変換する。壊れた行は捨てる。

    文字コードは Shift_JIS（cp932）だが、過去に UTF-8 で配られた時期もあるため両方受ける。
    """
    try:
        text = raw.decode("cp932")
    except UnicodeDecodeError:
        text = raw.decode("utf-8-sig", errors="replace")
    out: dict[date, str] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            y, m, d = (int(x) for x in parts[0].split("/"))
            out[date(y, m, d)] = parts[1]
        except (ValueError, TypeError):
            continue  # ヘッダ行・空行
    return out


def _load() -> dict[date, str]:
    global _cache_key, _cache
    path = csv_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    key = (str(path), mtime)
    if key != _cache_key:
        try:
            _cache = parse_csv(path.read_bytes())
        except OSError:
            _cache = {}
        _cache_key = key
    return _cache


def holiday_name(d) -> str | None:
    """その日が祝日（振替休日・国民の休日を含む）なら名称、そうでなければ None。

    datetime を渡しても日付部分で判定する。CSV が未取得なら常に None（縮退）。
    """
    if hasattr(d, "date") and callable(d.date):
        d = d.date()
    return _load().get(d)


async def refresh_if_stale(force: bool = False) -> bool:
    """CSV が無い／古いときだけ内閣府から取り直す。取得して差し替えたら True。

    中身が祝日として読めない応答（メンテナンスページ等）では既存ファイルを上書きしない。
    """
    global _last_attempt
    path = csv_path()
    now = time.time()
    if not force:
        try:
            if now - path.stat().st_mtime < _STALE_SECONDS:
                return False
        except OSError:
            pass  # 未取得
        if now - _last_attempt < _RETRY_SECONDS:
            return False
    _last_attempt = now
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            res = await client.get(SYUKUJITSU_URL)
            res.raise_for_status()
            raw = res.content
    except Exception as e:  # ネットワーク不調は縮退して続行
        logger.warning("祝日CSVの取得に失敗（手元のファイルで続行）: %s", e)
        return False
    if len(parse_csv(raw)) < 100:
        logger.warning("祝日CSVの中身が祝日として読めないため破棄した（%d bytes）", len(raw))
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    logger.info("祝日CSVを更新した: %s", path)
    return True
