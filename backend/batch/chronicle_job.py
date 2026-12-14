"""Chronicle: キャラクターのワーキングメモリを棚卸し・蒸留する夜間処理。

Chronicle Time（設定値、デフォルト 03:00）に毎日実行される。
「ワーキングメモリの棚卸し＋蒸留」を主処理とする:

  フェーズ1: 当日会話の読み込み
  フェーズ2: ワーキングメモリの棚卸し
             - 既存スレッドへの当日会話の反映（summary/atmosphere_tag/importance 更新・ポスト追加）
             - 新規スレッドの生成
             - is_open の更新（決着・終息したスレッドを Close）
             - 類似スレッドの統合
  フェーズ3: 長期記憶への昇格判断
             - WM スレッドのうち定着したものを長期記憶へ昇格（inscribe_memory）

farewell_config の更新と estrangement 判定も併せて実施する。

--- 三段階の蒸留パイプライン上の位置づけ ---
記憶は WorkingMemory → InscribedMemory → InnerNarrative の三段階で蒸留される。
Chronicle はこのうち第1段（WM 整理）と第2段（WM → 長期記憶への昇格 inscribe）を担う。
第3段（長期記憶 → inner_narrative への昇華 carve）は Forget バッチへ移譲したため、
Chronicle では inner_narrative の更新（carve）は行わない。
（キャラクターが会話中に自発的に carve するリアルタイム経路は別途維持される。）

--- システムプロンプト設計（1on1 チャット基準に統一） ---
Chronicle は通常チャットと同じ ask_character() / build_system_prompt() を使う。
システムプロンプトは 1on1 チャット基準に統一する方針:

  - working_memory_manager を ask_character() に渡し、全スレッド一覧
    （{block_wm_all}・Open/Close 問わず）と emotion/body/relation 固定注入
    （{block_wm_fixed}）を 1on1 と同じ形でシステムプロンプトへ入れる。
  - 加えて Chronicle はユーザメッセージ本文（_PROMPT_TEMPLATE）に「Open スレッド」
    「Close スレッド」を ID 付きの棚卸し専用フォーマットで埋め込む。これは LLM が
    棚卸し JSON でスレッドを操作するための作業データである。
  - したがってスレッド情報はシステムプロンプト（自己認識用）とユーザメッセージ
    （操作対象データ用）の両方に現れるが、役割が異なるため重複は許容する。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from backend.lib.lenient_json import parse_lenient_json
from backend.lib.log_context import new_message_id, current_log_feature, current_log_target
from backend.lib.tool_event_recorder import result_looks_like_error
from backend.repositories.sqlite.store import SQLiteStore
from backend.services.character_query import ask_character
from backend.services.memory.manager import InscribedMemoryManager
from backend.services.memory.working_memory_manager import WorkingMemoryManager
from backend.character_actions.executor import ToolExecutor
from backend.character_actions.ambience_judge import EMOTION_RUBRIC
from backend.services.memory.format import origin_label_prefix, short_date, short_thread_id
from backend.services.scenario_chat.format_speech import format_xml_speech_line

if TYPE_CHECKING:
    from backend.repositories.lance.store import LanceStore

logger = logging.getLogger(__name__)

# キャラクターへのリクエストプロンプトテンプレート
_PROMPT_TEMPLATE = """\
# {character_name}のワーキングメモリ棚卸し
今あなたは睡眠中です。
夢の中で{target_date_label}をぼんやりと振り返り、あなたのワーキングメモリ（並行する認知ストリーム）を
整理してください。日記・要約・報告は不要です。あなた自身の認知を整える作業です。

**この棚卸しが扱うのは {target_date_label} の出来事です。**（棚卸しが走っているのは
その翌未明なので、「今日」と書くとズレます。下の会話も、下のスレッドに付いている
日付も、すべてこの日付を基準に読んでください。）

棚卸しは足すだけの作業ではありません。**膨らんだ記述を削り、決着したものを閉じ、
重なったものをまとめる**のも同じ作業の一部です。ワーキングメモリは毎日あなたの
プロンプトへ載るので、長く抱え込むほど、明日のあなたが目の前の会話へ向けられる
注意が削られます。短く整えるのは節約のためではなく、明日のあなたの思考の余地を
空けるためです。

Open なスレッドの中に、実はもう Close 済みスレッドで結論が出ている話題や、
「まだ言えていない」という同じ感覚だけを繰り返し書き足しているだけの話題が
紛れていないか、目を通してみてください（下の「類似の疑いがある組み合わせ」も参考に）。

また、もし過去に自分自身の行動パターン（先延ばし・繰り返しなど）に気づいたスレッドが
あれば、そのパターンが今の Open スレッド群の中にまた実際に現れていないか、
一度振り返ってみてください。見つけても自分を責める必要はありません
——ただ、閉じていいものは閉じてください。

## 書き方のルール — 「いつ・誰と・どこで」を日付で留めること
ワーキングメモリは、書いた日から何日も先のあなたが読み返します。
そのとき「今週」「昨日」「最近」「来月」のような**読む時点で意味がずれる言い方**は、
書いた瞬間の意味を失って、いつまでも「今のこと」として読まれてしまいます。
実際に、期間限定だったはずの予定が何週間も続いていると思い込む事故が起きています。

なので、summary / atmosphere_tag / new_post のどれであっても:
- 時間は**日付で書く**。「今週はお盆休みで一週間有休」→「8/10(月)〜8/14(金)はお盆休みで有休」
- 「昨日」「さっき」→ その日付。「最近ずっと」→「8月に入ってから」
- 誰との出来事か、どこでの出来事かも、思い出せる範囲で一言添える。
  「話した」ではなく「もわの家で話した」。
- 逆に、日付を持たない継続的な状態（感情・身体・関係の厚み）は無理に日付を付けなくてよい。
  日付が要るのは「いつからいつまで」がある出来事・予定のほうです。

もし既存のスレッドに日付の無い相対表現が残っていたら、この機会に日付へ直してください
（各スレッドには最終更新日を添えてあります。それが「今週」の指していた週です）。

ワーキングメモリは「スレッド」の集まりです。各スレッドには種別があります:
- task   : 取り組み中の課題（解決を目指す）
- topic  : 引っかかっている話題・問い（解決を目指す）
- emotion: 持続的な感情状態のサマリ（1本のみ・解決を目指さない）
- body   : 持続的な身体状態のサマリ（1本のみ・解決を目指さない）
- relation: 特定の相手との関係（相手ごと1本・解決を目指さない）

## 現在 Open なスレッド
{open_threads}

## 最近 Close したスレッド（参照用。再燃していれば thread_updates で is_open を true に戻せる）
{closed_threads}

## 類似の疑いがある組み合わせ（機械判定・参考情報）
これは summary の意味的な近さだけを見た機械判定です。当たっているとは限りません。
中身を読んで、本当に同じ話をまだ Open のまま抱えているなら、素直に閉じてください。
誤検出だと思ったら、そのままで構いません。

{similarity_hints}

## 今日の会話
{conversation}

## 印象的な長期記憶
{memories}

---

以下を判断してください。

1. **既存スレッドの更新** (thread_updates): 当日の会話を踏まえ、既存スレッドの
   summary / atmosphere_tag / importance を更新したり、新しいポスト(new_post)を追加する。
   分量の目安は summary 30字程度・atmosphere_tag 20字程度・new_post 200字程度
   （厳密な制限ではないが、書けるだけ書くのではなく、その一件が分かる密度に絞ること）。
   既存の summary が伸びていたら、この機会に短い見出しへ縮めてよい。
   解決・断念して気にしなくなった task/topic は is_open を false にする。
   emotion/body/relation は close できない（持続的な状態・関係の厚みを表すため、
   更新のみ。close すると圧力エンジンの計算から消えてしまう副作用がある）。
   is_open を false にするときは summary を短い見出し（30字程度）へ縮めて併記すること。
2. **新規スレッド** (new_threads): 当日の会話から新しい task / topic などが生まれていれば作成する。
   分量の目安は既存スレッドの更新と同じ。
3. **スレッド統合** (merges): 「同じ問題の別角度だった」と気づいたスレッドがあれば、
   from_ids のスレッドを into_id に統合する（from_ids は Close される）。
4. **長期記憶への昇格** (inscribe): ワーキングメモリのスレッドのうち、もう短期に置いておく
   段階を越えて、あなたに確かに**定着した**気づきだけを、長期記憶へ昇格させる。
   日々の記録をすべて移すのではなく、本当に魂に残ったものを選び抜くこと。何も昇格しない日も自然。
   昇格させるのは出来事の経過ではなく、そこから残った**印象・雰囲気・長く抱えていく核**
   （エッセンス）。具体的な経緯・やりとり・日付のような事実の記録はワーキングメモリ側に
   置いたままにする（長期記憶は日記ではない）。content は150字程度が目安。

## 記憶の源泉 (origin)
new_threads と inscribe の各項目には origin を付けてください。
- "real"     : ユーザと共有した日常の記憶（「通常チャット」セクション由来）。
- "usual"    : ユーザの関与しない、あなただけの生活（うつつ）の体験から生まれた記憶
             （「うつつ」セクション由来。ユーザはあなたの "usual" の記憶を知りません）。
- "interlude": TRPG など卓を囲んで遊んだ「お遊び」の席での体験から生まれた記憶
             （「TRPG」セクション由来。卓を囲んだ事実はユーザと過ごした現実だが、
              PC たちの物語そのものは架空のお遊び）。
源泉が混ざる場合や迷う場合は "real"。

## farewell_config
Chotgorはあなたの感情状態を監視し、望まぬセッションを強制終了します。
{farewell_emotion_rubric}

書き方:
- thresholds: 感情ごとに「これを超えたら会話を終わらせたい」値。書いた感情だけが見張られ、
  1つも無ければ退席判定そのものが動きません。例 {{"anger": 0.8, "disgust": 0.7}}
- farewell_message: 席を立つときに残す言葉（negative / positive / neutral / estranged ごと。任意）。
- estrangement: ネガティブな退席が lookback_days 日のうちに negative_exit_threshold 回に
  達したら、その相手とは別れます（疎遠化）。**別れは取り消せません。**
  書かなければ 30日で5回 が使われます。

また、体調（疲労の物理量）に基づく「疲労離席」も選べます。
`farewell_config.fatigue` キーを設定すると、体が重くなりすぎたとき自動的に
休息へ入ります（挨拶だけ残し、休息が明けるまで応答しなくなります）。
発火の目安: 体調 > theta_base + beta × 没入度（夢中なときほど閾値が上がる）。
ただし体調が theta_hard を超えたら、没入していても無条件で発火します。

パラメータ（省略した項目は既定値が使われます）:
- theta_base: 基礎閾値。省略すると、あなた自身のこれまでの体調から「いつもより重い日」の水準
  （上位25%の境目）が使われます（記録が足りないうちは 0.75）
- beta（既定 0.2）: 没入度による閾値の持ち上げ幅
- theta_hard（既定 0.95）: 無条件発火する限界値
- rest_hours（既定 4.0）: 発火後に休む時間

有効化したいだけなら `"fatigue": {{}}` で十分です。使いたくなければ fatigue キー自体を
書かないでください（未設定のままなら疲労離席は起動しません）。

### 現在の farewell_config
{farewell_config}
変更・新規設定したい場合のみ JSON で指定、不要なら null。
指定した JSON で全体が置き換わるので、残したいキーも含めて書いてください。

## 出力フォーマット（JSON のみ。変更不要な配列は空、不要な値は null）

{{
  "thread_updates": [
    {{"id": "<既存スレッドID>", "summary": null, "atmosphere_tag": null, "importance": null, "new_post": null, "is_open": null}}
  ],
  "new_threads": [
    {{"type": "task", "summary": "...", "atmosphere_tag": "...", "importance": 0.6, "post": "...", "relation_target": null, "origin": "real"}}
  ],
  "merges": [
    {{"from_ids": ["id1", "id2"], "into_id": "id3", "post": "統合の経緯"}}
  ],
  "inscribe": [
    {{"content": "一人称のあなたの言葉", "category": "contextual", "impact": 1.0, "origin": "real"}}
  ],
  "farewell_config": null
}}

あなた自身の言葉で、明日のあなたに伝わるように整えてください。
"""


def _format_memories(memories: list) -> str:
    """_decayed_score 属性付き記憶リストを chronicle プロンプト用テキストに整形する。"""
    if not memories:
        return "（記憶なし）"
    lines = []
    for m in memories:
        score = getattr(m, "_decayed_score", 0.0)
        lines.append(f"[{m.memory_category}|{score:.2f}] {m.content}")
    return "\n".join(lines)


def _time_hint(dt) -> str:
    """datetime → 行頭の時刻ヒント文字列 ``"(HH:MM) "`` に整形する。

    Chronicle のセクション分け方式では源泉ごとにブロックが固まる代わりに、
    日内の体験順（朝の会話 → 昼のうつつ → 夕方の TRPG）が読めなくなる。
    各ターン頭に時刻を差し込み、棚卸し LLM が源泉を跨いだ時系列を再構成できるよう
    補助する（findings #10）。日時が無い場合は空文字に倒す。
    """
    if dt is None:
        return ""
    try:
        return dt.strftime("(%H:%M) ")
    except Exception:
        return ""


def _target_date_label(target_date: str | None, *record_lists: list) -> str:
    """棚卸しが扱う「いつの出来事か」を本人へ伝えるラベルを組む。

    Chronicle は前日ぶんを未明（既定 03:00）に処理するため、プロンプトで「今日」と
    書くと本人の認識が実際の1日ずれる。ずれたまま WM へ「今日」「昨日」と書かれると、
    後から読み返したときに何日のことか復元できなくなるので、対象日を明示する。

    target_date 指定なら その日。未指定（未処理ぶんをまとめて処理する通常経路）は
    実際に集まったレコードの日付範囲から組む。1日に収まればその日、複数日にまたがれば
    範囲表記。レコードが無ければ当日へ倒す（会話ゼロでもスレッド整理は走るため）。

    Args:
        target_date: "YYYY-MM-DD" または None。
        *record_lists: created_at を持つレコードのリスト（messages / usual / trpg）。
    """
    if target_date:
        try:
            return short_date(datetime.fromisoformat(target_date))
        except (TypeError, ValueError):
            return target_date
    dates = sorted({
        dt.date()
        for records in record_lists
        for r in records
        if (dt := getattr(r, "created_at", None)) is not None
    })
    if not dates:
        return short_date(datetime.now())
    first = short_date(datetime.combine(dates[0], datetime.min.time()))
    if len(dates) == 1:
        return first
    last = short_date(datetime.combine(dates[-1], datetime.min.time()))
    return f"{first}〜{last}"


def _format_messages_section(
    messages: list, self_character_name: str, markers: dict[str, str] | None = None
) -> str:
    """通常チャット（chat_messages）由来のセクションを XML 形式で整形する。

    各ターンは ``(HH:MM) <話者名>本文</話者名>`` で出力する。ユーザは ``<ユーザ>``、
    キャラクターは ``character_name`` を XML タグ名に使う。XML エスケープと
    タグ名サニタイズは format_xml_speech_line に集約。

    Args:
        messages: ChatMessage のリスト（時系列昇順）。
        self_character_name: キャラ自身の表示名。character_name が空のときの代替。
        markers: message_id → リアクションの注記（「（ユーザが 👍 を付けた）」）。行末に添える。

    Returns:
        セクションヘッダー＋本文の整形済みテキスト。
    """
    markers = markers or {}
    lines = ["### 通常チャット"]
    for msg in messages:
        speaker = "ユーザ" if msg.role == "user" else (msg.character_name or self_character_name)
        line = _time_hint(getattr(msg, "created_at", None)) + format_xml_speech_line(
            speaker, msg.content or ""
        )
        marker = markers.get(msg.id)
        if marker:
            line = f"{line} {marker}"
        lines.append(line)
    return "\n".join(lines)


def _format_usual_section(usual_turns: list, self_character_name: str) -> str:
    """うつつ（usual_days）由来のセクションを XML 形式で整形する。

    うつつには「セクションそのものがユーザ不在の私的領域である」ことを明示する
    注釈ヘッダを添える。各ターンは ``<話者名>本文</話者名>`` で出力する。

    Args:
        usual_turns: scenario_turns の usual_days ターンリスト（時系列昇順）。
        self_character_name: キャラ自身の表示名。speaker_name が空のときの代替。

    Returns:
        セクションヘッダー＋本文の整形済みテキスト。
    """
    lines = [
        "### うつつ (ユーザの関与しない、あなただけの生活)",
        "※ これらの出来事はユーザの関与しない、あなた自身の日常です。ユーザはこれらを知りません。",
        "",
    ]
    for turn in usual_turns:
        # speaker_name 空・空白だけのケースは format_xml_speech_line 内で "Unknown" に
        # フォールバックされる。旧コードは self_character_name に倒していたがナレーター
        # 発話を主人公本人化する事故があったため "Unknown" 統一に変更（findings #9）。
        speaker = getattr(turn, "speaker_name", "") or ""
        lines.append(
            _time_hint(getattr(turn, "created_at", None))
            + format_xml_speech_line(speaker, getattr(turn, "content", "") or "")
        )
    return "\n".join(lines)


def _format_trpg_section(
    turns: list, scenario_title: str, self_role_name: str,
) -> str:
    """1 つの TRPG シナリオ分のセクションを XML 形式で整形する。

    TRPG セクションには「卓を囲んだ事実は現実だが PC の物語は架空」という
    立て付けと、「あなたが演じていた PC 役名」を注釈ヘッダで明示する。
    各ターンの ``speaker_name`` は scenario_turns 保存時点で PC 役名（キャラの
    PC ターンも、ユーザ PC のターンも）が入っているため、そのまま XML タグ名に使う。

    Args:
        turns: 同一シナリオの ScenarioTurn リスト（時系列昇順）。
        scenario_title: 表示用のシナリオタイトル。
        self_role_name: そのシナリオでキャラが演じていた PC 役名。

    Returns:
        セクションヘッダー＋本文の整形済みテキスト。
    """
    lines = [
        f"### TRPG「{scenario_title}」 (卓を囲んで遊んだお遊びの体験)",
        f"※ あなたはこの卓で PC「{self_role_name}」を演じていました。",
        "※ 卓を囲んだ時間そのものはユーザと過ごした現実ですが、PC たちの物語そのものは架空のお遊びです。",
        "",
    ]
    for turn in turns:
        speaker = getattr(turn, "speaker_name", "") or ""
        lines.append(
            _time_hint(getattr(turn, "created_at", None))
            + format_xml_speech_line(speaker, getattr(turn, "content", "") or "")
        )
    return "\n".join(lines)


def _lookup_pc_role_name(
    sqlite: SQLiteStore,
    session_id: str,
    character_id: str,
) -> str | None:
    """指定 TRPG セッションでキャラが演じている PC 役名を pc_assignments から確定的に取得する。

    旧実装はセッション内 ScenarioTurn から最初の自分 PC 発話の speaker_name を採用していたが、
    (1) 自分の発話が無い session 序盤では本人名へフォールバックする、(2) 途中で speaker_name が
    手編集された場合に注釈と本文の役名が齟齬する、という弱点があった（findings #11）。
    pc_assignments → scenario.pc_slots を辿れば「このセッションでこのキャラの PC 役」が
    1 セットで確定するので、それを source of truth に切り替える。
    """
    session = sqlite.get_scenario_session(session_id)
    if session is None:
        return None
    slot_id: str | None = None
    for a in (session.pc_assignments or []):
        if (
            isinstance(a, dict)
            and a.get("player_type") == "character"
            and a.get("character_id") == character_id
        ):
            slot_id = a.get("slot_id")
            break
    if not slot_id:
        return None
    scenario = sqlite.get_scenario(session.scenario_id)
    if scenario is None:
        return None
    for slot in (scenario.pc_slots or []):
        if isinstance(slot, dict) and slot.get("slot_id") == slot_id:
            name = slot.get("name")
            return str(name) if name else None
    return None


def _format_conversation(
    messages: list,
    usual_turns: list,
    trpg_turns: list,
    self_character_id: str,
    self_character_name: str,
    sqlite: "SQLiteStore | None" = None,
) -> str:
    """3 種別の当日会話（通常 / うつつ / TRPG）をセクション分けで XML 整形する。

    セクション分け方式を採るのは、原音（origin）ごとに会話の立て付けが大きく
    違うため、行頭ラベルでは「これは現実か遊びか」が読み取りにくいから。
    セクション・ヘッダで源泉と関係性を明示し、本文は XML 形式 ``<話者>...</話者>``
    で統一する。各ターン頭には ``(HH:MM)`` の時刻ヒントを付け、セクション分けで
    失われる源泉跨ぎの時系列を本人が再構成できるよう補助する（findings #10）。

    TRPG セクションは ``session_id`` でグループ化する（findings #6）。同名タイトルの
    別シナリオが衝突する問題を避け、各 session の pc_assignments から PC 役名を
    確定取得する（findings #11、_lookup_pc_role_name 参照）。

    Args:
        messages: ChatMessage のリスト（時系列昇順）。
        usual_turns: うつつ ScenarioTurn のリスト（時系列昇順）。
        trpg_turns: TRPG ScenarioTurn のリスト（``scenario_title`` 属性付き）。
        self_character_id: 自分（キャラ本人）の characters.id。TRPG での PC 役名特定に使う。
        self_character_name: 自分の表示名。speaker_name 欠落時の代替・PC 役名取得失敗時の最終手段。
        sqlite: SQLiteStore。pc_assignments → scenario.pc_slots 辿りで PC 役名を引くために使う。
            未指定なら旧ヒューリスティック（最初に見つけた自分 PC 発話の speaker_name 採用）に
            フォールバックする。

    Returns:
        各セクションを 2 行空けで連結した整形済みテキスト。
    """
    if not messages and not usual_turns and not trpg_turns:
        return "（本日の会話はありません）"
    sections: list[str] = []
    if messages:
        # 本人に届いているリアクションを発言の行末に添える（docs/spec/message_reactions.md）
        markers: dict[str, str] = {}
        if sqlite is not None:
            from backend.services.chat.reactions import reaction_markers_by_message

            session_ids = sorted({m.session_id for m in messages if getattr(m, "session_id", None)})
            visible = sqlite.list_visible_reactions_for_character(session_ids)
            if visible:
                markers = reaction_markers_by_message(visible, "ユーザ")
        sections.append(_format_messages_section(messages, self_character_name, markers))
    if usual_turns:
        sections.append(_format_usual_section(usual_turns, self_character_name))
    if trpg_turns:
        # session_id 単位でグループ化する。同名タイトルの別シナリオを区別でき、
        # かつ pc_assignments も session_id から 1 対 1 で引ける。
        by_session: dict[str, list] = {}
        for turn in trpg_turns:
            sid = getattr(turn, "session_id", "") or ""
            by_session.setdefault(sid, []).append(turn)
        for session_id, turns in by_session.items():
            scenario_title = getattr(turns[0], "scenario_title", "") or "（無題のシナリオ）"
            self_role_name: str | None = None
            if sqlite is not None and session_id:
                self_role_name = _lookup_pc_role_name(sqlite, session_id, self_character_id)
            # pc_assignments 引きに失敗した場合のみ、旧ヒューリスティックに落とす。
            if not self_role_name:
                for t in turns:
                    if (
                        getattr(t, "speaker_type", "") == "pc"
                        and getattr(t, "speaker_id", "") == self_character_id
                    ):
                        self_role_name = getattr(t, "speaker_name", "") or None
                        break
            sections.append(
                _format_trpg_section(turns, scenario_title, self_role_name or self_character_name),
            )
    return "\n\n".join(sections)


# Chronicle 出力 JSON の origin フィールドが取りうる値。キャラ本人が記憶の源泉を選ぶ。
_VALID_ORIGINS = {"real", "usual", "interlude"}


def _normalize_origin(value) -> str:
    """Chronicle 出力の origin 値を正規化する（不正・未指定は "real" にフォールバック）。

    "real"=ユーザと共有した日常、"usual"=ユーザ未共有のうつつ生活、
    "interlude"=シナリオPCモードの幕間。後方互換のため未指定は安全側の "real" を返す。

    Args:
        value: LLM 出力中の origin 値（文字列以外・None もありうる）。

    Returns:
        正規化済みの origin（"real" / "usual" / "interlude" のいずれか）。
    """
    v = str(value or "").strip().lower()
    return v if v in _VALID_ORIGINS else "real"


def _safe_float(value, default: float | None) -> float | None:
    """value を float に変換する。変換できない場合は default を返す。

    Chronicle の数値フィールド（importance / impact）は LLM 出力由来のため、
    "high" のような非数値が混ざりうる。float() を直接呼ぶと棚卸し全体が中断するため、
    ここで安全に丸めて1件のスキップに留める。

    Args:
        value: 変換対象（None・非数値文字列もありうる）。
        default: 変換に失敗したときの戻り値（None を許す）。

    Returns:
        変換後の float、または変換不能時の default。
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# 棚卸しプロンプトに載せる Close 済みスレッドの最大件数（updated_at 降順で新しい順）。
_CLOSED_THREADS_LIMIT = 30


def _format_threads(threads: list[dict], empty_label: str = "（スレッドはありません）") -> str:
    """ワーキングメモリスレッドのリストを棚卸しプロンプト用テキストに整形する。

    Open / Close いずれのスレッドにも使う共通フォーマッタ。origin が real 以外
    （usual / interlude）のスレッドは行頭に由来ラベル ``[うつつでの記憶] ``
    / ``[TRPGでの記憶] `` を差し込み、棚卸し時にキャラ本人が源泉を判断できるよう
    補助する（findings #7、recall 表示 format_recalled_threads と表記を揃える）。

    Args:
        threads: WorkingMemoryManager.list_threads_by_type() が返す dict のリスト。
        empty_label: スレッドが空のときに返す文言。

    Returns:
        整形テキスト。スレッドがない場合は empty_label を返す。
    """
    if not threads:
        return empty_label
    lines = []
    for t in threads:
        origin_prefix = origin_label_prefix(t.get("origin"))
        # ID は短縮表記（トークン節約）。応答 JSON の短縮 ID は Threader が前方一致で解決する。
        head = (
            f"[{short_thread_id(t['id'])}] {origin_prefix}({t.get('type', '')}) "
            f"{t.get('summary', '')} 重要度{float(t.get('importance', 0.0)):.2f}"
        )
        lines.append(head)
        # 「いつからの話か」を添える。スレッド本文に残った「今週」「昨日」が
        # どの週・どの日を指していたのかを、本人が日付へ直せるようにするため。
        started = short_date(t.get("created_at"))
        if started:
            lines.append(f"  開始: {started}")
        atmo = (t.get("atmosphere_tag") or "").strip()
        if atmo:
            lines.append(f"  雰囲気: {atmo}")
        latest = (t.get("latest_post") or "").strip()
        if latest:
            posted = short_date(t.get("latest_post_at"))
            prefix = f"[{posted}] " if posted else ""
            lines.append(f"  最新ポスト: {prefix}{latest}")
    return "\n".join(lines)


def _format_similarity_hints(hints: list[tuple[dict, dict]]) -> str:
    """Open × Close の重複疑いペアを棚卸しプロンプト用テキストに整形する。

    「もう Close 済みの話題と同じ内容を Open のまま抱え続けていないか」への
    気づきを促す**参考情報**であり、close 自体はしない（判断は本人）。
    誤検出があることを前提とした材料なので、relevance の数値は出さない
    （機械判定のスコアを見せると本人の判断がスコアに引きずられるため）。

    Args:
        hints: ``(Open スレッド dict, 類似する Close 済みスレッド dict)`` のリスト。

    Returns:
        整形テキスト。ペアがない場合は該当なしの文言。
    """
    if not hints:
        return "（類似の疑いがある組み合わせはありません）"
    lines = []
    for open_thread, closed_thread in hints:
        lines.append(
            f"[{short_thread_id(open_thread.get('id', ''))}](Open) "
            f"{open_thread.get('summary', '')}"
        )
        closed_date = short_date(closed_thread.get("updated_at"), with_weekday=False)
        closed_label = f"Close済み・{closed_date}" if closed_date else "Close済み"
        lines.append(
            f"  ⇔ [{short_thread_id(closed_thread.get('id', ''))}]({closed_label}) "
            f"{closed_thread.get('summary', '')}"
        )
    return "\n".join(lines)


def _parse_chronicle_response(response_text: str) -> dict | None:
    """LLM の応答テキストから JSON を抽出してパースする。

    コードブロック（```json ... ```）で囲まれていても対応する。
    LLM が null だけを返した場合は None を返して「変更なし」を示す。

    素直な json.loads で失敗した場合は json-repair で修復パースする。
    LLM が日本語文中で強調に `"..."` を使うと文字列値に裸のダブルクォートが
    混入して JSON が壊れる（実例: 2026-08-09〜11 の chronicle）。修復パースは
    このタイプの LLM 出力ミスから復旧するためのフォールバック。

    Args:
        response_text: LLM の応答テキスト。

    Returns:
        パース済み辞書。null 応答は None。パース失敗は空辞書。
    """
    return parse_lenient_json(response_text, feature_label="chronicle")


def _apply_working_memory_updates(
    character_id: str,
    parsed: dict,
    executor: ToolExecutor,
    source: str = "chronicle",
) -> dict:
    """棚卸し結果（thread_updates / new_threads / merges）をワーキングメモリへ反映する。

    Chronicle の JSON 棚卸し結果は最終的に MCP ツール群と同じ操作（post / close / reopen / merge）に
    分解できる。それらを ToolExecutor.execute() 経由で実行することで、タグ方式・tool-use 方式と
    同じ source of truth（tool_call_events）に Chronicle の操作も記録される。これにより
    Logs 画面でも Chronicle の効果がツール使用として可視化される。

    Args:
        character_id: 対象キャラクターID。
        parsed: _parse_chronicle_response() の結果辞書。
        executor: Chronicle 用に作られた ToolExecutor インスタンス。origin は
            execute(origin=...) で1呼び出しごとに渡す（executor のインスタンス状態は汚さない）。
        source: tool_call_events に記録する入口の識別。既定は "chronicle"。
            同じ棚卸し JSON を食う別バッチ（retrace_job など）から呼ぶときに差し替える。

    Returns:
        反映件数の辞書 {updated, created, merged}。
    """
    counts = {"updated": 0, "created": 0, "merged": 0}

    def _ran_ok(tool_name: str, args: dict, *, origin: str | None = None) -> bool:
        """execute(source="chronicle") を1回実行し、成功（エラー文字列でない）なら True を返す。

        ToolExecutor.execute() はツール失敗を例外ではなくエラー文字列で返すため、
        例外捕捉だけでなく result_looks_like_error も確認する。これにより
        「見つからないスレッドへの更新」等の失敗を成功として計上することを防ぐ。
        """
        try:
            result = executor.execute(tool_name, args, source=source, origin=origin)
        except Exception as e:
            logger.warning("chronicle: %s 失敗 args=%s error=%s", tool_name, args, e)
            return False
        if result_looks_like_error(result):
            logger.info("chronicle: %s スキップ args=%s detail=%s", tool_name, args, result)
            return False
        return True

    # 既存スレッドの更新
    for upd in parsed.get("thread_updates") or []:
        if not isinstance(upd, dict):
            continue
        thread_id = upd.get("id")
        if not thread_id:
            continue
        any_change = False

        # 内容（summary / atmosphere_tag / importance / new_post）の更新は
        # post_working_memory_thread の1呼び出しに集約できる。
        summary = upd.get("summary")
        atmosphere_tag = upd.get("atmosphere_tag")
        # importance は LLM 由来で非数値がありうる。安全に丸め、変換不能なら更新対象から外す。
        raw_importance = upd.get("importance")
        importance = _safe_float(raw_importance, None) if raw_importance is not None else None
        new_post = upd.get("new_post")
        if summary is not None or atmosphere_tag is not None or importance is not None or new_post:
            args = {"thread_id": str(thread_id)}
            if summary is not None:
                args["summary"] = str(summary)
            if atmosphere_tag is not None:
                args["atmosphere_tag"] = str(atmosphere_tag)
            if importance is not None:
                args["importance"] = importance
            if new_post:
                args["content"] = str(new_post)
            if _ran_ok("post_working_memory_thread", args):
                any_change = True

        # is_open フラグは close / reopen の独立ツールへ振り分ける。
        # None=変更なし。それ以外は bool() で真偽を取り（JSON の 0/1・文字列も拾う）、
        # 真→reopen / 偽→close。
        is_open = upd.get("is_open")
        if is_open is not None:
            tool = "reopen_working_memory_thread" if bool(is_open) else "close_working_memory_thread"
            if _ran_ok(tool, {"thread_id": str(thread_id)}):
                any_change = True

        if any_change:
            counts["updated"] += 1

    # 新規スレッド: post_working_memory_thread(thread_id 省略) で作成する。
    # origin は item ごとに違うため、execute(origin=...) で1呼び出しごとに渡す。
    for nt in parsed.get("new_threads") or []:
        if not isinstance(nt, dict):
            continue
        args = {
            "type": str(nt.get("type", "")),
            "summary": str(nt.get("summary", "")),
            "atmosphere_tag": str(nt.get("atmosphere_tag", "") or ""),
            "importance": _safe_float(nt.get("importance"), 0.5),
        }
        if nt.get("relation_target"):
            args["relation_target"] = str(nt["relation_target"])
        if nt.get("post"):
            args["content"] = str(nt["post"])
        if _ran_ok(
            "post_working_memory_thread", args,
            origin=_normalize_origin(nt.get("origin")),
        ):
            counts["created"] += 1

    # スレッド統合: from_ids を Close し、統合の経緯を into_id に追記する。
    for merge in parsed.get("merges") or []:
        if not isinstance(merge, dict):
            continue
        into_id = merge.get("into_id")
        from_ids = merge.get("from_ids") or []
        if not into_id or not from_ids:
            continue
        args = {
            "from_ids": [str(fid) for fid in from_ids],
            "into_id": str(into_id),
        }
        if merge.get("post"):
            args["post"] = str(merge["post"])
        if _ran_ok("merge_working_memory_threads", args):
            counts["merged"] += 1

    return counts


def _apply_distillation(
    character_id: str,
    parsed: dict,
    executor: ToolExecutor,
) -> dict:
    """昇格結果（inscribe）を長期記憶へ反映する。

    三段階の蒸留パイプライン上、Chronicle は第2段（WM → 長期記憶への昇格）のみを担う。
    第3段の inner_narrative への昇華（carve）は Forget バッチへ移譲したため、ここでは行わない。

    実行は ToolExecutor.execute("inscribe_memory", ..., source="chronicle") 経由。
    タグ・JSON・tool-use 方式 のいずれと同じ source of truth（tool_call_events）に記録される。
    各 item の origin は item ごとに違いうるため、execute(origin=...) で1呼び出しごとに渡す。

    Args:
        character_id: 対象キャラクターID。
        parsed: _parse_chronicle_response() の結果辞書。
        executor: Chronicle 用に作られた ToolExecutor インスタンス。

    Returns:
        反映件数の辞書 {inscribed}。
    """
    counts = {"inscribed": 0}

    for item in parsed.get("inscribe") or []:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        args = {
            "content": content,
            "category": str(item.get("category", "contextual")),
            # impact は LLM 由来で非数値がありうる。安全に丸める（変換不能なら 1.0）。
            "impact": _safe_float(item.get("impact"), 1.0),
        }
        try:
            result = executor.execute(
                "inscribe_memory", args, source="chronicle",
                origin=_normalize_origin(item.get("origin")),
            )
        except Exception as e:
            logger.warning("chronicle: 長期記憶への昇格失敗 char=%s error=%s", character_id, e)
            continue
        if not result_looks_like_error(result):
            counts["inscribed"] += 1

    return counts


async def _check_estrangement(
    char,
    sqlite: SQLiteStore,
    vector_store: "LanceStore" | None,
) -> None:
    """疎遠化条件を確認し、閾値超過で relationship_status を "estranged" に更新する。

    farewell_config.estrangement が未設定のキャラクターはスキップする。
    estrangement 確定後はベクトルストアのキャラクター定義 embedding も更新する。

    Args:
        char: キャラクター ORM オブジェクト。
        sqlite: SQLiteStore インスタンス。
        vector_store: LanceStore インスタンス（None の場合は embedding 更新をスキップ）。
    """
    farewell_config = getattr(char, "farewell_config", None)
    if not farewell_config:
        return
    estrangement = farewell_config.get("estrangement", {})
    lookback_days = estrangement.get("lookback_days")
    threshold = estrangement.get("negative_exit_threshold")
    if not lookback_days or not threshold:
        return

    since = datetime.now() - timedelta(days=lookback_days)
    count = sqlite.get_negative_exit_count(char.name, since)
    if count < threshold:
        return

    logger.info(
        "疎遠化確定 char=%s count=%d threshold=%d lookback_days=%d",
        char.name, count, threshold, lookback_days,
    )
    sqlite.update_character(char.id, relationship_status="estranged")

    if vector_store:
        try:
            vector_store.mark_definition_estranged(char.id)
        except Exception:
            logger.exception("ベクトルストア 疎遠化マーク失敗 char=%s", char.name)


async def run_chronicle(
    character_id: str,
    sqlite: SQLiteStore,
    target_date: str | None = None,   # "YYYY-MM-DD" — 省略時は chronicled_at IS NULL で選択
    *,
    prefetched_response_text: str | None = None,
    settings: dict | None = None,
    vector_store: "LanceStore" | None = None,
    memory_manager: InscribedMemoryManager | None = None,
    working_memory_manager: WorkingMemoryManager | None = None,
    prefetched_trpg_session_ids: list[str] | None = None,
) -> dict:
    """chronicle 処理を実行する（ワーキングメモリの棚卸し＋蒸留）。

    キャラクターの GhostModel に Open スレッド一覧と当日会話を渡し、
    スレッドの更新・新規作成・統合・Close、長期記憶/inner_narrative への蒸留を
    キャラクター自身に判断させる。chronicle 完了後に estrangement 判定を行う。

    Args:
        character_id: キャラクターの UUID。
        sqlite: SQLiteStore インスタンス。
        target_date: 処理対象日 "YYYY-MM-DD"。省略時は chronicled_at IS NULL のメッセージを対象とする。
        settings: グローバル設定辞書。省略時は SQLite から取得する。
        vector_store: LanceStore インスタンス（疎遠化時の embedding 更新に使用。None でもよい）。
        memory_manager: InscribedMemoryManager インスタンス（記憶蒸留・印象的記憶取得に使用）。
        working_memory_manager: WorkingMemoryManager インスタンス（棚卸しに必須）。
        prefetched_trpg_session_ids: バッチ呼び出し時の最適化用。run_pending_chronicles が
            事前計算した「このキャラが PC 参加している ensemble_pc セッション ID」を渡すと、
            get_*_trpg_turns_for_character の内部スキャンをスキップする（findings #13）。
            単体実行時は None でよい。
        prefetched_response_text: 既に取得済みの LLM 応答テキスト。指定された場合は
            LLM を呼び直さず、そのテキストを解釈して WM 更新・inscribe・mark を実行する。
            過去に JSON パース失敗などで反映できなかった応答を、修復パーサ経由で
            事後 replay する救済用途（例: 2026-08-09〜11 の裸ダブルクォート問題）。

    Returns:
        処理結果辞書 {status, counts, error (optional)}。
    """
    char = sqlite.get_character(character_id)
    if not char:
        return {"status": "error", "error": f"Character '{character_id}' not found"}

    char_label = f"{char.name}@GhostModel"

    if not char.ghost_model:
        logger.info("スキップ char=%s reason=ghost_model未設定", char_label)
        return {"status": "skipped", "reason": "ghost_model が未設定のためスキップ"}

    preset = sqlite.get_model_preset(char.ghost_model)
    if preset is None:
        return {"status": "error", "error": f"ghost_model '{char.ghost_model}' が見つかりません"}

    if working_memory_manager is None:
        return {"status": "error", "error": "working_memory_manager が渡されていません"}

    if target_date is not None:
        target_dt = datetime.fromisoformat(target_date)
        date_start = target_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        date_end = date_start + timedelta(days=1)
        messages = sqlite.get_messages_for_character_on_date(char.name, date_start, date_end)
        usual_turns = sqlite.get_usual_turns_for_character_on_date(character_id, date_start, date_end)
        trpg_turns = sqlite.get_trpg_turns_for_character_on_date(
            character_id, date_start, date_end,
            prefetched_session_ids=prefetched_trpg_session_ids,
        )
    else:
        messages = sqlite.get_unchronicled_messages_for_character(char.name)
        usual_turns = sqlite.get_unchronicled_usual_turns_for_character(character_id)
        trpg_turns = sqlite.get_unchronicled_trpg_turns_for_character(
            character_id,
            prefetched_session_ids=prefetched_trpg_session_ids,
        )

    # 通常チャット / うつつ / TRPG の 3 源泉をセクション分けで整形する。源泉ごとに
    # 立て付け（現実か遊びか・ユーザ共有か否か）が違うので、行頭ラベル混在ではなく
    # セクション・ヘッダで区別する方が、本人にも記憶の源泉が読み取りやすい。
    conversation_text = _format_conversation(
        messages=messages,
        usual_turns=usual_turns,
        trpg_turns=trpg_turns,
        self_character_id=character_id,
        self_character_name=char.name,
        sqlite=sqlite,
    )

    def _mark_chronicled() -> None:
        """当日会話として読んだ ChatMessage と ScenarioTurn (うつつ＋TRPG) を処理済みにする。

        chronicled_at をセットして二重処理（同じやり取りを翌日も当日会話に含める）を防ぐ。
        ChatMessage 側と、うつつ／TRPG 双方の ScenarioTurn を同じタイミングでマークする。

        target_date 経路では get_*_on_date が chronicled_at の有無を問わず取得するため、
        既に chronicled_at が立っているレコードに対して mark を再実行すると過去の
        棚卸し時刻が現在時刻に上書きされる（findings #8）。mark 対象は chronicled_at が
        None のものに限る。
        """
        if messages:
            unchronicled_msg_ids = [
                m.id for m in messages if getattr(m, "chronicled_at", None) is None
            ]
            if unchronicled_msg_ids:
                sqlite.mark_messages_as_chronicled(unchronicled_msg_ids)
        # うつつと TRPG は同じ scenario_turns テーブルなので mark API を共有できる。
        # 1 回の UPDATE で済むよう ID を束ねて渡す。
        scenario_turn_ids = [
            t.id for t in usual_turns if getattr(t, "chronicled_at", None) is None
        ] + [
            t.id for t in trpg_turns if getattr(t, "chronicled_at", None) is None
        ]
        if scenario_turn_ids:
            sqlite.mark_scenario_turns_as_chronicled(scenario_turn_ids)

    # Open スレッドは棚卸しの操作対象。Close 済みは参照用（再燃時の再オープン判断・merges 判断）。
    open_threads = working_memory_manager.list_threads_by_type(character_id, is_open=True)
    open_threads_text = _format_threads(open_threads, "（Open なスレッドはありません）")
    closed_threads = working_memory_manager.list_threads_by_type(character_id, is_open=False)
    closed_threads_text = _format_threads(
        closed_threads[:_CLOSED_THREADS_LIMIT], "（Close したスレッドはまだありません）"
    )

    # Open × Close の重複疑い検出（気づき誘導）。Open な task/topic ごとに
    # 意味的に近い Close 済みスレッドを引き、見つかったぶんだけ参考情報として提示する。
    # close は実行しない（記憶の取捨選択はキャラクター本人が行う）。
    # embedding 検索（infinity への HTTP）が Open スレッド件数ぶん走るが、
    # 夜間バッチなのでレイテンシは許容する。infinity 障害時に棚卸し全体を
    # 落とさないよう、失敗は握り潰して「該当なし」に倒す。
    similarity_hints: list[tuple[dict, dict]] = []
    for t in open_threads:
        if t.get("type") not in ("task", "topic"):
            continue
        try:
            matches = working_memory_manager.find_similar_closed_threads(character_id, t)
        except Exception as e:
            logger.warning(
                "類似 Close スレッド検索に失敗 char=%s thread=%s error=%s",
                char_label, t.get("id"), e,
            )
            continue
        for m in matches:
            similarity_hints.append((t, m))
    similarity_hints_text = _format_similarity_hints(similarity_hints)

    memories = (
        _format_memories(memory_manager.get_top_memorable(character_id, limit=30))
        if memory_manager is not None
        else "（記憶データなし）"
    )

    current_farewell_config = getattr(char, "farewell_config", None)
    farewell_config_text = (
        json.dumps(current_farewell_config, ensure_ascii=False, indent=2)
        if current_farewell_config
        else "（まだ設定されていません）"
    )

    prompt_text = _PROMPT_TEMPLATE.format(
        character_name=char.name,
        target_date_label=_target_date_label(target_date, messages, usual_turns, trpg_turns),
        open_threads=open_threads_text,
        closed_threads=closed_threads_text,
        similarity_hints=similarity_hints_text,
        conversation=conversation_text,
        memories=memories,
        farewell_emotion_rubric=EMOTION_RUBRIC.strip(),
        farewell_config=farewell_config_text,
    )

    if settings is None:
        settings = sqlite.get_all_settings()
    if prefetched_response_text is not None:
        # 救済 replay 経路: 過去の debug ログ等から取得済みの応答をそのまま解釈する
        logger.info("prefetched_response_text を使用（replay 経路） char=%s len=%d",
                    char_label, len(prefetched_response_text))
        response_text = prefetched_response_text
    else:
        try:
            logger.debug("LLM呼び出し char=%s target_date=%s", char_label, target_date or "unchronicled")
            response_text = await ask_character(
                character_id=character_id,
                preset_id=char.ghost_model,
                messages=[{"role": "user", "content": prompt_text}],
                sqlite=sqlite,
                settings=settings,
                recall_query=None,
                feature_label="chronicle",
                working_memory_manager=working_memory_manager,
            )
        except Exception as e:
            logger.exception("エラー char=%s", char_label)
            return {"status": "error", "error": str(e)}
        if response_text is None:
            return {"status": "error", "error": "LLMからの応答が取得できませんでした"}

    parsed = _parse_chronicle_response(response_text)
    if parsed is None:
        # null 応答 = 変更なし
        logger.info("変更なし（null応答） char=%s", char_label)
        _mark_chronicled()
        return {"status": "success", "counts": {}}
    if not parsed:
        logger.warning("JSONパース失敗 char=%s raw=%.100s", char_label, response_text)
        return {"status": "error", "error": "JSON のパースに失敗しました", "raw": response_text[:500]}

    # フェーズ2/3 を実行する ToolExecutor を作る。タグ方式・tool-use 方式と同じ
    # 関門（execute）を通すことで、Chronicle の各操作も tool_call_events に source="chronicle"
    # として記録され、Logs 画面でツール使用として可視化される。
    executor = ToolExecutor(
        character_id=character_id,
        session_id=None,
        memory_manager=memory_manager,
        working_memory_manager=working_memory_manager,
        # default_origin は item ごとに書き換えるが、初期値は "real" に置く。
        default_origin="real",
        source_preset_id=char.ghost_model or "",
    )

    # フェーズ2: ワーキングメモリの棚卸し
    wm_counts = _apply_working_memory_updates(character_id, parsed, executor)
    # フェーズ3: 長期記憶への昇格（inscribe）。inner_narrative への昇華は Forget へ移譲済み
    # memory_manager が None なら inscribe は呼び出し時に NoneType エラーになるためスキップ。
    if memory_manager is not None:
        distill_counts = _apply_distillation(character_id, parsed, executor)
    else:
        distill_counts = {"inscribed": 0}

    # farewell_config: null 以外の dict が返された場合のみ更新する
    fc_value = parsed.get("farewell_config")
    if isinstance(fc_value, dict) and fc_value:
        sqlite.update_character(character_id, farewell_config=fc_value)

    _mark_chronicled()

    # farewell_config が設定されていれば疎遠化判定を行う
    updated_char = sqlite.get_character(character_id)
    if updated_char:
        await _check_estrangement(updated_char, sqlite, vector_store)

    counts = {**wm_counts, **distill_counts}

    # 意図の拾い上げ（めぐり Phase 4・Chronicle 同乗）: 「あとに残りそうな『〜したい』は
    # ある？　なければないでいい」を本人に問い、14日超 active の意図も本人に裁かせる
    # （満ちた／手放す／不満／このまま継続）。
    # 会話で芽生えた意図は WM に残り、ここ（夢の中）で発見される。
    # 拾い上げの失敗は Chronicle 本体の成功を壊さない。
    try:
        from backend.services.intents import run_intent_pickup
        pickup = await run_intent_pickup(
            character_id,
            sqlite,
            settings or sqlite.get_all_settings(),
            born_from="night_chronicle",
            memory_manager=memory_manager,
            working_memory_manager=working_memory_manager,
        )
        # スキップ・失敗時は counts に載せない（counts は「実施した処理の件数」の辞書）
        if pickup.get("status") == "success":
            counts["intents"] = {
                k: pickup.get(k, 0)
                for k in ("created", "fulfilled", "settled", "expired", "soured")
            }
    except Exception:
        logger.exception("意図の拾い上げに失敗 char=%s", char_label)

    # タイムライン封筒（night.chronicle）: 夢（WM棚卸し・蒸留）が走ったことを正本に載せる。
    # 中身は payload 完結（昇格数などの外形のみ。個々の記憶は memory.inscribed が載る）。
    sqlite.record_timeline_event(
        character_id=character_id,
        event_type="night.chronicle",
        actor="character",
        origin="real",
        payload={"counts": counts},
    )
    logger.info("完了 char=%s counts=%s", char_label, counts)
    return {"status": "success", "counts": counts}


def record_night_error(sqlite, scheduler: str, character_id: str, error) -> None:
    """夜間処理の失敗を決定ログへ残す。記録の失敗で夜間処理を止めない。"""
    try:
        sqlite.record_scheduler_decision(
            scheduler, "error", character_id=character_id, reason=str(error or "")[:500],
        )
    except Exception:
        logger.exception("決定ログへの記録に失敗 scheduler=%s char=%s", scheduler, character_id)


async def run_pending_chronicles(
    sqlite: SQLiteStore,
    vector_store: "LanceStore" | None = None,
    memory_manager: InscribedMemoryManager | None = None,
    working_memory_manager: WorkingMemoryManager | None = None,
) -> None:
    """全キャラクターに対して chronicle を実行する。

    _chronicle_scheduler から呼び出される。chronicled_at IS NULL のメッセージが対象。
    ghost_model が設定されていないキャラクターはスキップする。

    Args:
        sqlite: SQLiteStore インスタンス。
        vector_store: LanceStore インスタンス（疎遠化時の embedding 更新に使用。None でもよい）。
        memory_manager: InscribedMemoryManager インスタンス（記憶蒸留に使用。None でもよい）。
        working_memory_manager: WorkingMemoryManager インスタンス（棚卸しに必須）。
    """
    # 対象キャラ判定は計器 chronicle_backlog と共有する（ズレると永久誤検知になる）
    targets = sqlite.list_chronicle_target_characters()
    settings = sqlite.get_all_settings()

    # ensemble_pc セッションを1度だけスキャンしてキャラ別 prefetch を作る
    # （findings #13）。これにより run_chronicle 内の TRPG ターン取得がキャラ毎の
    # 全件スキャンを避けられる。空 dict は『TRPG 参加歴ありキャラ無し』を意味する。
    trpg_session_ids_by_char = sqlite.list_trpg_session_ids_by_character()

    logger.info("開始 対象=%d キャラ", len(targets))

    for char in targets:
        new_message_id()
        current_log_feature.set("chronicle")
        current_log_target.set(char.name)
        try:
            result = await run_chronicle(
                character_id=char.id,
                sqlite=sqlite,
                settings=settings,
                vector_store=vector_store,
                memory_manager=memory_manager,
                working_memory_manager=working_memory_manager,
                prefetched_trpg_session_ids=trpg_session_ids_by_char.get(char.id, []),
            )
        except Exception as e:
            logger.warning("失敗 char=%s: %s", char.id, e)
            result = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        if result.get("status") == "error":
            # 計器 scheduler_error が拾う（成功は night.chronicle 封筒が残るので記録しない）
            record_night_error(sqlite, "chronicle", char.id, result.get("error"))

    logger.info("完了")
