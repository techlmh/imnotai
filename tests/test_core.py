import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import imnotai_core as core  # noqa: E402
from google.genai import errors, types  # noqa: E402


# ---------------------------------------------------------------- 단락 분리/재결합

def roundtrip(text, mode):
    doc = core.parse_document(text, mode)
    return doc.join({})


@pytest.mark.parametrize("mode", [core.MODE_LINE, core.MODE_BLANK])
@pytest.mark.parametrize("text", [
    "한 단락",
    "첫째 단락\n둘째 단락",
    "첫째 단락\n\n둘째 단락\n\n\n셋째 단락",
    "  들여쓰기 유지\n\t탭 유지  \n",
    "\n\n앞뒤 빈 줄\n\n",
    "윈도우\r\n줄바꿈\r\n\r\n단락",
    "",
])
def test_roundtrip_preserves_text(text, mode):
    # 모델이 아무것도 바꾸지 않으면, 원문과 (줄바꿈 정규화 외에) 완전히 같아야 한다.
    assert roundtrip(text, mode) == text.replace("\r\n", "\n")


def test_line_mode_splits_every_newline():
    doc = core.parse_document("가\n나\n\n다", core.MODE_LINE)
    assert [s.core for s in doc.contents] == ["가", "나", "다"]
    assert doc.separators == ["\n", "\n\n"]


def test_blank_mode_keeps_wrapped_lines_together():
    doc = core.parse_document("문장 앞부분\n문장 뒷부분\n\n다음 단락", core.MODE_BLANK)
    assert [s.core for s in doc.contents] == ["문장 앞부분\n문장 뒷부분", "다음 단락"]


def test_join_replaces_only_targets_and_keeps_separators():
    doc = core.parse_document("  가\n\n나\n", core.MODE_LINE)
    ids = doc.targets()
    out = doc.join({ids[0]: "A", ids[1]: "B"})
    assert out == "  A\n\nB\n"


def test_make_batches_respects_limits():
    texts = ["a" * 10] * 7
    assert core.make_batches(texts, max_chars=25) == [[0, 1], [2, 3], [4, 5], [6]]
    assert core.make_batches(["x" * 100, "y"], max_chars=10) == [[0], [1]]
    assert core.make_batches([], max_chars=10) == []


# ---------------------------------------------------------------- 변경률 / 숫자

def test_change_rate():
    assert core.change_rate("같은 문장", "같은 문장") == 0.0
    assert core.change_rate("", "무엇이든") == 0.0
    assert 40 < core.change_rate("abcdefghij", "abcdeXXXXX") < 60


def test_numbers_differ():
    assert not core.numbers_differ("매출 1,200억 원, 3.5%", "3.5%가 늘어 매출은 1,200억 원")
    assert core.numbers_differ("매출 1,200억 원", "매출 1,300억 원")
    assert not core.numbers_differ("끝났다.", "끝났다")


# ---------------------------------------------------------------- 모델 정렬

def test_model_sort_prefers_stable_flash_highest_version():
    names = [
        "gemini-flash-latest",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-2.5-flash-lite",
        "gemini-3.9-flash-preview",
        "gemini-3.10-flash",
    ]
    ordered = sorted(names, key=core._model_sort_key)
    assert ordered[0] == "gemini-3.10-flash"      # 3.10 > 3.8 (문자열이 아닌 숫자 비교)
    assert ordered.index("gemini-3.8-flash") < ordered.index("gemini-3.9-flash-preview")
    assert ordered.index("gemini-3.6-flash") < ordered.index("gemini-3.5-flash-lite")
    assert ordered[-1] == "gemini-flash-latest"   # 버전 없는 별칭은 맨 뒤


def test_list_text_models_filters(monkeypatch):
    def m(name, actions=("generateContent",)):
        return SimpleNamespace(name=name, supported_actions=list(actions))

    fake = SimpleNamespace(models=SimpleNamespace(list=lambda: [
        m("models/gemini-3.8-flash"),
        m("models/gemini-3.5-flash-image"),
        m("models/gemini-3.1-flash-tts-preview"),
        m("models/gemini-embedding-001", ("embedContent",)),
        m("models/gemma-3-27b-it"),
        m("models/gemini-3.5-flash-lite"),
    ]))
    monkeypatch.setattr(core.genai, "Client", lambda api_key: fake)
    assert core.list_text_models("k") == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


# ---------------------------------------------------------------- Gemini 호출 (가짜 클라이언트)

class FakeClient:
    """paragraphs 배열을 받아 behaviour(paragraphs, call_no)로 응답을 만든다."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        payload = contents.split("<paragraphs>\n", 1)[1].rsplit("\n</paragraphs>", 1)[0]
        paragraphs = json.loads(payload)
        self.calls.append(paragraphs)
        out = self.behaviour(paragraphs, len(self.calls))
        if isinstance(out, Exception):
            raise out
        if isinstance(out, SimpleNamespace):
            return out
        body = {"paragraphs": out, "detected_patterns": [
            {"pattern": "를 통해", "replacement": "로", "reason": "번역투"}
        ]}
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            parsed=None, text=json.dumps(body, ensure_ascii=False),
        )


def run(monkeypatch, text, behaviour, mode=core.MODE_LINE, **kw):
    client = FakeClient(behaviour)
    monkeypatch.setattr(core.genai, "Client", lambda api_key: client)
    result = core.rewrite_document(
        "k", "m", text, max_change=30, tone="원본 장르 유지", mode=mode, **kw
    )
    return result, client


def test_paragraph_structure_is_preserved(monkeypatch):
    text = "첫째 문단입니다.\n\n둘째 문단입니다.\n셋째 문단입니다.\n\n\n넷째 문단입니다."
    result, client = run(monkeypatch, text, lambda ps, n: [p.replace("문단", "단락") for p in ps])
    assert result.text == "첫째 단락입니다.\n\n둘째 단락입니다.\n셋째 단락입니다.\n\n\n넷째 단락입니다."
    assert len(client.calls) == 1 and len(client.calls[0]) == 4
    assert [p["pattern"] for p in result.patterns] == ["를 통해"]


def test_model_cannot_add_newlines_to_break_structure(monkeypatch):
    # 모델이 단락 안에 줄바꿈을 넣어도 단락 수는 입력과 같아야 하고 구분자는 원문 것이 쓰인다.
    result, _ = run(monkeypatch, "가가가\n\n나나나", lambda ps, n: [p + "." for p in ps])
    assert result.text == "가가가.\n\n나나나."


def test_count_mismatch_retries_then_succeeds(monkeypatch):
    def behaviour(ps, n):
        return ps[:-1] if n == 1 else ps  # 첫 호출만 개수를 틀림

    result, client = run(monkeypatch, "가\n나\n다", behaviour)
    assert result.text == "가\n나\n다"
    assert len(client.calls) == 2
    assert not result.warnings


def test_persistent_mismatch_splits_batch_then_keeps_original(monkeypatch):
    def behaviour(ps, n):
        return [] if len(ps) == 1 and ps[0] == "나" else [p + "!" for p in ps] if len(ps) == 1 else ps[:-1]

    result, client = run(monkeypatch, "가\n나\n다\n라", behaviour)
    assert result.text.split("\n") == ["가!", "나", "다!", "라!"]  # '나'만 원문 유지
    assert any("원문을 유지" in w for w in result.warnings)


def test_max_tokens_is_treated_as_format_error(monkeypatch):
    def behaviour(ps, n):
        if n == 1:
            return SimpleNamespace(
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
                parsed=None, text="{",
            )
        return ps

    result, client = run(monkeypatch, "가\n나", behaviour)
    assert result.text == "가\n나" and len(client.calls) >= 2


def test_api_errors_are_not_swallowed(monkeypatch):
    err = errors.APIError(404, {"error": {"message": "models/x is not found"}})
    client = FakeClient(lambda ps, n: err)
    monkeypatch.setattr(core.genai, "Client", lambda api_key: client)
    with pytest.raises(errors.APIError):
        core.rewrite_document("k", "m", "가", max_change=30, tone="t")
    assert len(client.calls) == 1  # 재시도/분할 없이 즉시 전파


def test_warnings_for_over_limit_and_changed_numbers(monkeypatch):
    result, _ = run(
        monkeypatch,
        "매출은 100억 원이다\n\n그대로 둔다",
        lambda ps, n: ["완전히 다른 문장으로 바뀜 200억", ps[1]],
    )
    assert result.paragraphs[0].change_rate > 30 and result.paragraphs[0].numbers_changed
    assert result.paragraphs[1].change_rate == 0
    assert any("상한" in w for w in result.warnings)
    assert any("숫자" in w for w in result.warnings)
    assert 0 < result.change_rate < 100


def test_only_whitespace_paragraphs_are_not_sent(monkeypatch):
    result, client = run(monkeypatch, "가\n \n나", lambda ps, n: ps)
    assert client.calls == [["가", "나"]]
    assert result.text == "가\n \n나"


def test_explain_error_messages():
    assert "모델을 찾을 수 없습니다" in core.explain_error(errors.APIError(404, {}))
    assert "API 키" in core.explain_error(errors.APIError(403, {}))
    assert "한도" in core.explain_error(errors.APIError(429, {}))
    assert "작동 중 오류" in core.explain_error(RuntimeError("x"))


# ---------------------------------------------------------------- 자동 단락 판별 / 비교 표시

def test_detect_mode():
    wrapped = "기술의 발전은 우리의 삶을 여러 방면에서 크게\n바꾸어 놓았으며 앞으로도 그러한 흐름은 계속\n이어질 것으로 보인다."
    assert core.detect_mode(wrapped) == core.MODE_BLANK
    lines = "기술의 발전은 우리의 삶을 크게 바꾸어 놓았다.\n앞으로도 이러한 흐름은 계속 이어질 것이다.\n우리는 대비해야 한다."
    assert core.detect_mode(lines) == core.MODE_LINE
    assert core.detect_mode("- 하나\n- 둘\n- 셋") == core.MODE_LINE


def test_diff_html_marks_changes_and_escapes():
    out = core.diff_html("<b> 기술을 통해", "<b> 기술로")
    assert "<del>" in out and "<ins>" in out
    assert "&lt;b&gt;" in out and "<b>" not in out


# ---------------------------------------------------------------- 재시도 / 예비 모델

def _server_error(code=503):
    return errors.APIError(code, {"error": {"message": "overloaded"}})


def test_transient_error_is_retried(monkeypatch):
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    result, client = run(monkeypatch, "가\n나", lambda ps, n: _server_error() if n == 1 else ps)
    assert result.text == "가\n나" and len(client.calls) == 2


def test_falls_back_to_lighter_model(monkeypatch):
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    result, client = run(
        monkeypatch, "가", lambda ps, n: _server_error() if n <= 3 else ps, fallback_model="lite"
    )
    assert result.model == "lite" and len(client.calls) == 4
    assert any("lite" in w for w in result.warnings)


def test_batches_keep_order_when_parallel(monkeypatch):
    text = "\n".join(f"{i}번" for i in range(20))
    result, client = run(monkeypatch, text, lambda ps, n: ps, max_chars=6)
    assert result.text == text and len(client.calls) > 3


def test_thinking_is_reduced():
    assert core.thinking_config("gemini-3.8-flash").thinking_level.value.lower() == "low"
    assert core.thinking_config("gemini-2.5-flash").thinking_budget == 0
    assert core.thinking_config("gemini-flash-latest") is None
