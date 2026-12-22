"""앱 전체를 모의 Gemini 클라이언트로 실행해 화면 흐름을 검증합니다."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from google.genai import types  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import imnotai_core as core  # noqa: E402


def fake_client_factory(calls):
    def list_models():
        def m(name, actions=("generateContent",)):
            return SimpleNamespace(name=name, supported_actions=list(actions))
        return [m("models/gemini-3.5-flash-lite"), m("models/gemini-3.8-flash"),
                m("models/gemini-3.5-flash-image")]

    def generate_content(model, contents, config):
        paragraphs = json.loads(contents.split("<paragraphs>\n", 1)[1].rsplit("\n</paragraphs>", 1)[0])
        calls.append((model, paragraphs))
        body = {
            "paragraphs": [p.replace("통해", "활용해") for p in paragraphs],
            "detected_patterns": [{"pattern": "통해", "replacement": "활용해", "reason": "번역투"}],
        }
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            parsed=None, text=json.dumps(body, ensure_ascii=False),
        )

    return lambda api_key: SimpleNamespace(
        models=SimpleNamespace(list=list_models, generate_content=generate_content)
    )


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = []
    monkeypatch.setattr(core.genai, "Client", fake_client_factory(calls))
    at = AppTest.from_file(str(ROOT / "imnotaiapp.py"), default_timeout=30)
    at.calls = calls
    return at.run()


def widget(at, label):
    return next(w for w in list(at.sidebar.text_input) + list(at.sidebar.selectbox) if w.label.startswith(label))


def test_first_render_without_key(app):
    assert not app.exception
    assert any("[AI 티 제거하기]" in i.value for i in app.info)
    assert widget(app, "사용할 Gemini 모델").options  # 비상용 후보라도 있다


def test_models_come_from_api_and_best_is_default(app):
    app.sidebar.text_input[0].set_value("test-key").run()
    select = widget(app, "사용할 Gemini 모델")
    assert select.options == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]  # 이미지 모델 제외, 최신 flash 우선
    assert select.value == "gemini-3.8-flash"


def test_full_flow_preserves_paragraphs_and_special_chars(app):
    app.sidebar.text_input[0].set_value("test-key").run()
    text = "기술을 통해 3~5명이 일한다. 비용은 $10~$20이다.\n\n둘째 문단\n셋째 문단"
    app.text_area[0].set_value(text)
    app.main.button[0].click().run()  # [AI 티 제거하기]
    assert not app.exception
    assert not app.error

    expected = "기술을 활용해 3~5명이 일한다. 비용은 $10~$20이다.\n\n둘째 문단\n셋째 문단"
    # 결과 본문은 st.code로 출력 → 마크다운 해석 없이 줄바꿈·~·$ 가 그대로
    assert [c.value for c in app.code] == [expected]
    assert app.calls[0][0] == "gemini-3.8-flash"
    assert app.calls[0][1] == ["기술을 통해 3~5명이 일한다. 비용은 $10~$20이다.", "둘째 문단", "셋째 문단"]
    assert any("실제 변경률" in m.label for m in app.metric)


def test_result_survives_sidebar_change(app):
    app.sidebar.text_input[0].set_value("test-key").run()
    app.text_area[0].set_value("기술을 통해 발전한다.\n\n끝.")
    app.main.button[0].click().run()
    assert len(app.code) == 1

    app.sidebar.slider[0].set_value(50).run()  # 사이드바 설정 변경 → 화면 재실행
    assert len(app.code) == 1                  # 원래 코드는 여기서 결과가 사라졌다
    assert app.code[0].value == "기술을 활용해 발전한다.\n\n끝."


def test_empty_input_and_missing_key_messages(app):
    app.main.button[0].click().run()
    assert any("API Key" in e.value for e in app.error)

    app.sidebar.text_input[0].set_value("test-key").run()
    app.main.button[0].click().run()
    assert any("텍스트를 입력" in w.value for w in app.warning)


def test_server_side_key_from_env_needs_no_typing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    calls = []
    monkeypatch.setattr(core.genai, "Client", fake_client_factory(calls))
    at = AppTest.from_file(str(ROOT / "imnotaiapp.py"), default_timeout=30).run()
    assert widget(at, "사용할 Gemini 모델").options[0] == "gemini-3.8-flash"  # 키 입력 없이 모델 목록 조회됨
    at.text_area[0].set_value("기술을 통해 발전한다.")
    at.main.button[0].click().run()
    assert not at.error and at.code[0].value == "기술을 활용해 발전한다."


def test_example_and_clear_buttons(app):
    click = lambda label: next(b for b in app.main.button if b.label == label).click().run()
    click("예시 넣기")
    assert "사료되어집니다" in app.text_area[0].value
    click("지우기")
    assert app.text_area[0].value == ""


def test_stale_result_is_flagged(app):
    app.sidebar.text_input[0].set_value("test-key").run()
    app.text_area[0].set_value("기술을 통해 발전한다.")
    app.main.button[0].click().run()
    app.text_area[0].set_value("다른 글이다.").run()
    assert any("바뀌었습니다" in i.value for i in app.info)
