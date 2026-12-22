import os
import time
from pathlib import Path

import streamlit as st

from imnotai_core import (
    FALLBACK_MODELS,
    MODE_AUTO,
    MODE_BLANK,
    MODE_LINE,
    detect_mode,
    diff_html,
    explain_error,
    list_text_models,
    rewrite_document,
)

st.set_page_config(page_title="한글 AI 티 제거기 (im-not-ai Web)", layout="wide")

st.title("✍️ 한글 AI 티 제거기 (im-not-ai Web)")
st.caption("AI가 쓴 어색한 한국어 문체를 감지하고, 고유 정보는 유지하며 자연스럽게 교정합니다.")


# ---------------------------------------------------------------------------
# 설정 도우미
# ---------------------------------------------------------------------------

def server_api_key() -> str:
    """서버에 설정된 키(환경변수 또는 .streamlit/secrets.toml). 없으면 빈 문자열.

    Streamlit 구버전은 secrets 파일이 없을 때 st.secrets에 접근만 해도 화면에 오류 상자를
    띄우므로, 환경변수를 먼저 확인하고 secrets 파일이 실제로 있을 때만 st.secrets를 읽습니다.
    (Streamlit Community Cloud의 Secrets도 최상위 키는 환경변수로 노출됩니다.)
    """
    key = os.environ.get("GEMINI_API_KEY", "")
    if key:
        return key
    secret_files = [Path.home() / ".streamlit" / "secrets.toml", Path.cwd() / ".streamlit" / "secrets.toml"]
    if any(p.exists() for p in secret_files):
        try:
            return st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
    return ""


@st.cache_data(ttl=3600, show_spinner=False)
def cached_models(api_key: str) -> list[str]:
    return list_text_models(api_key)


EXAMPLE_TEXT = (
    "기술의 발전을 통해 우리는 삶을 편리하게 만들 수 있을 것입니다. "
    "첫째로 업무 생산성이 향상되어지며, 둘째로 의사소통에 있어서 어색함이 줄어듭니다. "
    "결론적으로 이는 매우 중대한 변화라 사료되어집니다."
)

PARAGRAPH_MODES = {
    "자동 (권장)": MODE_AUTO,
    "줄바꿈마다 단락": MODE_LINE,
    "빈 줄마다 단락": MODE_BLANK,
}


def set_source(text: str) -> None:
    st.session_state["source"] = text
    if not text:
        st.session_state.pop("result", None)
        st.session_state.pop("error", None)


def load_file() -> None:
    uploaded = st.session_state.get("upload")
    if uploaded is None:
        return
    data = uploaded.getvalue()
    for encoding in ("utf-8-sig", "cp949"):  # 윈도우 메모장의 옛 한글 인코딩까지
        try:
            set_source(data.decode(encoding))
            return
        except UnicodeDecodeError:
            pass
    st.toast("파일 인코딩을 읽을 수 없습니다. UTF-8로 저장해 주세요.")


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ 설정")

    default_key = server_api_key()
    typed_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="서버에 설정된 키 사용 중" if default_key else "",
        help="비워 두면 서버에 설정된 키(있을 때)를 씁니다.",
    )
    api_key = typed_key or default_key
    if not default_key:
        st.markdown("[API Key 발급받기](https://aistudio.google.com/apikey)")

    target_tone = st.selectbox(
        "어조 및 장르",
        ["원본 장르 유지", "비즈니스/공식 보고서 톤", "부드러운 대화체", "에세이/칼럼 톤"],
    )
    rewrite_intensity = st.slider(
        "최대 변경 비율", min_value=10, max_value=50, value=30, step=5, format="%d%%",
        help="낮을수록 원문에 가깝게, 높을수록 많이 다듬습니다.",
    )

    fast = st.toggle("빠른 처리", value=True, help="모델의 '생각' 단계를 줄여 빠르게 응답합니다. 끄면 더 느리지만 꼼꼼합니다.")

    with st.expander("고급 설정"):
        # 모델 목록은 API에서 직접 가져옵니다 (모델이 출시/종료돼도 코드 수정 불필요).
        models = FALLBACK_MODELS
        if api_key:
            try:
                with st.spinner("사용 가능한 모델을 확인하는 중..."):
                    models = cached_models(api_key) or FALLBACK_MODELS
            except Exception as e:
                st.warning(f"모델 목록을 불러오지 못해 기본 후보를 보여줍니다. ({explain_error(e)})")

        model_option = st.selectbox(
            "사용할 Gemini 모델", models, index=0,
            help="안정 버전 > 프리뷰, Flash > Flash-Lite 순으로 정렬됩니다.",
        )
        custom_model = st.text_input(
            "모델 ID 직접 입력 (선택)",
            placeholder="예: gemini-flash-latest",
            help="입력하면 위 선택보다 우선합니다.",
        ).strip().removeprefix("models/")
        model_to_use = custom_model or model_option

        if st.button("모델 목록 새로고침"):
            cached_models.clear()
            st.rerun()

        paragraph_mode = PARAGRAPH_MODES[st.radio(
            "단락 구분 방식",
            list(PARAGRAPH_MODES),
            help="자동은 PDF처럼 문장 중간에서 줄이 꺾인 글인지 판별합니다. 결과가 어색하면 직접 고르세요.",
        )]


# ---------------------------------------------------------------------------
# 메인 화면: 좌(원본) / 우(결과)
# ---------------------------------------------------------------------------

if not api_key:
    st.info(
        "처음이신가요? 왼쪽 사이드바(모바일은 왼쪽 위 » 버튼)에 Gemini API Key를 입력하세요. "
        "[API Key 발급받기](https://aistudio.google.com/apikey)"
    )

col1, col2 = st.columns(2)

with col1:
    st.subheader("원본 텍스트")
    input_text = st.text_area(
        "어색하게 느껴지는 글을 붙여 넣으세요.",
        key="source",
        height=400,
        placeholder=f"예시: {EXAMPLE_TEXT}",
    )
    st.caption(f"{len(input_text):,}자 (공백 포함) · 글자 수는 입력창 밖을 누르면 갱신됩니다.")

    b1, b2, b3 = st.columns([2, 1, 1])
    run = b1.button("AI 티 제거하기", type="primary", width="stretch")
    b2.button("예시 넣기", on_click=set_source, args=(EXAMPLE_TEXT,), width="stretch")
    b3.button("지우기", on_click=set_source, args=("",), width="stretch")

    st.file_uploader("또는 파일 불러오기 (.txt, .md)", type=["txt", "md"], key="upload", on_change=load_file)

settings = (input_text, model_to_use, rewrite_intensity, target_tone, paragraph_mode, fast)

if run:
    if not api_key:
        st.error("사이드바에서 Google Gemini API Key를 입력하세요.")
    elif not input_text.strip():
        st.warning("변환할 텍스트를 입력해 주세요.")
    else:
        progress = st.progress(0.0, text="문체 다듬는 중...")

        def on_progress(done: int, total: int) -> None:
            progress.progress(done / max(total, 1), text=f"문체 다듬는 중... ({done}/{total})")

        started = time.monotonic()
        try:
            st.session_state["result"] = rewrite_document(
                api_key,
                model_to_use,
                input_text,
                max_change=rewrite_intensity,
                tone=target_tone,
                mode=detect_mode(input_text) if paragraph_mode == MODE_AUTO else paragraph_mode,
                on_progress=on_progress,
                fast=fast,
                fallback_model=next((m for m in models if "flash-lite" in m and m != model_to_use), None),
            )
            st.session_state["made_from"] = settings
            st.session_state["seconds"] = time.monotonic() - started
            st.session_state.pop("error", None)
        except Exception as e:
            st.session_state.pop("result", None)
            st.session_state["error"] = explain_error(e)
        finally:
            progress.empty()

# 결과는 session_state에 저장해 두고 버튼 밖에서 그립니다.
# (사이드바 설정을 건드려 화면이 다시 실행돼도 결과가 사라지지 않습니다.)
with col2:
    st.subheader("교정 결과")
    result = st.session_state.get("result")

    if st.session_state.get("error"):
        st.error(st.session_state["error"])
    elif result is None:
        st.info("왼쪽에 텍스트를 넣고 [AI 티 제거하기]를 누르면 여기에 결과가 나타납니다.")
    else:
        source_text = st.session_state["made_from"][0]
        if st.session_state["made_from"] != settings:
            st.info("입력이나 설정이 바뀌었습니다. 반영하려면 [AI 티 제거하기]를 다시 누르세요.")

        for w in result.warnings:
            st.warning(w)

        tab_text, tab_diff, tab_list = st.tabs(["결과", "바뀐 곳 비교", f"수정 내역 ({len(result.patterns)})"])

        with tab_text:
            # st.code는 마크다운으로 해석하지 않아 줄바꿈·특수문자가 그대로 보이고, 복사 버튼도 제공됩니다.
            st.code(result.text, language=None, wrap_lines=True, height=400)
            st.caption("오른쪽 위 아이콘을 누르면 복사됩니다.")
            st.download_button(
                "결과 .txt로 저장",
                data=result.text,
                file_name="humanized.txt",
                mime="text/plain; charset=utf-8",
            )

        with tab_diff:
            st.caption("빨간 취소선은 원문, 초록 밑줄은 고친 표현입니다.")
            st.html(
                "<style>.diff{white-space:pre-wrap;line-height:1.9;max-height:400px;overflow:auto}"
                ".diff del{background:#ffd9d6;color:#8a1c13}"
                ".diff ins{background:#d4f4dd;color:#14532d;margin-left:2px}</style>"
                f'<div class="diff">{diff_html(source_text, result.text)}</div>'
            )

        with tab_list:
            if result.patterns:
                st.dataframe(
                    [
                        {"수정 전": p["pattern"], "수정 후": p["replacement"], "사유": p["reason"]}
                        for p in result.patterns
                    ],
                    hide_index=True,
                )
            else:
                st.write("보고된 수정 내역이 없습니다.")

        st.metric(
            label="실제 변경률 (원문과 직접 비교)",
            value=f"{result.change_rate}%",
            delta=f"{result.change_rate - result.max_change:+.1f}%p (상한 {result.max_change}%)",
            delta_color="inverse",
        )
        if result.change_rate > result.max_change:
            st.warning("전체 변경률이 설정한 상한을 넘었습니다. 상한을 높이거나 결과를 직접 확인해 주세요.")
        st.caption(f"사용 모델: {result.model} · 단락 {len(result.paragraphs)}개 처리 · {st.session_state['seconds']:.1f}초")
