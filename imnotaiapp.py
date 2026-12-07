import os
from pathlib import Path

import streamlit as st

from imnotai_core import (
    FALLBACK_MODELS,
    MODE_BLANK,
    MODE_LINE,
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


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ 설정 및 API Key")

    default_key = server_api_key()
    typed_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="서버에 설정된 키 사용 중" if default_key else "",
        help="Google AI Studio에서 발급받은 API Key. 비워 두면 서버에 설정된 키(있을 때)를 씁니다.",
    )
    api_key = typed_key or default_key

    # 모델 목록은 API에서 직접 가져옵니다 (모델이 출시/종료돼도 코드 수정 불필요).
    models = FALLBACK_MODELS
    if api_key:
        try:
            with st.spinner("사용 가능한 모델을 확인하는 중..."):
                models = cached_models(api_key) or FALLBACK_MODELS
        except Exception as e:
            st.warning(f"모델 목록을 불러오지 못해 기본 후보를 보여줍니다. ({explain_error(e)})")
    else:
        st.caption("API Key를 입력하면 사용 가능한 모델 목록이 표시됩니다.")

    model_option = st.selectbox(
        "사용할 Gemini 모델",
        models,
        index=0,
        help="이 API Key로 실제 사용 가능한 모델입니다. 안정 버전 > 프리뷰, Flash > Flash-Lite 순으로 정렬됩니다.",
    )
    custom_model = st.text_input(
        "모델 ID 직접 입력 (선택)",
        placeholder="예: gemini-flash-latest",
        help="목록에 아직 없는 신규 모델을 쓰고 싶을 때만 입력하세요. 입력하면 위 선택보다 우선합니다.",
    ).strip().removeprefix("models/")
    model_to_use = custom_model or model_option

    if st.button("모델 목록 새로고침"):
        cached_models.clear()
        st.rerun()

    st.markdown("---")
    rewrite_intensity = st.slider(
        "최대 변경 비율 제한", min_value=10, max_value=50, value=30, step=5, format="%d%%"
    )
    target_tone = st.selectbox(
        "타겟 어조 및 장르",
        ["원본 장르 유지", "비즈니스/공식 보고서 톤", "부드러운 대화체", "에세이/칼럼 톤"],
    )

    paragraph_mode_label = st.radio(
        "단락 구분 방식",
        ["줄바꿈마다 단락 (Word·웹·ChatGPT 붙여넣기)", "빈 줄마다 단락 (줄 중간에서 꺾인 텍스트)"],
        help=(
            "원문의 줄바꿈은 결과에도 그대로 유지됩니다. 문서가 한 줄씩 단락이면 첫 번째를, "
            "PDF 복사처럼 문장 중간에서 줄이 꺾여 있고 단락 사이만 빈 줄이면 두 번째를 고르세요."
        ),
    )
    paragraph_mode = MODE_LINE if paragraph_mode_label.startswith("줄바꿈") else MODE_BLANK


# ---------------------------------------------------------------------------
# 메인 화면: 좌(원본) / 우(결과)
# ---------------------------------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("원본 텍스트")
    input_text = st.text_area(
        "AI가 생성하여 다소 어색함이 느껴지는 텍스트를 입력해 주세요.",
        height=400,
        placeholder=(
            "예시: 기술의 발전을 통해 우리는 삶을 편리하게 만들 수 있을 것입니다. "
            "첫째로 업무 생산성이 향상되어지며, 둘째로 의사소통에 있어서 어색함이 줄어듭니다. "
            "결론적으로 이는 매우 중대한 변화라 사료되어집니다."
        ),
    )
    run = st.button("AI 티 제거하기", type="primary")

if run:
    if not api_key:
        st.error("사이드바에서 Google Gemini API Key를 입력하세요.")
    elif not input_text.strip():
        st.warning("변환할 텍스트를 입력해 주세요.")
    else:
        progress = st.progress(0.0, text="한국어 고유의 흐름으로 문체 다듬는 중...")

        def on_progress(done: int, total: int) -> None:
            progress.progress(done / max(total, 1), text=f"문체 다듬는 중... ({done}/{total})")

        try:
            st.session_state["result"] = rewrite_document(
                api_key,
                model_to_use,
                input_text,
                max_change=rewrite_intensity,
                tone=target_tone,
                mode=paragraph_mode,
                on_progress=on_progress,
            )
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
        st.success("자연스러운 교정이 완료되었습니다!")
        st.markdown("### ✨ 다듬어진 텍스트")
        # st.code는 마크다운으로 해석하지 않아 줄바꿈·특수문자(~, $, * 등)가 원문 그대로 보이고,
        # 우측 상단에 복사 버튼도 제공됩니다.
        st.code(result.text, language=None, wrap_lines=True, height=400)
        st.download_button(
            "결과 .txt로 저장",
            data=result.text,
            file_name="humanized.txt",
            mime="text/plain; charset=utf-8",
        )

        st.markdown("---")
        over_limit = result.change_rate > result.max_change
        st.metric(
            label="실제 변경률 (원문과 직접 비교)",
            value=f"{result.change_rate}%",
            delta=f"상한 {result.max_change}% 대비 {result.change_rate - result.max_change:+.1f}%p",
            delta_color="inverse",
        )
        if over_limit:
            st.warning("전체 변경률이 설정한 상한을 넘었습니다. 상한을 높이거나 결과를 직접 확인해 주세요.")
        st.caption(f"사용 모델: {result.model} · 단락 {len(result.paragraphs)}개 처리")

        for w in result.warnings:
            st.warning(w)

        if result.patterns:
            st.markdown("### 🔍 감지된 패턴 및 수정 사항")
            st.dataframe(
                [
                    {"수정 전": p["pattern"], "수정 후": p["replacement"], "사유": p["reason"]}
                    for p in result.patterns
                ],
                hide_index=True,
            )
