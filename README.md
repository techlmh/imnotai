# ✍️ im-not-ai Web (한글 AI 티 제거기)

AI가 작성한 한국어 텍스트 특유의 어색한 흔적(AI-tell)을 감지하고, 원문의 중요한 정보와 맥락은 그대로 유지하면서 보다 자연스러운 한국어 문체로 다듬어 주는 웹 애플리케이션입니다.

이 프로젝트는 [Myeonghan-Lee/im-not-ai](https://github.com/Myeonghan-Lee/im-not-ai) 프로젝트의 영감과 교정 가이드라인(Taxonomy)을 기반으로 하며, **Google Gemini API**와 **Streamlit**을 결합하여 브라우저에서 누구나 쉽게 사용할 수 있도록 구현되었습니다.

---

## 🌟 주요 특징

- **의미 불변 (Fidelity First):** 원문의 사실, 데이터 수치, 고유 명사, 직접 인용문 등은 임의로 변형하지 않고 원형대로 보존합니다. 숫자 표기가 달라진 단락은 경고로 알려 줍니다.
- **근거 기반 (Span-Grounded):** 전체를 새로 쓰지 않고, 번역투나 반복 등 어색함이 탐지된 어구(Span) 중심으로 미세 수정합니다.
- **과윤문 제한 (No Over-Polish):** 설정한 변경 제한 수준(10~50%)을 프롬프트에 전달하고, **실제 변경률은 원문과 결과를 직접 비교해서 계산**합니다. 상한을 넘은 단락은 경고합니다.
- **단락 구조 보존:** 원문의 줄바꿈(단락 구분)은 코드가 그대로 보존합니다. 모델은 단락 내용만 다듬으므로 문서를 붙여 넣어도 구조가 바뀌지 않습니다.
- **모델 자동 반영:** 사용 가능한 Gemini 모델 목록을 API에서 직접 조회합니다. 모델이 새로 나오거나 종료돼도 코드를 고칠 필요가 없습니다.

---

## 🚀 실행

```bash
pip install -r requirements.txt
streamlit run imnotaiapp.py
```

### API Key 설정

- 사이드바에 직접 입력하거나,
- 서버에 미리 설정할 수 있습니다 (둘 다 없으면 입력창만 표시).
  - 환경변수 `GEMINI_API_KEY`, 또는
  - `.streamlit/secrets.toml`에 `GEMINI_API_KEY = "..."` (이 파일은 `.gitignore`에 포함되어 있습니다)

> ⚠️ 서버 키를 설정한 앱을 **공개 배포**하면 누구나 내 키의 할당량을 쓰게 됩니다. 서버 키는 비공개 앱에서만 사용하세요.

### 모델 선택

- 목록은 입력한 API Key로 실제 호출 가능한 `generateContent` 모델만 보여 줍니다 (이미지·음성·임베딩 모델 제외).
- 정렬: 안정 버전 > 프리뷰, Flash > Flash-Lite > Pro, 높은 버전 우선. 가장 위의 모델이 기본 선택입니다.
- 선택한 모델이 종료되어 404가 나면 안내 메시지가 표시됩니다. 사이드바의 **모델 목록 새로고침**(1시간 캐시)을 누르거나 다른 모델을 고르세요.
- 목록에 아직 없는 신규 모델은 **모델 ID 직접 입력**란에 쓰면 우선 적용됩니다. `gemini-flash-latest` 같은 별칭은 항상 최신으로 연결되지만, 어느 날 모델이 바뀔 수 있습니다.

### 단락 구분 방식

| 방식 | 언제 |
|---|---|
| 자동 (기본) | 글 모양을 보고 아래 둘 중 하나를 고릅니다 |
| 줄바꿈마다 단락 | Word, 웹, ChatGPT 등에서 복사한 글 |
| 빈 줄마다 단락 | PDF 복사처럼 문장 중간에서 줄이 꺾여 있고 단락 사이만 빈 줄인 글 |

어느 쪽이든 원문의 줄바꿈 개수·위치는 결과에 그대로 유지됩니다.

---

## 🛠️ 기술 스택

- **Frontend/UI:** Streamlit
- **AI Engine:** Google Gemini API (`google-genai` SDK, `response_schema`로 구조화된 JSON 응답)
- **Deployment:** Streamlit Community Cloud (GitHub 연동 무료 배포 지원)

---

## 📂 프로젝트 구조

```text
imnotai/
├── imnotaiapp.py       # Streamlit 화면 (UI)
├── imnotai_core.py     # 핵심 로직: 모델 조회, 단락 분리/재결합, Gemini 호출, 변경률 계산
├── tests/              # pytest (실제 API 호출 없이 모의 클라이언트로 검증)
├── requirements.txt    # 의존성 패키지 목록
└── README.md           # 프로젝트 가이드라인 (현재 파일)
```

## ✅ 테스트

```bash
pip install pytest
python -m pytest -q tests
```

Gemini 호출은 가짜 클라이언트로 대체하므로 API Key 없이 실행됩니다.
