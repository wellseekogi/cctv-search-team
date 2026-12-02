// UI 설정. 실제 D의 API를 연결할 때는 mock을 false로, apiBase를 API 주소로 바꾼다.
window.UI_CONFIG = {
  mock: !location.pathname.startsWith("/ui/"), // serve.py는 독립적인 정적 UI 점검 서버
  apiBase: "",                        // "" = 화면을 제공한 서버와 같은 주소(D 합의: FastAPI의 /ui/ 경로). 따로 띄우면 "http://127.0.0.1:8000"
  seek_tolerance_ms: 250,             // 명세 E 2: seek 허용 오차
  box_visible_ms: 700,                // 영상 위 박스는 검색된 시각 ±이 값(ms) 안에서만 표시한다
  top_k_default: 6,                   // 화면의 "보여 줄 후보 수" 기본값. 명세 D 4의 API 기본값(10)과는 별개
  top_k_max: 50,
  text_max_len: 500,                  // 명세 D 2: 공백 처리 후 1~500자
  image_max_bytes: 5000000,
  image_max_pixels: 16000000,
  image_min_side_px: 32,
  clip_max_bytes: 16 * 1024 * 1024 * 1024, // 영상 등록(live): 서버 상한(16 GiB)과 같게 맞춘다
  clip_max_seconds: 24 * 60 * 60,          // 최대 24시간 녹화본 지원
  mock_delay_ms: 400,                 // 가짜 API의 응답 지연
  mock_video_url: "",                 // mock 모드에서 쓸 로컬 영상(없으면 화면에서 파일 선택)
  // 검색창 아래에 보여 줄 예시 질문. 무인매장 점주 상황 기준.
  // 시연 데이터(MEVA·VIRAT)로 실제 검색해 보고 결과가 잘 나오는 문장으로 팀이 다듬는다.
  examples: [
    "가방에 물건을 담는 사람",
    "검은 모자를 쓴 사람이 계산대 앞에 서 있는 장면",
    "출입문으로 들어오는 사람",
    "회색 후드티를 입은 사람이 매장을 떠나는 장면"
  ]
};
