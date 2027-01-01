# PIUFeets

- **웹 버전 바로가기**: https://obinox.github.io/PIUFeets/

Pump It Up 공식 유튜브 채보 영상(16:9 직캡, 싱글 · 듀얼 싱글 `P1+P2` · 더블)에서 일반 노트와 롱노트를 추출하고, 몸통 8방향 회전·발 앞뒤(Toe/Heel 브라켓)·롱노트 고정을 반영한 전역 Viterbi DP 엔진으로 최적 발 배치를 계산하는 프로젝트입니다.

두 가지 실행 방식을 함께 제공합니다:
1. **[GitHub Pages 정적 웹 버전](https://obinox.github.io/PIUFeets/) (`docs/`)** — 유튜브 URL 스캔(또는 로컬 MP4 스캔)으로 분석 후 YouTube IFrame 위에 발 배치를 동기화 표시.
2. **로컬 PC Python 앱 (`piufeets/` + `web/`)** — `yt-dlp` 60fps 오프라인 다중 패스 분석 + 로컬 캐싱으로 최고 정밀도 제공.

---

## 1. GitHub Pages 정적 웹 배포 (`docs/`)

1. 이 저장소를 GitHub에 푸시합니다.
2. 저장소 **Settings → Pages → Build and deployment**:
   - Source: **Deploy from a branch**
   - Branch: **`main`**, Folder: **`/docs`** → Save
3. 배포된 HTTPS 페이지에서:
   - 공식 PIU 유튜브 URL 입력 → **`열기`** → **`스캔`** 클릭 → Chrome/Edge 팝업에서 **현재 탭 공유** 허용
   - 스캔이 끝나면 공유가 자동 종료되고 발 배치를 계산해 YouTube 영상 위에 바로 오버레이합니다.
   - 로컬 MP4 파일은 **`MP4`** 버튼으로 탭 공유 없이 바로 분석할 수 있습니다.

로컬에서 `docs/` 정적 웹을 미리 테스트하려면:
```powershell
python -m http.server 8080 --directory docs
```
브라우저에서 `http://127.0.0.1:8080` 접속.

---

## 2. 로컬 Python 앱 실행 (`piufeets/`)

```powershell
# 최초 1회
py -3.14 -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"

# 실행 (http://127.0.0.1:8000 자동 오픈)
.\.venv\Scripts\python.exe -m piufeets
```

---

## 주요 기능

- **3종 공식 레이아웃 자동 판별**: `single_solo`(단일 5패널), `dual_single`(좌 P1 + 우 P2 5패널, 예: `S16 / S19`), `double`(통합 10패널). 듀얼 싱글은 기본으로 1개 채보 단독 보기 + 상단 탭에서 `P1 | P2 | 양쪽` 전환 지원.
- **생체역학 발 배치 솔버**:
  - 8방향 몸통 회전(`0°, ±45°, ±90°, ±135°, 180°`) 및 연속 **360° 스핀** 추적
  - 발 앞뒤 투영 및 브라켓 **발끝(Toe) / 뒤꿈치(Heel)** 자동 구분 (더블 중앙 `P1↗+P2↖`, `P1↘+P2↙` 포함)
  - 프리셋(`정석 틀기`, `브라켓`, `틀기 최소`, `커스텀` 슬라이더) 변경 시 즉시 재계산
- **실시간 발판 애니메이션**: 발이 패널 사이를 부드럽게 이동·회전하며, 브라켓은 자연스러운 발 크기로 두 패널 경계 중앙에 배치.
- **L/R 수동 고정 & 레이아웃 보정**: 일시정지 상태에서 노트 `클릭`(L/R 고정), `Alt+클릭`(고정 해제), `보정` 버튼으로 리셉터·레인 미세 조정 후 재추출.

## 테스트 실행

```powershell
# Python 백엔드·비전·발배치 테스트 (29개)
.\.venv\Scripts\pytest.exe -v

# GitHub Pages 정적 웹 JS 엔진 테스트 (Node)
node --test tests/test_static_js_engines.mjs
```
