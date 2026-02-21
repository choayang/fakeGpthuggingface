# HF RAG Chatbot (FastAPI × React)

ChatGPT API 없이 Hugging Face의 BGE-M3 임베딩과 HF Inference LLM으로 구성한 RAG 스트리밍 챗봇 예제입니다. FastAPI 백엔드는 BGE-M3로 문서를 검색하고, Hugging Face Inference API를 통해 토큰 단위로 응답을 스트리밍합니다. 프런트엔드는 NDJSON 스트림을 실시간으로 그려줍니다.

## 구성

- `backend/`: FastAPI 애플리케이션. `/chat/stream`에서 RAG + HF LLM 스트리밍 응답을 제공합니다.
- `frontend/`: Vite + React + TypeScript UI. NDJSON 스트림을 읽어 토큰 단위로 표시합니다.

## 사전 준비

1. Hugging Face Access Token 준비 (`HF_API_TOKEN`)
2. macOS (Apple Silicon 포함)에서 Python 3.11+ 와 Node.js 18+ 권장
3. 저장소 루트에 `.env` 파일 생성 (예시는 `env.example` 참고)

```bash
cp env.example .env
```

필요 시 `frontend/.env` 에 `VITE_API_BASE_URL` 를 정의해 백엔드 주소를 오버라이드할 수 있습니다.

## 백엔드 실행

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 환경변수

- `HF_API_TOKEN` (필수) : Hugging Face Inference API 토큰
- `HF_LLM_MODEL` (기본: `mistralai/Mistral-7B-Instruct-v0.3`)
- `BGE_MODEL` (기본: `BAAI/bge-m3`)
- `EMBEDDING_DEVICE` (기본: `cpu`, GPU 사용 시 `cuda:0` 등)
- `RETRIEVER_TOP_K` (기본: `3`)
- `MAX_NEW_TOKENS` (기본: `512`)
- `LLM_TEMPERATURE` (기본: `0.3`)
- `ALLOWED_ORIGINS` (쉼표 구분, 기본: `http://localhost:5173`)
- `KNOWLEDGE_BASE_PATH` (기본: `backend/app/data/knowledge_base.json`)

FastAPI 문서는 `http://localhost:8000/docs` 에서 확인 가능합니다.

## 프런트엔드 실행

```bash
cd frontend
npm install
npm run dev
```

기본 개발 서버는 `http://localhost:5173` 에서 동작하며, 백엔드의 `/chat/stream` 엔드포인트를 호출합니다.

## 전체 동작 확인

1. 백엔드를 8000 포트에서 실행
2. 프런트엔드를 5173 포트에서 실행
3. 브라우저에서 `http://localhost:5173` 접속 후 메시지를 입력하면 BGE-M3 기반 RAG 스트리밍 응답을 확인할 수 있습니다.

## 테스트

- `backend`: FastAPI 라우트는 `pytest` 나 `httpx` 클라이언트로 단위 테스트를 작성할 수 있습니다 (추가 작업 필요).
- `frontend`: `npm run test` (테스트 러너 추가 시) 또는 Cypress/E2E (별도 구성 필요).

## 배포 아이디어

- 백엔드: Dockerize 후 Render/Fly/Heroku 등에 배포
- 프런트엔드: Static build (`npm run build`) 후 Vercel/Netlify 등에 배포

## 라이선스

MIT

