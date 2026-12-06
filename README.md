# Asisten Travel AI (RAG)

API tanya-jawab berbahasa Indonesia tentang paket wisata. Jawaban disusun dari dokumen PDF.
Ini proyek portofolio: **semua data agen, paket, dan harga fiktif**.

<!-- Tempat GIF demo: simpan di docs/demo.gif lalu hapus tanda komentar -->
<!-- ![Demo](docs/demo.gif) -->
> 🎬 *GIF/screenshot demo belum ditambahkan.*

## Fitur
- `POST /chat`: jawaban beserta daftar sumber (dokumen dan halaman)
- Hybrid search: vektor (pgvector) + full-text Postgres, digabung dengan RRF
- Boost untuk paket dan hari itinerary yang disebut
- Ambang kemiripan: pertanyaan yang skor terbaiknya terlalu rendah tidak dikirim ke LLM
- Baris "Sumber" dibuat dari metadata chunk yang ditandai dipakai oleh model; kosong saat menolak
- Fallback antar model LLM, cache jawaban, rate limit per IP dan harian
- `GET /health` untuk cek database

## Arsitektur
```mermaid
flowchart LR
  PDF --> I[Ingest: bersihkan, chunk, embed] --> DB[(Supabase Postgres + pgvector)]
  U[Pengguna] --> A[FastAPI /chat] --> L{Rate limit + cache}
  L --> R[Retrieval hybrid + RRF + boost] --> DB
  R --> T{Skor terbaik >= ambang?}
  T -- tidak --> N[Jawaban tidak ditemukan]
  T -- ya --> G[LLM via Groq] --> S[Jawaban + sumber]
```

| Bagian | Teknologi |
|---|---|
| API | FastAPI, Python 3.12, Docker |
| Embedding | `intfloat/multilingual-e5-small` (384 dimensi, CPU) |
| Database | Supabase Postgres + pgvector |
| LLM | Groq: `openai/gpt-oss-120b`, cadangan `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |

## Cara menjalankan (Windows PowerShell)
Butuh Docker Desktop, project Supabase, dan API key Groq.

```powershell
Copy-Item .env.example .env      # isi DATABASE_URL (Session pooler) dan GROQ_API_KEY
docker compose up --build -d     # build pertama lama: model diunduh ke dalam image
docker compose exec api python -m scripts.apply_hybrid_schema
docker compose exec api python -m scripts.ingest      # PDF ditaruh di data/pdfs
curl.exe http://localhost:8000/health
Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat -ContentType "application/json" -Body '{"question":"Berapa harga paket Bali?"}'
```
Dokumentasi interaktif: `http://localhost:8000/docs`. Folder `data/` tidak ikut di repo.

## Tes
Tes tidak butuh API key, database, atau unduhan model (memakai stub).
```powershell
docker run --rm -v "${PWD}:/src" -w /src python:3.12-slim sh -c "pip install -q -r requirements-ci.txt && python -m pytest -q -p no:cacheprovider"
```
CI GitHub Actions menjalankan tes yang sama pada setiap push dan pull request.
Tes contoh PDF dilewati jika `data/pdfs` tidak ada (termasuk di CI).

## Evaluasi retrieval
14 pertanyaan (10 punya jawaban) pada data fiktif, korpus 15 chunk (baseline).

| Konfigurasi | hit@4 | Peringkat-1 | MRR |
|---|---|---|---|
| Baseline MiniLM | 9/10 | 2/10 | 0,48 |
| e5 + perbaikan chunking/boost | 10/10 | 9/10 | 0,95 |

- Hybrid aktif atau mati menghasilkan peringkat yang sama pada set ini.
- Konfigurasi akhir: ambang 0,80, top_k 6, anggaran konteks 2800 token (perkiraan).
- Perbaikan dikembangkan sambil melihat set ini, jadi angkanya cenderung optimistis.

Set terpisah 19 pertanyaan (`scripts/eval_holdout.py`) **tidak dipakai untuk tuning**. Hasil: *belum diisi*.
```powershell
docker compose exec api python -m scripts.eval_retrieval --mode new
docker compose exec api python -m scripts.eval_holdout
docker compose exec api python -m scripts.eval_holdout --answers   # memakai kuota LLM
```

## Keterbatasan
- Dataset sangat kecil (4 PDF fiktif); hasil evaluasi tidak bisa digeneralisasi.
- Skor pertanyaan berjawaban dan tanpa jawaban tumpang tindih; ambang tidak memisahkan semuanya.
- Penandaan sumber bergantung pada model. Jika penanda tidak ada dan nama dokumen tidak cocok, sumber dikosongkan.
- Sumber yang ditampilkan tidak membuktikan isi jawaban benar.
- Cache dan rate limit ada di memori: hilang saat restart, dan hanya benar dengan **1 instance**.
- PDF hasil scan tidak didukung (tanpa OCR). Tidak ada autentikasi maupun UI chat.

## Deploy
Image sudah berisi model, membaca env `PORT`, dan berjalan 1 worker. RAM terukur 658 MiB, sediakan 1 GiB.
Database diisi (ingest) dari komputer lokal ke Supabase yang sama.

### Variabel
| Nama | Rahasia | Nilai demo |
|---|---|---|
| `DATABASE_URL` | ya | URI Session pooler |
| `GROQ_API_KEY` | ya | key Groq |
| `RATE_LIMIT_PER_MINUTE` | tidak | 5 |
| `RATE_LIMIT_PER_DAY` | tidak | 200 |
| `CLIENT_IP_HEADER` | tidak | Railway: `x-real-ip` |
| `TRUSTED_PROXY_HOPS` | tidak | Cloud Run: `1` |

Jangan commit `.env`. Simpan rahasia hanya di secret manager atau menu variabel platform.
Batas harian dihitung per request (termasuk yang dari cache) dan kembali nol saat instance restart.

### Cloud Run
1. Buat secret `DATABASE_URL` dan `GROQ_API_KEY` di Secret Manager, beri service account runtime peran *Secret Manager Secret Accessor*.
2. Deploy:
```powershell
gcloud run deploy travel-rag --source . --region asia-southeast2 --allow-unauthenticated `
  --memory 1Gi --cpu 1 --cpu-boost --concurrency 4 --min-instances 0 --max-instances 1 `
  --set-secrets "DATABASE_URL=DATABASE_URL:latest,GROQ_API_KEY=GROQ_API_KEY:latest" `
  --set-env-vars "RATE_LIMIT_PER_MINUTE=5,RATE_LIMIT_PER_DAY=200,TRUSTED_PROXY_HOPS=1"
```
Dengan min 0 instance, request pertama setelah idle lambat. Jika ditambah load balancer, periksa lagi `TRUSTED_PROXY_HOPS`.

### Railway
1. New Project, Deploy from GitHub repo, pilih branch. `railway.json` memakai Dockerfile, healthcheck `/health`, 1 replika.
2. Isi variabel: dua rahasia, `RATE_LIMIT_PER_MINUTE=5`, `RATE_LIMIT_PER_DAY=200`, `CLIENT_IP_HEADER=x-real-ip`.
3. Generate Domain, lalu cek `/health`. Jangan menambah replika.
