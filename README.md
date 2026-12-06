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
- Dua penyedia embedding: `local` (e5) atau `gemini` (API, untuk deploy ringan)
- Pertanyaan tanpa nama paket (mis. pelunasan): aturan tiap paket dibawa ke LLM, atau pengguna diminta memilih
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
| Embedding | lokal `intfloat/multilingual-e5-small` (384 dim) atau `gemini-embedding-2` (768 dim) |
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

## Penyedia embedding
| `EMBEDDING_PROVIDER` | Tabel | Image | Ambang |
|---|---|---|---|
| `local` (default) | `documents_v2`, `chunks_v2` | `Dockerfile` | `RETRIEVAL_MIN_SIMILARITY` |
| `gemini` | `documents_gemini`, `chunks_gemini` | `Dockerfile.render` (tanpa torch) | `RETRIEVAL_MIN_SIMILARITY_GEMINI` |

Siapkan data Gemini dari komputer lokal (image lengkap, karena chunking memakai tokenizer e5 agar chunk kedua penyedia sama):
```powershell
docker compose exec api python -m scripts.apply_hybrid_schema --provider gemini
docker compose exec -e EMBEDDING_PROVIDER=gemini api python -m scripts.ingest
docker compose exec api python -m scripts.eval_retrieval --provider gemini   # menyarankan ambang
```
- `gemini-embedding-2` tidak menerima `task_type`; tugas ditulis di teks (`task: search result | query: ...`, `title: none | text: ...`) sesuai [dokumentasi](https://ai.google.dev/gemini-api/docs/embeddings).
- Limit free tier per project terlihat di Google AI Studio; halaman [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) tidak mencantumkannya untuk model ini.
- 429: request web menunggu sebentar lalu gagal dengan HTTP 429; ingest dan eval menunggu sampai jendela per menit lewat.
- Pada free tier, Google dapat memakai konten untuk memperbaiki produknya. Jangan kirim data pribadi.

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

Set terpisah 19 pertanyaan (`scripts/eval_holdout.py`), e5 lokal, **sebelum** perbaikan pertanyaan ambigu:

| hit@4 | Peringkat-1 | MRR | Ambang 0,80 salah blokir (pertanyaan berjawaban) | Perilaku jawaban |
|---|---|---|---|---|
| 12/12 | 10/12 | 0,90 | 0/12 | 18/19 |

Satu kegagalan ("Kapan paling lambat pelunasan?") mendorong perbaikan di `app/rag/ambiguity.py`. Karena itu,
hasil set ini **setelah** perbaikan bukan lagi hasil holdout murni; laporkan terpisah. Hasil setelah perbaikan,
hasil Gemini, dan `scripts/eval_ambiguous.py` (pertanyaan ambigu baru): *belum diisi*.
```powershell
docker compose exec api python -m scripts.eval_retrieval --mode new
docker compose exec api python -m scripts.eval_holdout
docker compose exec api python -m scripts.eval_holdout --answers --fix off   # perilaku lama, memakai kuota LLM
docker compose exec api python -m scripts.eval_holdout --answers --fix on
docker compose exec api python -m scripts.eval_ambiguous --answers
docker compose exec api python -m scripts.diagnose "Kapan paling lambat pelunasan?"
```

## Keterbatasan
- Dataset sangat kecil (4 PDF fiktif); hasil evaluasi tidak bisa digeneralisasi.
- Skor pertanyaan berjawaban dan tanpa jawaban tumpang tindih; ambang tidak memisahkan semuanya.
- Penandaan sumber bergantung pada model. Jika penanda tidak ada dan nama dokumen tidak cocok, sumber dikosongkan.
- Sumber yang ditampilkan tidak membuktikan isi jawaban benar.
- Perbaikan pertanyaan ambigu hanya mengenali topik pelunasan, DP, pembatalan, harga anak, dan hotel.
- Cache dan rate limit ada di memori: hilang saat restart, dan hanya benar dengan **1 instance**.
- PDF hasil scan tidak didukung (tanpa OCR). Tidak ada autentikasi maupun UI chat.

## Deploy ke Render Free (512 MB)
Image `Dockerfile.render` tidak memuat model; embedding lewat Gemini API. Database diisi dari komputer lokal.

### Ukur RAM dulu
```powershell
docker compose -p render -f docker-compose.render.yml up --build -d
curl.exe http://localhost:10000/health
docker stats --no-stream                      # saat diam
# kirim beberapa pertanyaan, lalu lihat puncaknya (byte; butuh cgroup v2):
docker compose -p render -f docker-compose.render.yml exec api cat /sys/fs/cgroup/memory.peak
docker compose -p render -f docker-compose.render.yml down
```
Job CI `deploy-image` juga membangun image ini dan mencetak pemakaian memori saat diam.

### Langkah
1. Push kode ke GitHub. Di Render: **New > Blueprint**, pilih repo dan branch (`render.yaml`).
2. Isi `DATABASE_URL` (Session pooler), `GROQ_API_KEY`, `GEMINI_API_KEY`.
3. Setelah kalibrasi, isi `RETRIEVAL_MIN_SIMILARITY_GEMINI` di `render.yaml` lalu push.
4. Cek `https://<nama>.onrender.com/health`: `status: ok`, `embedding_provider: gemini`.

### Variabel
| Nama | Rahasia | Nilai demo |
|---|---|---|
| `DATABASE_URL` | ya | URI Session pooler |
| `GROQ_API_KEY` | ya | key Groq |
| `GEMINI_API_KEY` | ya | key Gemini |
| `EMBEDDING_PROVIDER` | tidak | `gemini` |
| `GEMINI_EMBEDDING_MODEL` / `GEMINI_EMBEDDING_DIM` | tidak | `gemini-embedding-2` / `768` |
| `RETRIEVAL_MIN_SIMILARITY_GEMINI` | tidak | hasil kalibrasi (0 = mati) |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_PER_DAY` | tidak | `5` / `200` |
| `CLIENT_IP_HEADER` | tidak | `true-client-ip` |
| `PORT` | tidak | `10000` |

Jangan commit `.env`.

### Batasan Render Free
- Service tidur setelah 15 menit tanpa trafik; bangun sekitar 1 menit. Bisa di-restart kapan saja ([dokumen](https://render.com/docs/free)).
- Cache dan hitungan limit harian hilang setiap tidur/restart, jadi batas 200/hari tidak ketat.
- Tidak ada shell: ingest dilakukan dari lokal.
- IP klien dibaca dari `True-Client-IP`. Dasarnya pengamatan komunitas ([contoh](https://github.com/johnbeynon/header-test)) bahwa edge Render menimpanya, bukan jaminan resmi. Uji setelah deploy. Jika header tidak ada, semua pengguna berbagi satu kuota.

Platform lain: Railway (`railway.json`) dan Cloud Run tetap bisa memakai `Dockerfile` lengkap (sediakan 1 GiB).
Railway: `CLIENT_IP_HEADER=x-real-ip`. Cloud Run: `TRUSTED_PROXY_HOPS=1`.
