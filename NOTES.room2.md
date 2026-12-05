## Ingest (Room 2)
- Chunk 350 token max (prefix judul+bagian ikut dihitung), overlap 50 token; Groq 8K TPM, jadi top-5 chunk tetap kecil.
- Token dihitung pakai tokenizer model embedding; model max_seq_length dinaikkan 128 -> 512 agar chunk tidak terpotong.
- Pemotongan per kalimat, tidak melewati batas kalimat; overlap hanya dalam satu bagian.
- Bagian kecil digabung sampai chunk >= 85% ukuran target (--min-fill 0 = satu bagian satu chunk).
- Tiap chunk diawali "Judul dokumen | Bagian" supaya retrieval antar paket tidak tertukar.
- Idempotent per filename: hapus dokumen lama + chunk, insert ulang dalam satu transaksi (gagal = data lama utuh).
- PDF scan (tanpa teks) dilewati dengan peringatan; OCR sengaja tidak dipasang (berat untuk WSL 4GB).
