# Jeli — Investigasi Multi-Agent AI Pra-Pembayaran

**Jeli** adalah aplikasi audit & deteksi potensi *payment fraud* pra-pembayaran berbasis **mesin aturan deterministik + 4 sub-agen AI** dengan kontrol manusia (*Human-in-the-Loop*), pemisahan wewenang (*Segregation of Duties / RBAC*), isolasi *prompt injection*, dan segel audit digital **SHA-256**.

---

## Arsitektur Utama

1. **Mesin Screening Deterministik (`backend/rules.py`)**
   - Mengelompokkan tagihan lintas pemasok (Union-Find) berdasarkan kesamaan rekening tujuan, nomor telepon (setelah normalisasi `62`), dan nama pemasok.
   - Mengevaluasi 5 aturan kontrol secara pasti tanpa halusinasi LLM:
     - `SPLIT_PURCHASING`
     - `BANK_CHANGE_COOLING_OFF`
     - `THREE_WAY_MATCH`
     - `APPROVAL_VELOCITY`
     - `NEW_SUPPLIER_DUE_DILIGENCE`
   - Mendeteksi domain email tiruan (*homoglyph*) & pola *prompt injection*.
2. **Pipeline 4 Sub-Agen AI (`backend/agents/` & `backend/orchestrator.py`)**
   - **Investigator Agent** (Gemini): merencanakan investigasi, memanggil tool bukti, dan mengisolasi email eksternal sebagai data mentah.
   - **Challenge Agent** (Groq / OpenAI-compatible — *cross-model critic*): menguji tandingan temuan Investigator dan memeriksa kontrak payung aktif untuk mencegah *false positive*.
   - **Resolver Agent** (Gemini): menghitung eksposur deterministik & menyusun usulan tindakan dari katalog tetap (`ai_fund_access = Rp0`, berhenti di `WAITING_HUMAN_APPROVAL`).
   - **Verification Agent** (Gemini + tool deterministik): memverifikasi kelengkapan 4/4 *Closure Gates*, mengirim webhook audit, dan menerbitkan segel **SHA-256**.
3. **Multi-Tenant & Supabase (`backend/supabase_db.py`, `supabase/migrations/`)**
   - Isolasi workspace per `company_id` dengan Row Level Security (RLS), store in-memory terisolasi per tenant (`ContextVar`), ID `payment_runs` & `incidents` unik per perusahaan, serta verifikasi JWT + RBAC di sisi server.
4. **Frontend (`index.html` & `Jeli.html`)**
   - *Landing page* interaktif (`index.html`) → aplikasi utama (`Jeli.html`) dengan graf entitas SVG, ruang debat 4 agen, drag-and-drop CSV, CRUD kontrak payung, manajemen peran/anggota, dan sinkronisasi live Supabase.

---

## Cara Menjalankan Lokal

### 1. Prasyarat
- Python 3.11+
- Akun Supabase (opsional untuk mode offline/fallback lokal)
- API key Gemini (Google AI Studio) dan/atau Groq (jika kosong, agen otomatis berjalan pada mode *deterministic fallback* untuk pengujian lokal)

### 2. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 3. Konfigurasi Environment
Salin `.env.example` menjadi `.env` lalu isi nilai yang diperlukan:
```bash
cp .env.example .env
```
Variabel penting:
- `GEMINI_API_KEY` (atau per sub-agen: `INVESTIGATOR_API_KEY`, `RESOLVER_API_KEY`, `VERIFIER_API_KEY`)
- `GROQ_API_KEY` / `CHALLENGER_API_KEY`
- `SUPABASE_URL`, `SUPABASE_KEY` (dan opsional `SUPABASE_SERVICE_ROLE_KEY`)
- `CORS_ALLOW_ORIGINS` (default: `http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000`)
- `JELI_ENFORCE_AUTH` (`1` untuk mewajibkan header `Authorization: Bearer <jwt>` pada seluruh endpoint mutasi)

### 4. Migrasi Database Supabase
Buka **Supabase Dashboard → SQL Editor** dan jalankan secara berurutan:
1. [`supabase/migrations/20261228_initial_schema.sql`](supabase/migrations/20261228_initial_schema.sql) — membuat seluruh tabel awal, seed workspace demo `COMP-NLD-01`, dan mengaktifkan RLS.
2. [`supabase/migrations/20261229_multi_tenant_companies.sql`](supabase/migrations/20261229_multi_tenant_companies.sql) — mengaktifkan multi-tenant (`Buat Perusahaan Baru` / `Gabung Perusahaan`), trigger pendaftaran otomatis, serta seluruh policy RLS terisolasi per perusahaan.

### 5. Jalankan Server
```bash
uvicorn backend.api:app --reload --port 8000
```
Buka browser di `http://localhost:8000` (landing page `index.html`) atau langsung ke `http://localhost:8000/Jeli.html`.

---

## Daftar Endpoint API Utama

| Method | Endpoint | Keterangan |
| :--- | :--- | :--- |
| `GET` | `/` | Menyajikan *landing page* `index.html` |
| `GET` | `/Jeli.html` | Menyajikan aplikasi utama `Jeli.html` |
| `GET` | `/api/health` | Status server, model AI, dan konektivitas Supabase |
| `GET` | `/api/incidents?company_id=...` | Daftar klaster insiden aktif untuk tenant tertentu |
| `POST` | `/api/batches/upload` | Upload & screening batch `.csv` (`multipart/form-data`) |
| `POST` | `/api/batches/screen` | Evaluasi ulang batch invoice dalam JSON dengan kebijakan/kontrak terbaru |
| `POST` | `/api/incidents/{id}/investigate` | Jalankan pipeline 3 agen (Investigator → Challenger → Resolver) |
| `POST` | `/api/incidents/{id}/challenge` | Jalankan Challenger Agent secara mandiri |
| `POST` | `/api/incidents/{id}/close` | Jalankan Verification Agent (4/4 Closure Gates + SHA-256 Seal) |
| `POST` | `/api/supabase/sync?company_id=...` | Sinkronisasi kebijakan & kontrak Supabase ke store backend |

---

## Menjalankan Pengujian

```bash
python -m unittest discover -s tests -v
```

---

## Deployment

### Docker
```bash
docker build -t jeli-app .
docker run -p 8000:8000 --env-file .env jeli-app
```

### Render
Repositori sudah menyertakan [`render.yaml`](render.yaml) untuk deployment 1-klik sebagai Web Service Python. Pastikan seluruh variabel rahasia (`GEMINI_API_KEY` / per-agent keys, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `CORS_ALLOW_ORIGINS`) diisi di Environment Render.
