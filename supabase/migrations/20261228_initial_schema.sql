-- Skema Awal Database Jeli (Idempotent)
-- Jalankan migrasi ini TERLEBIH DAHULU di Supabase Dashboard > SQL Editor
-- sebelum menjalankan `20261229_multi_tenant_companies.sql`.

BEGIN;

CREATE SCHEMA IF NOT EXISTS private;

-- 1. Kebijakan perusahaan (tenant root)
CREATE TABLE IF NOT EXISTS public.company_policies (
  company_id text PRIMARY KEY,
  company_name text NOT NULL,
  approval_limit bigint NOT NULL DEFAULT 50000000,
  split_pct numeric NOT NULL DEFAULT 85,
  cool_days integer NOT NULL DEFAULT 14,
  vel_min integer NOT NULL DEFAULT 45,
  new_supplier_days integer NOT NULL DEFAULT 30,
  shortfall_tolerance bigint NOT NULL DEFAULT 0,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- 2. Daftar peran & matriks izin RBAC per perusahaan
CREATE TABLE IF NOT EXISTS public.company_roles (
  company_id text NOT NULL REFERENCES public.company_policies(company_id) ON DELETE CASCADE,
  role_code text NOT NULL,
  role_name text NOT NULL,
  approval_limit bigint NOT NULL DEFAULT 0,
  perms jsonb NOT NULL DEFAULT '{"upload":0,"escalate":0,"investigate":0,"approve":0,"close":0,"admin":0}'::jsonb,
  is_system boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (company_id, role_code),
  UNIQUE (company_id, role_name)
);

-- 3. Profil pengguna Supabase Auth terhubung ke perusahaan & peran
CREATE TABLE IF NOT EXISTS public.profiles (
  id uuid PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  full_name text NOT NULL,
  email text NOT NULL UNIQUE,
  company_id text NOT NULL REFERENCES public.company_policies(company_id) ON DELETE CASCADE,
  role_code text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (company_id, role_code)
    REFERENCES public.company_roles(company_id, role_code)
    ON UPDATE CASCADE
);

-- 4. Pemasok (opsional / relasi untuk data demo)
CREATE TABLE IF NOT EXISTS public.suppliers (
  id text PRIMARY KEY,
  company_id text NOT NULL DEFAULT 'COMP-NLD-01' REFERENCES public.company_policies(company_id) ON DELETE CASCADE,
  name text NOT NULL,
  official_domain text,
  phone text,
  registered_days integer NOT NULL DEFAULT 365,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- 5. Kontrak payung (Framework Agreements) untuk mencegah false positive
CREATE TABLE IF NOT EXISTS public.contracts (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  company_id text NOT NULL DEFAULT 'COMP-NLD-01' REFERENCES public.company_policies(company_id) ON DELETE CASCADE,
  contract_code text NOT NULL,
  vendor_name text NOT NULL,
  status text NOT NULL DEFAULT 'ACTIVE',
  valid_until text NOT NULL DEFAULT '2026-12-31',
  description text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (company_id, contract_code)
);

-- 6. Batch Payment Run
CREATE TABLE IF NOT EXISTS public.payment_runs (
  id text PRIMARY KEY,
  company_id text NOT NULL REFERENCES public.company_policies(company_id) ON DELETE CASCADE,
  total_invoices integer NOT NULL DEFAULT 0,
  total_amount bigint NOT NULL DEFAULT 0,
  raw_invoices_json jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- 7. Klaster Insiden Berisiko
CREATE TABLE IF NOT EXISTS public.incidents (
  id text PRIMARY KEY,
  payment_run_id text NOT NULL REFERENCES public.payment_runs(id) ON DELETE CASCADE,
  status text NOT NULL DEFAULT 'OPEN',
  gates_json jsonb NOT NULL DEFAULT '{"hold":false,"call":false,"gr":false,"terima":false}'::jsonb,
  closure_hash_sha256 text,
  token_cost_idr integer NOT NULL DEFAULT 0,
  cluster_json jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- 8. Baris Invoice dalam Payment Run
CREATE TABLE IF NOT EXISTS public.invoices (
  id text PRIMARY KEY,
  payment_run_id text NOT NULL REFERENCES public.payment_runs(id) ON DELETE CASCADE,
  supplier_id text REFERENCES public.suppliers(id) ON DELETE SET NULL,
  invoice_number text NOT NULL,
  amount bigint NOT NULL DEFAULT 0,
  bank_account_target text NOT NULL DEFAULT 'BCA ****0000',
  status text NOT NULL DEFAULT 'PENDING',
  ui_category text NOT NULL DEFAULT 'ok',
  approved_by text,
  approved_at timestamptz DEFAULT now(),
  incident_id text REFERENCES public.incidents(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- 9. Jejak langkah 4 Sub-Agen AI
CREATE TABLE IF NOT EXISTS public.agent_traces (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  incident_id text NOT NULL REFERENCES public.incidents(id) ON DELETE CASCADE,
  agent_name text NOT NULL,
  model_name text NOT NULL DEFAULT 'deterministic-engine',
  step_type text NOT NULL DEFAULT 'OUTPUT',
  tool_name text,
  summary text NOT NULL,
  payload_json jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- 10. Buku Audit Terpusat (Aksi Sistem, AI, & Manusia)
CREATE TABLE IF NOT EXISTS public.actions_audit_log (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  incident_id text NOT NULL REFERENCES public.incidents(id) ON DELETE CASCADE,
  action_code text NOT NULL,
  action_label text NOT NULL,
  status text NOT NULL DEFAULT 'COMPLETED',
  actor_user_id uuid REFERENCES auth.users(id) ON DELETE SET NULL,
  actor_role text NOT NULL DEFAULT 'SYSTEM',
  notes text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);

-- 11. Daftar preassigned role untuk akun demo bawaan (di schema private)
CREATE TABLE IF NOT EXISTS private.preassigned_roles (
  email text PRIMARY KEY,
  full_name text NOT NULL,
  role_code text NOT NULL
);

INSERT INTO private.preassigned_roles (email, full_name, role_code)
VALUES
  ('ap@nusantaralogistik.co.id', 'Rina Kartika', 'AP_STAFF'),
  ('director@nusantaralogistik.co.id', 'Hendra Wijaya', 'FINANCE_DIRECTOR'),
  ('warehouse@nusantaralogistik.co.id', 'Dedi Pratama', 'WAREHOUSE_STAFF'),
  ('audit@nusantaralogistik.co.id', 'Sari Kusuma', 'INTERNAL_AUDITOR'),
  ('admin@nusantaralogistik.co.id', 'Admin Nusantara', 'COMP_ADMIN')
ON CONFLICT (email) DO NOTHING;

-- Seed default workspace demo (PT Nusantara Logistik & Distribusi)
INSERT INTO public.company_policies (
  company_id, company_name, approval_limit, split_pct, cool_days, vel_min, new_supplier_days, shortfall_tolerance
) VALUES (
  'COMP-NLD-01', 'PT Nusantara Logistik & Distribusi', 50000000, 85, 14, 45, 30, 0
)
ON CONFLICT (company_id) DO NOTHING;

INSERT INTO public.contracts (company_id, contract_code, vendor_name, status, valid_until, description)
VALUES (
  'COMP-NLD-01',
  'KPR-2026-09',
  'PT Mitra Kemasan Sejahtera',
  'ACTIVE',
  '2026-12-31',
  'Kontrak Payung Pengiriman Kemasan Karton Mingguan'
)
ON CONFLICT (company_id, contract_code) DO NOTHING;

INSERT INTO public.payment_runs (id, company_id, total_invoices, total_amount)
VALUES ('PR-2026-W52', 'COMP-NLD-01', 12, 463900000)
ON CONFLICT (id) DO NOTHING;

INSERT INTO public.incidents (id, payment_run_id, status)
VALUES ('INC-2026-01', 'PR-2026-W52', 'OPEN')
ON CONFLICT (id) DO NOTHING;

-- Aktifkan RLS pada seluruh tabel publik
ALTER TABLE public.company_policies ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.company_roles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.suppliers ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.contracts ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.payment_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.incidents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.invoices ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.agent_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.actions_audit_log ENABLE ROW LEVEL SECURITY;

COMMIT;
