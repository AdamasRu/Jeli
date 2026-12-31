-- Migrasi Multi-Tenant Perusahaan untuk Jeli (Idempotent)
-- Jalankan 1x di Supabase Dashboard > SQL Editor (project Jeli-app)
-- Tujuan:
--   1. Mengizinkan pendaftaran perusahaan baru dengan company_id unik,
--      kebijakan default, dan 5 peran sistem sendiri (pendaftar otomatis COMP_ADMIN).
--   2. Mengizinkan anggota baru bergabung ke perusahaan yang ada via kode company_id.
--   3. Mempertahankan penuh workspace demo PT Nusantara Logistik & Distribusi (COMP-NLD-01).
--   4. Mengisolasi RLS seluruh tabel per company_id pengguna (tanpa hardcode COMP-NLD-01).

BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Kolom company_id pada contracts & composite PK/UNIQUE untuk company_roles
-- ---------------------------------------------------------------------------
ALTER TABLE public.contracts
  ADD COLUMN IF NOT EXISTS company_id text NOT NULL DEFAULT 'COMP-NLD-01'
  REFERENCES public.company_policies(company_id) ON DELETE CASCADE;

-- Kolom JSON snapshot agar workspace non-demo dapat memuat ulang batch & klaster setelah refresh
ALTER TABLE public.payment_runs
  ADD COLUMN IF NOT EXISTS raw_invoices_json jsonb;

ALTER TABLE public.incidents
  ADD COLUMN IF NOT EXISTS cluster_json jsonb;

UPDATE public.contracts
SET company_id = 'COMP-NLD-01'
WHERE company_id IS NULL;

-- Pastikan setiap company_id pada company_roles & profiles valid di company_policies
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.profiles'::regclass
      AND conname = 'profiles_role_code_fkey'
  ) THEN
    ALTER TABLE public.profiles DROP CONSTRAINT profiles_role_code_fkey;
  END IF;

  IF EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.company_roles'::regclass
      AND conname = 'company_roles_role_name_key'
  ) THEN
    ALTER TABLE public.company_roles DROP CONSTRAINT company_roles_role_name_key;
  END IF;

  IF EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.company_roles'::regclass
      AND conname = 'company_roles_pkey'
      AND pg_get_constraintdef(oid) = 'PRIMARY KEY (role_code)'
  ) THEN
    ALTER TABLE public.company_roles DROP CONSTRAINT company_roles_pkey;
  END IF;
END $$;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.company_roles'::regclass
      AND conname = 'company_roles_pkey'
  ) THEN
    ALTER TABLE public.company_roles
      ADD CONSTRAINT company_roles_pkey PRIMARY KEY (company_id, role_code);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.company_roles'::regclass
      AND conname = 'company_roles_company_role_name_key'
  ) THEN
    ALTER TABLE public.company_roles
      ADD CONSTRAINT company_roles_company_role_name_key UNIQUE (company_id, role_name);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.company_roles'::regclass
      AND conname = 'company_roles_company_id_fkey'
  ) THEN
    ALTER TABLE public.company_roles
      ADD CONSTRAINT company_roles_company_id_fkey
      FOREIGN KEY (company_id) REFERENCES public.company_policies(company_id) ON DELETE CASCADE;
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.profiles'::regclass
      AND conname = 'profiles_company_id_fkey'
  ) THEN
    ALTER TABLE public.profiles
      ADD CONSTRAINT profiles_company_id_fkey
      FOREIGN KEY (company_id) REFERENCES public.company_policies(company_id) ON DELETE CASCADE;
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.profiles'::regclass
      AND conname = 'profiles_company_role_fkey'
  ) THEN
    ALTER TABLE public.profiles
      ADD CONSTRAINT profiles_company_role_fkey
      FOREIGN KEY (company_id, role_code)
      REFERENCES public.company_roles(company_id, role_code)
      ON UPDATE CASCADE;
  END IF;
END $$;

-- Indeks untuk query tenant-scoped & join RLS
CREATE INDEX IF NOT EXISTS idx_profiles_company_id ON public.profiles(company_id);
CREATE INDEX IF NOT EXISTS idx_company_roles_company_id ON public.company_roles(company_id);
CREATE INDEX IF NOT EXISTS idx_payment_runs_company_id ON public.payment_runs(company_id);
CREATE INDEX IF NOT EXISTS idx_contracts_company_id ON public.contracts(company_id);
CREATE INDEX IF NOT EXISTS idx_incidents_payment_run_id ON public.incidents(payment_run_id);
CREATE INDEX IF NOT EXISTS idx_invoices_payment_run_id ON public.invoices(payment_run_id);

-- ---------------------------------------------------------------------------
-- 2. Fungsi helper & trigger signup di schema private (SECURITY DEFINER)
-- ---------------------------------------------------------------------------
CREATE SCHEMA IF NOT EXISTS private;

CREATE OR REPLACE FUNCTION private.current_user_company_id()
RETURNS text
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path TO ''
AS $function$
  SELECT p.company_id
  FROM public.profiles p
  WHERE p.id = (SELECT auth.uid());
$function$;

CREATE OR REPLACE FUNCTION private.current_user_role_code()
RETURNS text
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path TO ''
AS $function$
  SELECT p.role_code
  FROM public.profiles p
  WHERE p.id = (SELECT auth.uid());
$function$;

CREATE OR REPLACE FUNCTION private.user_has_perm(p_perm text)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path TO ''
AS $function$
  SELECT COALESCE((cr.perms ->> p_perm)::int = 1, false)
  FROM public.profiles p
  JOIN public.company_roles cr
    ON cr.company_id = p.company_id
   AND cr.role_code = p.role_code
  WHERE p.id = (SELECT auth.uid());
$function$;

CREATE OR REPLACE FUNCTION private.seed_default_company_roles(p_company_id text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path TO ''
AS $function$
BEGIN
  INSERT INTO public.company_roles (company_id, role_code, role_name, approval_limit, perms, is_system)
  VALUES
    (p_company_id, 'AP_STAFF',         'Staf AP',          0,         '{"upload":1,"escalate":1,"investigate":1,"approve":0,"close":0,"admin":0}'::jsonb, true),
    (p_company_id, 'FINANCE_DIRECTOR', 'Finance Director', 500000000, '{"upload":0,"escalate":1,"investigate":1,"approve":1,"close":1,"admin":0}'::jsonb, true),
    (p_company_id, 'COMP_ADMIN',       'Admin Perusahaan', 0,         '{"upload":1,"escalate":1,"investigate":1,"approve":1,"close":1,"admin":1}'::jsonb, true),
    (p_company_id, 'WAREHOUSE_STAFF',  'Staf Gudang',      0,         '{"upload":0,"escalate":1,"investigate":0,"approve":0,"close":0,"admin":0}'::jsonb, true),
    (p_company_id, 'INTERNAL_AUDITOR', 'Auditor Internal', 0,         '{"upload":0,"escalate":1,"investigate":1,"approve":0,"close":1,"admin":0}'::jsonb, true)
  ON CONFLICT (company_id, role_code) DO NOTHING;
END;
$function$;

CREATE OR REPLACE FUNCTION private.handle_new_user()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path TO ''
AS $function$
DECLARE
  v_name text;
  v_role text;
  v_full_name text;
  v_mode text;
  v_company_name text;
  v_company_id text;
  v_slug text;
  v_suffix text;
  v_exists boolean;
BEGIN
  -- 1. Pertahankan penugasan akun demo / preassigned_roles pada COMP-NLD-01
  SELECT pr.full_name, pr.role_code
    INTO v_name, v_role
    FROM private.preassigned_roles pr
   WHERE pr.email = lower(new.email);

  v_full_name := COALESCE(
    v_name,
    NULLIF(btrim(new.raw_user_meta_data ->> 'full_name'), ''),
    split_part(new.email, '@', 1)
  );

  IF v_role IS NOT NULL THEN
    PERFORM private.seed_default_company_roles('COMP-NLD-01');
    INSERT INTO public.profiles (id, full_name, email, company_id, role_code)
    VALUES (new.id, v_full_name, lower(new.email), 'COMP-NLD-01', v_role)
    ON CONFLICT (id) DO NOTHING;
    RETURN new;
  END IF;

  v_mode := lower(COALESCE(NULLIF(btrim(new.raw_user_meta_data ->> 'signup_mode'), ''), ''));

  -- 2. Buat perusahaan baru -> otomatis membuat company_policies + 5 peran + COMP_ADMIN
  IF v_mode = 'new_company' THEN
    v_company_name := NULLIF(btrim(new.raw_user_meta_data ->> 'company_name'), '');
    IF v_company_name IS NULL THEN
      RAISE EXCEPTION 'Nama perusahaan wajib diisi untuk membuat workspace baru.';
    END IF;

    v_slug := upper(regexp_replace(v_company_name, '[^a-zA-Z0-9]+', '', 'g'));
    v_slug := substr(COALESCE(NULLIF(v_slug, ''), 'ORG'), 1, 6);

    LOOP
      v_suffix := upper(substr(md5(random()::text || clock_timestamp()::text || new.id::text), 1, 4));
      v_company_id := 'COMP-' || v_slug || '-' || v_suffix;
      SELECT EXISTS(
        SELECT 1 FROM public.company_policies cp WHERE cp.company_id = v_company_id
      ) INTO v_exists;
      EXIT WHEN NOT v_exists;
    END LOOP;

    INSERT INTO public.company_policies (
      company_id, company_name, approval_limit, split_pct, cool_days, vel_min, new_supplier_days, shortfall_tolerance, updated_at
    ) VALUES (
      v_company_id, v_company_name, 50000000, 85, 14, 45, 30, 0, now()
    );

    PERFORM private.seed_default_company_roles(v_company_id);

    INSERT INTO public.profiles (id, full_name, email, company_id, role_code)
    VALUES (new.id, v_full_name, lower(new.email), v_company_id, 'COMP_ADMIN')
    ON CONFLICT (id) DO NOTHING;

    RETURN new;
  END IF;

  -- 3. Gabung perusahaan yang sudah terdaftar via kode company_id (selalu mulai sebagai AP_STAFF)
  IF v_mode = 'join_company' THEN
    v_company_id := upper(NULLIF(btrim(new.raw_user_meta_data ->> 'company_id'), ''));
    IF v_company_id IS NULL THEN
      RAISE EXCEPTION 'Kode perusahaan wajib diisi untuk bergabung.';
    END IF;

    SELECT EXISTS(
      SELECT 1 FROM public.company_policies cp WHERE cp.company_id = v_company_id
    ) INTO v_exists;

    IF NOT v_exists THEN
      RAISE EXCEPTION 'Kode perusahaan % tidak ditemukan. Periksa kembali kode workspace Anda.', v_company_id;
    END IF;

    PERFORM private.seed_default_company_roles(v_company_id);

    INSERT INTO public.profiles (id, full_name, email, company_id, role_code)
    VALUES (new.id, v_full_name, lower(new.email), v_company_id, 'AP_STAFF')
    ON CONFLICT (id) DO NOTHING;

    RETURN new;
  END IF;

  -- 4. Fallback kompatibilitas bila signup_mode tidak dikirim (masuk workspace demo sebagai AP_STAFF)
  PERFORM private.seed_default_company_roles('COMP-NLD-01');
  INSERT INTO public.profiles (id, full_name, email, company_id, role_code)
  VALUES (new.id, v_full_name, lower(new.email), 'COMP-NLD-01', 'AP_STAFF')
  ON CONFLICT (id) DO NOTHING;

  RETURN new;
END;
$function$;

-- Pastikan trigger on_auth_user_created terpasang
DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
CREATE TRIGGER on_auth_user_created
  AFTER INSERT ON auth.users
  FOR EACH ROW EXECUTE FUNCTION private.handle_new_user();

-- ---------------------------------------------------------------------------
-- 3. RLS Policy Tenant-Scoped (TO authenticated, tanpa hardcode COMP-NLD-01)
-- ---------------------------------------------------------------------------

-- company_policies
DROP POLICY IF EXISTS "Authenticated members can read company policy" ON public.company_policies;
DROP POLICY IF EXISTS "Admins can update company policy" ON public.company_policies;

CREATE POLICY "Authenticated members can read company policy"
  ON public.company_policies FOR SELECT
  TO authenticated
  USING (company_id = private.current_user_company_id());

CREATE POLICY "Admins can update company policy"
  ON public.company_policies FOR UPDATE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND private.user_has_perm('admin'))
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

-- company_roles
DROP POLICY IF EXISTS "Authenticated members can read roles" ON public.company_roles;
DROP POLICY IF EXISTS "Admins can insert custom roles" ON public.company_roles;
DROP POLICY IF EXISTS "Admins can update roles" ON public.company_roles;
DROP POLICY IF EXISTS "Admins can delete non-system roles" ON public.company_roles;

CREATE POLICY "Authenticated members can read roles"
  ON public.company_roles FOR SELECT
  TO authenticated
  USING (company_id = private.current_user_company_id());

CREATE POLICY "Admins can insert custom roles"
  ON public.company_roles FOR INSERT
  TO authenticated
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

CREATE POLICY "Admins can update roles"
  ON public.company_roles FOR UPDATE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND private.user_has_perm('admin'))
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

CREATE POLICY "Admins can delete non-system roles"
  ON public.company_roles FOR DELETE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND is_system = false AND private.user_has_perm('admin'));

-- profiles
DROP POLICY IF EXISTS "Authenticated members can view company profiles" ON public.profiles;
DROP POLICY IF EXISTS "Admins can update member roles" ON public.profiles;
DROP POLICY IF EXISTS "Users can update own full_name" ON public.profiles;

CREATE POLICY "Authenticated members can view company profiles"
  ON public.profiles FOR SELECT
  TO authenticated
  USING (company_id = private.current_user_company_id());

CREATE POLICY "Admins can update member roles"
  ON public.profiles FOR UPDATE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND private.user_has_perm('admin'))
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

-- Pengguna biasa hanya boleh mengubah full_name miliknya, bukan company_id / role_code
CREATE POLICY "Users can update own full_name"
  ON public.profiles FOR UPDATE
  TO authenticated
  USING (id = (SELECT auth.uid()))
  WITH CHECK (
    id = (SELECT auth.uid())
    AND company_id = private.current_user_company_id()
    AND role_code = private.current_user_role_code()
  );

-- contracts
DROP POLICY IF EXISTS "Authenticated members can read contracts" ON public.contracts;
DROP POLICY IF EXISTS "Admins can update contracts" ON public.contracts;
DROP POLICY IF EXISTS "Admins can insert contracts" ON public.contracts;
DROP POLICY IF EXISTS "Admins can delete contracts" ON public.contracts;

CREATE POLICY "Authenticated members can read contracts"
  ON public.contracts FOR SELECT
  TO authenticated
  USING (company_id = private.current_user_company_id());

CREATE POLICY "Admins can insert contracts"
  ON public.contracts FOR INSERT
  TO authenticated
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

CREATE POLICY "Admins can update contracts"
  ON public.contracts FOR UPDATE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND private.user_has_perm('admin'))
  WITH CHECK (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

CREATE POLICY "Admins can delete contracts"
  ON public.contracts FOR DELETE
  TO authenticated
  USING (company_id = private.current_user_company_id() AND private.user_has_perm('admin'));

-- payment_runs
DROP POLICY IF EXISTS "Authenticated members can read payment runs" ON public.payment_runs;
DROP POLICY IF EXISTS "Authenticated workspace can insert payment runs" ON public.payment_runs;
DROP POLICY IF EXISTS "Authenticated workspace can update payment runs" ON public.payment_runs;

CREATE POLICY "Authenticated members can read payment runs"
  ON public.payment_runs FOR SELECT
  TO authenticated
  USING (company_id = private.current_user_company_id());

CREATE POLICY "Authenticated workspace can insert payment runs"
  ON public.payment_runs FOR INSERT
  TO authenticated
  WITH CHECK (company_id = private.current_user_company_id());

CREATE POLICY "Authenticated workspace can update payment runs"
  ON public.payment_runs FOR UPDATE
  TO authenticated
  USING (company_id = private.current_user_company_id())
  WITH CHECK (company_id = private.current_user_company_id());

-- incidents (dibatasi melalui payment_runs.company_id)
DROP POLICY IF EXISTS "Authenticated members can read incidents" ON public.incidents;
DROP POLICY IF EXISTS "Authenticated workspace can insert incidents" ON public.incidents;
DROP POLICY IF EXISTS "Authenticated workspace can update incidents" ON public.incidents;

CREATE POLICY "Authenticated members can read incidents"
  ON public.incidents FOR SELECT
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = incidents.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can insert incidents"
  ON public.incidents FOR INSERT
  TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = incidents.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can update incidents"
  ON public.incidents FOR UPDATE
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = incidents.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = incidents.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

-- invoices (dibatasi melalui payment_runs.company_id)
DROP POLICY IF EXISTS "Authenticated members can read invoices" ON public.invoices;
DROP POLICY IF EXISTS "Authenticated workspace can insert invoices" ON public.invoices;
DROP POLICY IF EXISTS "Authenticated workspace can update invoices" ON public.invoices;

CREATE POLICY "Authenticated members can read invoices"
  ON public.invoices FOR SELECT
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = invoices.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can insert invoices"
  ON public.invoices FOR INSERT
  TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = invoices.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can update invoices"
  ON public.invoices FOR UPDATE
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = invoices.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.payment_runs pr
      WHERE pr.id = invoices.payment_run_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

-- agent_traces (dibatasi melalui incidents -> payment_runs.company_id)
DROP POLICY IF EXISTS "Authenticated members can read agent traces" ON public.agent_traces;
DROP POLICY IF EXISTS "Authenticated workspace can insert traces" ON public.agent_traces;
DROP POLICY IF EXISTS "Authenticated workspace can reset traces" ON public.agent_traces;

CREATE POLICY "Authenticated members can read agent traces"
  ON public.agent_traces FOR SELECT
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = agent_traces.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can insert traces"
  ON public.agent_traces FOR INSERT
  TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = agent_traces.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can reset traces"
  ON public.agent_traces FOR DELETE
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = agent_traces.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

-- actions_audit_log (dibatasi melalui incidents -> payment_runs.company_id)
DROP POLICY IF EXISTS "Authenticated members can read audit logs" ON public.actions_audit_log;
DROP POLICY IF EXISTS "Authenticated members can append own audit log" ON public.actions_audit_log;
DROP POLICY IF EXISTS "Authenticated workspace can reset audit logs" ON public.actions_audit_log;

CREATE POLICY "Authenticated members can read audit logs"
  ON public.actions_audit_log FOR SELECT
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = actions_audit_log.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated members can append own audit log"
  ON public.actions_audit_log FOR INSERT
  TO authenticated
  WITH CHECK (
    (actor_user_id IS NULL OR actor_user_id = (SELECT auth.uid()))
    AND EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = actions_audit_log.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

CREATE POLICY "Authenticated workspace can reset audit logs"
  ON public.actions_audit_log FOR DELETE
  TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM public.incidents i
      JOIN public.payment_runs pr ON pr.id = i.payment_run_id
      WHERE i.id = actions_audit_log.incident_id
        AND pr.company_id = private.current_user_company_id()
    )
  );

COMMIT;
