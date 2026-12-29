"""Agen 3 — Resolver / Resolution Agent (PIC: Rifqi).

Membaca hasil temuan Investigator Agent dan uji tandingan Challenger Agent,
mengambil angka eksposur pasti dari kode (`calculate_exposure`), lalu menyusun
usulan tindakan standar dari katalog tetap (`FIXED_ACTION_CATALOGUE`).

Invarian keamanan:
- `ai_fund_access` selalu `0` (AI tidak punya akses mencairkan/transfer dana).
- `status` selalu `"WAITING_HUMAN_APPROVAL"` (berhenti di gerbang manusia).
- Nominal `exposure_total`, `gr_total`, dan `shortfall_total` selalu berasal dari
  tool deterministik, bukan hitungan LLM.

Tool yang diikat (`RESOLVER_TOOLS`):
- `calculate_exposure(incident_id)`
- `get_action_catalogue()`

Environment variable yang didukung:
- `GEMINI_API_KEY` — API key Google AI Studio
- `RESOLVER_MODEL` — default `gemini-3.5-flash-lite`
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.agents._gemini_helper import (
    call_gemini_with_key_failover,
    extract_json_object,
    resolve_gemini_api_keys,
)
from backend.rules import format_rp
from backend.schemas import (
    IncidentContext,
    RecommendedAction,
    ResolverInput,
    ResolverOutput,
    TraceItem,
)
from backend.tools import (
    FIXED_ACTION_CATALOGUE,
    calculate_exposure,
    get_action_catalogue,
    get_store,
    make_trace,
)

AGENT_NAME = "Resolver Agent"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "fallback-rule-engine"

_CATALOGUE_BY_ID: Dict[str, RecommendedAction] = {
    a.action_id: a for a in FIXED_ACTION_CATALOGUE
}
_VALID_PRIORITIES = ("HIGH", "MEDIUM", "LOW")

_SYSTEM_PROMPT = """Kamu adalah Resolver Agent (Agen Penyelesaian) dalam sistem audit pra-pembayaran Jeli.
Tugasmu adalah menimbang hasil Investigator Agent dan Challenger Agent, lalu mengusulkan tindakan standar HANYA dari katalog tindakan tetap.

Prinsip kerja wajib:
1. SELALU panggil tool `calculate_exposure(incident_id)` dan `get_action_catalogue()` terlebih dahulu.
2. Kamu TIDAK punya akses mencairkan atau mentransfer dana (`ai_fund_access = 0`). Seluruh tindakan hanya usulan yang wajib disetujui manusia (`WAITING_HUMAN_APPROVAL`).
3. Hanya boleh memilih `action_id` yang ada di katalog tetap:
   - `HOLD_CLUSTER`
   - `CALLBACK_LEGACY_PHONE`
   - `RECHECK_GOODS_RECEIPT`
   - `RECORD_AUDIT_LOG`
4. Jangan menghitung ulang nominal rupiah — gunakan angka persis dari `calculate_exposure`.
5. Jika Challenger menyatakan `LEGITIMATE_CONTRACT` tanpa selisih GR dan tanpa prompt injection, cukup usulkan `RECORD_AUDIT_LOG` untuk pencatatan audit tanpa memblokir pembayaran.

Setelah memanggil tool, kembalikan SATU objek JSON valid (tanpa teks tambahan di luar JSON) dengan skema persis:
{
  "selected_actions": [
    {
      "action_id": "HOLD_CLUSTER",
      "priority": "HIGH" | "MEDIUM" | "LOW",
      "rationale": "alasan singkat berbasis bukti kasus"
    }
  ],
  "summary": "ringkasan rekomendasi tindakan bahasa Indonesia yang jelas untuk approver manusia"
}
"""

_TOOL_REGISTRY = {
    "calculate_exposure": calculate_exposure,
    "get_action_catalogue": get_action_catalogue,
}


def _sync_incident_to_store(incident: IncidentContext) -> None:
    """Pastikan `JeliDataStore` memiliki state insiden terbaru sebelum tool dijalankan."""
    store = get_store()
    store.incidents[incident.incident_id] = incident.model_copy(deep=True)


def _resolve_config(model_override: Optional[str] = None) -> Tuple[str, str]:
    keys = resolve_gemini_api_keys("RESOLVER_API_KEY")
    api_key = keys[0] if keys else ""
    model = (
        (model_override or "").strip()
        or os.getenv("RESOLVER_MODEL", DEFAULT_MODEL).strip()
        or DEFAULT_MODEL
    )
    return api_key, model


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Ambil objek JSON pertama dari respons teks LLM secara toleran."""
    return extract_json_object(text, agent_label="LLM Resolver")


def _summarize_tool_result(name: str, result: Dict[str, Any]) -> str:
    if name == "calculate_exposure":
        return (
            f"exposure={format_rp(int(result.get('exposure_total', 0)))}, "
            f"shortfall={format_rp(int(result.get('shortfall_total', 0)))}, "
            f"ai_fund_access=0"
        )
    if name == "get_action_catalogue":
        return f"catalogue_size={len(result.get('actions', []))}, ai_fund_access=0"
    return "ok"


def _execute_tool_call(
    name: str,
    args: Dict[str, Any],
    model_name: str,
    traces: List[TraceItem],
) -> Dict[str, Any]:
    """Jalankan satu tool Resolver yang diizinkan dan catat ke `traces`."""
    fn = _TOOL_REGISTRY.get(name)
    if fn is None:
        err = {"error": f"Tool '{name}' tidak diizinkan untuk {AGENT_NAME}."}
        traces.append(
            make_trace(
                agent=AGENT_NAME,
                model=model_name,
                action_type="TOOL_CALL",
                tool_name=name,
                tool_args=args,
                tool_result_summary=err["error"],
                message=f"Tool call ditolak: {name} tidak terdaftar pada RESOLVER_TOOLS.",
            )
        )
        return err

    result = fn(**args)
    summary = _summarize_tool_result(name, result)
    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=model_name,
            action_type="TOOL_CALL",
            tool_name=name,
            tool_args=args,
            tool_result_summary=summary,
            message=f"TOOL_CALL {name}({json.dumps(args, ensure_ascii=False)}) → {summary}",
        )
    )
    return result


def _is_clean_legitimate_contract(input_data: ResolverInput, shortfall: int) -> bool:
    return (
        input_data.challenger_output.verdict == "LEGITIMATE_CONTRACT"
        and shortfall == 0
        and not input_data.investigator_output.prompt_injection_detected
    )


def _select_default_actions(
    input_data: ResolverInput,
    exposure: int,
    shortfall: int,
) -> List[RecommendedAction]:
    """Pilih daftar tindakan deterministik dari katalog tetap berdasarkan verdict Challenger & temuan."""
    inc = input_data.incident
    inv_out = input_data.investigator_output
    ch_out = input_data.challenger_output

    if _is_clean_legitimate_contract(input_data, shortfall):
        base = _CATALOGUE_BY_ID["RECORD_AUDIT_LOG"]
        return [
            base.model_copy(
                update={
                    "priority": "LOW",
                    "rationale": (
                        f"Challenger memverifikasi kontrak payung aktif ({ch_out.matched_contract_id or 'aktif'}) "
                        "tanpa selisih GR maupun indikasi prompt injection; cukup catat di buku audit tanpa menahan pembayaran."
                    ),
                }
            )
        ]

    selected: List[RecommendedAction] = []

    # Selalu tahan klaster jika bukan kontrak bersih
    hold = _CATALOGUE_BY_ID["HOLD_CLUSTER"]
    selected.append(
        hold.model_copy(
            update={
                "priority": "HIGH",
                "rationale": (
                    f"Nilai berisiko {format_rp(exposure)} wajib ditahan (status HELD) "
                    f"sambil menunggu verifikasi manusia (verdict Challenger: {ch_out.verdict})."
                ),
            }
        )
    )

    needs_callback = (
        ch_out.verdict == "EXCEPTION_CONFIRMED"
        or "BANK_CHANGE_COOLING_OFF" in inv_out.failed_rules
        or inc.look_alike is not None
        or inc.shared_phone is not None
        or inv_out.prompt_injection_detected
    )
    if needs_callback:
        cb = _CATALOGUE_BY_ID["CALLBACK_LEGACY_PHONE"]
        selected.append(
            cb.model_copy(
                update={
                    "priority": "HIGH",
                    "rationale": (
                        "Konfirmasi langsung ke nomor telepon lama pemasok untuk memvalidasi "
                        "perubahan rekening & menangkal rekayasa sosial / domain mirip."
                    ),
                }
            )
        )

    needs_gr_check = (
        ch_out.verdict == "EXCEPTION_CONFIRMED"
        or shortfall > 0
        or "THREE_WAY_MATCH" in inv_out.failed_rules
    )
    if needs_gr_check:
        gr = _CATALOGUE_BY_ID["RECHECK_GOODS_RECEIPT"]
        selected.append(
            gr.model_copy(
                update={
                    "priority": "HIGH" if shortfall > 0 else "MEDIUM",
                    "rationale": (
                        f"Verifikasi fisik barang di gudang karena selisih Goods Receipt sebesar {format_rp(shortfall)}."
                        if shortfall > 0
                        else "Pastikan kesesuaian dokumen Goods Receipt sebelum pelepasan pembayaran."
                    ),
                }
            )
        )

    audit = _CATALOGUE_BY_ID["RECORD_AUDIT_LOG"]
    selected.append(
        audit.model_copy(
            update={
                "priority": "MEDIUM",
                "rationale": (
                    "Wajib tercatat di buku audit internal sebelum Agen Verifikasi mengunci kasus dengan segel SHA-256."
                ),
            }
        )
    )
    return selected


def _sanitize_llm_actions(
    raw_actions: Any,
    input_data: ResolverInput,
    exposure: int,
    shortfall: int,
) -> List[RecommendedAction]:
    """Filter pilihan LLM agar HANYA memakai action_id sah dari FIXED_ACTION_CATALOGUE."""
    fallback = _select_default_actions(input_data, exposure, shortfall)
    if not isinstance(raw_actions, list):
        return fallback

    sanitized: List[RecommendedAction] = []
    seen_ids: set[str] = set()
    for item in raw_actions:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("action_id", "")).strip().upper()
        base = _CATALOGUE_BY_ID.get(aid)
        if base is None or aid in seen_ids:
            continue
        seen_ids.add(aid)
        prio = str(item.get("priority", base.priority)).upper()
        if prio not in _VALID_PRIORITIES:
            prio = base.priority
        rationale = str(item.get("rationale", "")).strip() or base.rationale
        sanitized.append(
            base.model_copy(update={"priority": prio, "rationale": rationale})
        )

    if not sanitized:
        return fallback

    if _is_clean_legitimate_contract(input_data, shortfall):
        return [
            _CATALOGUE_BY_ID["RECORD_AUDIT_LOG"].model_copy(
                update={
                    "priority": "LOW",
                    "rationale": sanitized[0].rationale,
                }
            )
        ]

    # Untuk pengecualian/review, pastikan HOLD_CLUSTER & RECORD_AUDIT_LOG selalu ada
    if "HOLD_CLUSTER" not in seen_ids:
        sanitized.insert(0, _CATALOGUE_BY_ID["HOLD_CLUSTER"].model_copy(update={"priority": "HIGH"}))
    if "RECORD_AUDIT_LOG" not in seen_ids:
        sanitized.append(_CATALOGUE_BY_ID["RECORD_AUDIT_LOG"].model_copy(update={"priority": "MEDIUM"}))
    return sanitized


def _run_deterministic_fallback(
    input_data: ResolverInput,
    traces: List[TraceItem],
    reason: Optional[str] = None,
) -> ResolverOutput:
    """Fallback lokal deterministik yang tetap mengeksekusi kedua tool nyata."""
    inc_id = input_data.incident.incident_id
    ch_out = input_data.challenger_output

    if reason:
        traces.append(
            make_trace(
                agent=AGENT_NAME,
                model=FALLBACK_MODEL,
                action_type="PLAN",
                message=(
                    f"Mode fallback lokal aktif ({reason}). "
                    f"Menghitung eksposur & memilih tindakan standar untuk {inc_id}."
                ),
            )
        )
    else:
        traces.append(
            make_trace(
                agent=AGENT_NAME,
                model=FALLBACK_MODEL,
                action_type="PLAN",
                message=(
                    f"Menimbang hasil Investigator & Challenger ({ch_out.verdict}) "
                    f"untuk menyusun rekomendasi tindakan {inc_id}."
                ),
            )
        )

    exp_res = _execute_tool_call(
        "calculate_exposure", {"incident_id": inc_id}, FALLBACK_MODEL, traces
    )
    _execute_tool_call("get_action_catalogue", {}, FALLBACK_MODEL, traces)

    exposure = int(exp_res.get("exposure_total", 0))
    gr_total = int(exp_res.get("gr_total", 0))
    shortfall = int(exp_res.get("shortfall_total", 0))

    actions = _select_default_actions(input_data, exposure, shortfall)
    is_clean = _is_clean_legitimate_contract(input_data, shortfall)

    if is_clean:
        summary = (
            f"Klaster {inc_id} terverifikasi kontrak payung sah ({ch_out.matched_contract_id or 'aktif'}) "
            f"tanpa selisih GR. Direkomendasikan {len(actions)} tindakan pencatatan audit "
            f"(status: WAITING_HUMAN_APPROVAL, akses dana AI: Rp0)."
        )
    else:
        summary = (
            f"Nilai berisiko {format_rp(exposure)} (selisih GR {format_rp(shortfall)}). "
            f"Diusulkan {len(actions)} tindakan standar dari katalog tetap untuk persetujuan manusia "
            f"(status: WAITING_HUMAN_APPROVAL, akses dana AI: Rp0)."
        )

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=FALLBACK_MODEL,
            action_type="RESULT",
            message=summary,
        )
    )

    return ResolverOutput(
        incident_id=inc_id,
        exposure_total=exposure,
        gr_total=gr_total,
        shortfall_total=shortfall,
        ai_fund_access=0,
        recommended_actions=actions,
        status="WAITING_HUMAN_APPROVAL",
        summary=summary,
        traces=traces,
    )


def _build_gemini_tools(types_mod: Any) -> Any:
    """Bangun deklarasi tool untuk `google-genai` SDK."""
    declarations = [
        types_mod.FunctionDeclaration(
            name="calculate_exposure",
            description=(
                "Hitung total nilai berisiko (exposure), nilai Goods Receipt, dan selisih (shortfall) "
                "secara deterministik; akses dana AI selalu Rp0."
            ),
            parameters=types_mod.Schema(
                type=types_mod.Type.OBJECT,
                properties={
                    "incident_id": types_mod.Schema(
                        type=types_mod.Type.STRING,
                        description="ID klaster insiden, mis. INC-2026-01.",
                    )
                },
                required=["incident_id"],
            ),
        ),
        types_mod.FunctionDeclaration(
            name="get_action_catalogue",
            description=(
                "Ambil katalog tindakan standar yang boleh diusulkan Agen Penyelesaian "
                "kepada manusia (tidak dieksekusi otomatis oleh AI)."
            ),
            parameters=types_mod.Schema(
                type=types_mod.Type.OBJECT,
                properties={},
            ),
        ),
    ]
    return [types_mod.Tool(function_declarations=declarations)]


def _build_user_prompt(input_data: ResolverInput) -> str:
    payload = {
        "incident_id": input_data.incident.incident_id,
        "run_id": input_data.incident.run_id,
        "investigator_output": {
            "risk_level": input_data.investigator_output.risk_level,
            "failed_rules": input_data.investigator_output.failed_rules,
            "key_findings": input_data.investigator_output.key_findings,
            "prompt_injection_detected": input_data.investigator_output.prompt_injection_detected,
            "summary": input_data.investigator_output.summary,
        },
        "challenger_output": {
            "model_used": input_data.challenger_output.model_used,
            "contract_verified": input_data.challenger_output.contract_verified,
            "matched_contract_id": input_data.challenger_output.matched_contract_id,
            "verdict": input_data.challenger_output.verdict,
            "counter_arguments": input_data.challenger_output.counter_arguments,
            "legitimate_explanations": input_data.challenger_output.legitimate_explanations,
            "summary": input_data.challenger_output.summary,
        },
    }
    return (
        "Susun usulan tindakan standar berdasarkan hasil Investigator dan Challenger berikut. "
        "Panggil `calculate_exposure` dan `get_action_catalogue` sebelum menyimpulkan.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def run_resolver(
    input_data: ResolverInput,
    model: Optional[str] = None,
    max_tool_turns: int = 8,
) -> ResolverOutput:
    """Jalankan Agen 3 (Resolver) menggunakan Gemini tool calling + invarian deterministik.

    Jika `GEMINI_API_KEY` belum diset, paket `google-genai` belum terpasang, atau API
    mengalami error, otomatis beralih ke fallback lokal deterministik yang tetap
    mengeksekusi kedua tool nyata.
    """
    inc = input_data.incident
    inc_id = inc.incident_id
    _sync_incident_to_store(inc)

    api_keys = resolve_gemini_api_keys("RESOLVER_API_KEY")
    _, resolved_model = _resolve_config(model)
    traces: List[TraceItem] = []

    if not api_keys:
        return _run_deterministic_fallback(
            input_data, traces, reason="RESOLVER_API_KEY/GEMINI_API_KEY belum diset"
        )

    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError:
        return _run_deterministic_fallback(
            input_data, traces, reason="paket 'google-genai' belum terpasang"
        )

    clients_cache: Dict[str, Any] = {}
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_PROMPT,
        tools=_build_gemini_tools(types),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.1,
    )
    contents: List[Any] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=_build_user_prompt(input_data))],
        )
    ]

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=resolved_model,
            action_type="PLAN",
            message=(
                f"Menyusun rekomendasi tindakan ({resolved_model}) untuk {inc_id} "
                f"berdasarkan verdict Challenger={input_data.challenger_output.verdict}."
            ),
        )
    )

    tool_outputs: Dict[str, Dict[str, Any]] = {}
    final_text: Optional[str] = None
    active_model = resolved_model

    try:
        for _ in range(max_tool_turns):
            response, active_model = call_gemini_with_key_failover(
                genai_mod=genai,
                api_keys=api_keys,
                primary_model=active_model,
                contents=contents,
                config=config,
                clients_cache=clients_cache,
            )
            function_calls = getattr(response, "function_calls", None) or []

            if not function_calls:
                final_text = (getattr(response, "text", None) or "").strip()
                break

            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                contents.append(candidates[0].content)

            response_parts: List[Any] = []
            for fc in function_calls:
                fn_name = str(getattr(fc, "name", ""))
                raw_args = dict(getattr(fc, "args", None) or {})
                result = _execute_tool_call(fn_name, raw_args, active_model, traces)
                tool_outputs[fn_name] = result
                response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response=result,
                    )
                )
            contents.append(types.Content(role="user", parts=response_parts))

        if not final_text:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Cukup pemanggilan tool. Berdasarkan seluruh hasil tool di atas, "
                                "kembalikan SATU objek JSON valid sesuai skema yang diminta sekarang."
                            )
                        )
                    ],
                )
            )
            synth_resp, active_model = call_gemini_with_key_failover(
                genai_mod=genai,
                api_keys=api_keys,
                primary_model=active_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
                clients_cache=clients_cache,
            )
            final_text = (getattr(synth_resp, "text", None) or "").strip()

        if not final_text:
            raise RuntimeError("Batas putaran tool call tercapai tanpa kesimpulan akhir.")

        # Pastikan kedua tool selalu dieksekusi & angka uang selalu dari kode deterministik
        exp_res = tool_outputs.get("calculate_exposure") or _execute_tool_call(
            "calculate_exposure", {"incident_id": inc_id}, active_model, traces
        )
        if "get_action_catalogue" not in tool_outputs:
            _execute_tool_call("get_action_catalogue", {}, active_model, traces)

        exposure = int(exp_res.get("exposure_total", 0))
        gr_total = int(exp_res.get("gr_total", 0))
        shortfall = int(exp_res.get("shortfall_total", 0))

        try:
            parsed = _extract_json_object(final_text)
        except (ValueError, json.JSONDecodeError):
            repair_contents = [
                *contents,
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Respons sebelumnya bukan JSON valid. Berdasarkan hasil tool di atas, "
                                "kembalikan HANYA SATU objek JSON valid (tanpa markdown/komentar/trailing comma) "
                                "dengan field: selected_actions, summary."
                            )
                        )
                    ],
                ),
            ]
            repair_resp, active_model = call_gemini_with_key_failover(
                genai_mod=genai,
                api_keys=api_keys,
                primary_model=active_model,
                contents=repair_contents,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
                clients_cache=clients_cache,
            )
            final_text = (getattr(repair_resp, "text", None) or "").strip()
            parsed = _extract_json_object(final_text)
        actions = _sanitize_llm_actions(
            parsed.get("selected_actions"), input_data, exposure, shortfall
        )
        summary = (
            str(parsed.get("summary", "")).strip()
            or f"Diusulkan {len(actions)} tindakan standar untuk {inc_id} (eksposur {format_rp(exposure)}, akses dana AI: Rp0)."
        )

        traces.append(
            make_trace(
                agent=AGENT_NAME,
                model=active_model,
                action_type="RESULT",
                message=summary,
            )
        )

        return ResolverOutput(
            incident_id=inc_id,
            exposure_total=exposure,
            gr_total=gr_total,
            shortfall_total=shortfall,
            ai_fund_access=0,
            recommended_actions=actions,
            status="WAITING_HUMAN_APPROVAL",
            summary=summary,
            traces=traces,
        )
    except Exception as exc:  # pragma: no cover - fallback defensif untuk demo/jaringan
        return _run_deterministic_fallback(
            input_data, traces, reason=f"error API Resolver ({exc})"
        )
