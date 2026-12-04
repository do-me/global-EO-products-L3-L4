"""Device-agnostic LLM inference backends, RAM-aware auto-selection, and C1 grading engine.

Backends (`--backend auto`):
  1. NVIDIA CUDA GPU : `llama-server -ngl 99 --kv-unified` (requires llama.cpp >= b12611)
  2. Apple Silicon   : `omlx serve --memory-guard safe` (`mlx-community/Inkling-2-Mini-oQ4e-mtp`)
  3. CPU-only        : `llama-server -ngl 0 --kv-unified` (`Inkling-2-Mini-UD-Q4_K_M.gguf`)
  4. External Server : `--external-url http://host:port` (vLLM, SGLang, llama-server, LM Studio, Ollama)

All caches and logs live under `~/.cache/eo-c1-grader/` (or `$XDG_CACHE_HOME/eo-c1-grader`).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from c1_metrics import is_valid_c1_int, verify_quote
from c1_prompts import (
    RUBRIC_VERSION,
    build_card_context,
    build_pass2_payload,
    get_system_prompts,
    parse_pass2_response,
    parse_single_response,
)

# ---------------------------------------------------------------------------
# Pinned Runtimes & HuggingFace Revisions (Reproducibility Lock)
# ---------------------------------------------------------------------------
MIN_LLAMA_SERVER_BUILD = 12611
RETRY2_SEED = 2026

PINNED_RUNTIMES: dict[str, dict[str, str]] = {
    "omlx": {
        "repo": "https://github.com/jundot/omlx.git",
        "commit": "ac2a1bee077894f2908f327545635dd6b079a68d",
        "version_note": "0.8.5.dev1",
        "python": "3.12",
    },
}

PINNED_MODELS: dict[str, dict[str, str]] = {
    "omlx": {
        "repo_id": "mlx-community/Inkling-2-Mini-oQ4e-mtp",
        "revision": "3eea042751cd296b7266628a8342c1749242e1fe",
        "alias": "Inkling-2-Mini-oQ4e-mtp",
        "license": "Apache-2.0",
    },
    "gguf": {
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "revision": "8078d149286eec7193795413b9e0643da6d11fa1",
        "filename": "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
        "model_id": "Inkling-2-Mini-UD-Q4_K_M",
        "license": "Apache-2.0",
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_file(path: Path) -> str:
    """Compute cross-OS SHA-256 of a UTF-8 text file normalizing CRLF (`\\r\\n`) to LF (`\\n`)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def default_cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "eo-c1-grader"


def is_apple_silicon_host() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")


def detect_system_ram_gb() -> float | None:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, encoding="utf-8", errors="replace", timeout=3
            ).strip()
            return round(int(out) / (1024 ** 3), 1)
        if sys_name == "Linux":
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 ** 2), 1)
        if sys_name == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return None


def parse_llama_server_build(version_text: str) -> int | None:
    m = re.search(r"\bbuild\s+(\d+)\b|\bb(\d{4,6})\b", version_text, flags=re.IGNORECASE)
    return int(m.group(1) or m.group(2)) if m else None


def recommend_parallel_for_memory(backend: str, ram_gb: float | None, vram_gb: float | None = None) -> int:
    """Scale default batch concurrency safely by available RAM / GPU VRAM."""
    if backend == "external_url":
        return 8
    if backend == "llama_server_cpu":
        return 2 if (ram_gb is not None and ram_gb < 24) else 4
    if backend == "omlx":
        if ram_gb is None:
            return 8
        for threshold, p in ((96, 24), (64, 16), (48, 8), (32, 4)):
            if ram_gb >= threshold:
                return p
        return 2
    mem = vram_gb if vram_gb is not None else ram_gb
    if mem is None:
        return 4
    return 8 if mem >= 48 else (4 if mem >= 24 else 2)


def detect_hardware() -> dict[str, Any]:
    sys_name = platform.system()
    arch = platform.machine().lower()
    is_apple_silicon = (sys_name == "Darwin") and (arch in ("arm64", "aarch64"))
    ram_gb = detect_system_ram_gb()

    cuda_gpus: list[str] = []
    cuda_vram_gb: float | None = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
            )
            if res.returncode == 0:
                vrams = []
                for line in res.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    cuda_gpus.append(line)
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            vrams.append(float(parts[1]) / 1024.0)
                        except ValueError:
                            pass
                if vrams:
                    cuda_vram_gb = round(max(vrams), 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    llama_bin = shutil.which("llama-server")
    llama_build: int | None = None
    if llama_bin:
        try:
            vres = subprocess.run(
                [llama_bin, "--version"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
            )
            llama_build = parse_llama_server_build((vres.stdout or "") + "\n" + (vres.stderr or ""))
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "os": sys_name,
        "arch": arch,
        "ram_gb": ram_gb,
        "has_cuda": bool(cuda_gpus),
        "cuda_gpus": cuda_gpus,
        "cuda_vram_gb": cuda_vram_gb,
        "is_apple_silicon": is_apple_silicon,
        "has_llama_server": bool(llama_bin),
        "llama_server_build": llama_build,
        "has_omlx": bool(shutil.which("omlx")),
        "has_uv": bool(shutil.which("uv")),
    }


def resolve_auto_backend(
    hw: dict[str, Any],
    requested: str,
    parallel_arg: int | None,
    *,
    external_url: str | None = None,
) -> tuple[str, int, str]:
    """Resolve `(backend, effective_parallel, rationale)` from detected hardware and overrides."""
    if parallel_arg is not None and parallel_arg < 1:
        raise ValueError(f"--parallel must be >= 1, got {parallel_arg}")

    if external_url:
        eff_p = parallel_arg if parallel_arg is not None else 8
        return "external_url", eff_p, f"external OpenAI-compatible server ({external_url}, parallel={eff_p})"

    ram_gb = hw.get("ram_gb")
    vram_gb = hw.get("cuda_vram_gb")
    if requested != "auto":
        eff_p = parallel_arg if parallel_arg is not None else recommend_parallel_for_memory(requested, ram_gb, vram_gb)
        return requested, eff_p, f"explicit --backend {requested}"

    if hw["has_cuda"]:
        eff_p = parallel_arg if parallel_arg is not None else recommend_parallel_for_memory("llama_server", ram_gb, vram_gb)
        return "llama_server", eff_p, f"CUDA GPU ({hw['cuda_gpus'][0]}) -> llama-server -ngl 99 --kv-unified (parallel={eff_p})"

    if hw["is_apple_silicon"]:
        eff_p = parallel_arg if parallel_arg is not None else recommend_parallel_for_memory("omlx", ram_gb, None)
        return "omlx", eff_p, f"Apple Silicon ({ram_gb or '?'} GB RAM) -> oMLX (Inkling-2-Mini-oQ4e-mtp, parallel={eff_p})"

    eff_p = parallel_arg if parallel_arg is not None else recommend_parallel_for_memory("llama_server_cpu", ram_gb, None)
    return "llama_server_cpu", eff_p, f"CPU fallback -> llama-server -ngl 0 --kv-unified (parallel={eff_p})"


def resolve_effective_reasoning_effort(requested: str | None, *, external: bool) -> str | None:
    """Default 'minimal' locally; omit (None) on external URLs unless explicitly requested."""
    if requested is None:
        return None if external else "minimal"
    cleaned = requested.strip()
    return None if (not cleaned or cleaned.lower() in ("none", "off", "false")) else cleaned


def ensure_inkling_gguf(*, pinned: bool = True) -> tuple[Path, str]:
    spec = PINNED_MODELS["gguf"]
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        revision=spec["revision"] if pinned else None,
    ))
    return downloaded, (spec["revision"] if pinned else "unpinned")


# ---------------------------------------------------------------------------
# Unified OpenAI-Compatible Server Runner (`omlx`, `llama_server*`, `external_url`)
# ---------------------------------------------------------------------------

class OpenAIBatchServerRunner:
    """Manages an OpenAI-compatible inference server (`omlx`, `llama_server*`, or `--external-url`)."""

    def __init__(
        self,
        *,
        backend: str,
        model_id: str | None = None,
        parallel: int = 8,
        external_url: str | None = None,
        api_key: str | None = None,
        send_reasoning_effort: bool | None = None,
        omlx_model_dir: Path | None = None,
        omlx_bin: Path | None = None,
        log_dir: Path | None = None,
        pinned: bool = True,
    ):
        if parallel < 1:
            raise ValueError(f"parallel must be >= 1, got {parallel}")
        self.external = bool(external_url)
        self.backend = "external_url" if self.external else backend
        self.model_id = model_id or ("Inkling-2-Mini" if self.external else "")
        self.parallel = parallel
        self.pinned = pinned
        self.api_key = api_key
        self.send_reasoning_effort = (not self.external) if send_reasoning_effort is None else send_reasoning_effort
        self.proc: subprocess.Popen | None = None
        self.log_fh = None
        self.load_seconds = 0.0
        self.hf_model_repo = ""
        self.hf_model_revision = ""
        self.slot_ctx_limit: int | None = None

        if external_url:
            self.base_url = external_url.rstrip("/")
            self.hf_model_repo = self.model_id
            self.hf_model_revision = "external_server"
            return

        if backend == "omlx" and not is_apple_silicon_host():
            raise RuntimeError(
                f"Backend `omlx` requires Apple Silicon macOS (Darwin/arm64), detected "
                f"{platform.system()}/{platform.machine()}. Use `--backend llama_server`, "
                f"`--backend llama_server_cpu`, or `--external-url`."
            )
        if backend not in ("omlx", "llama_server", "llama_server_cpu"):
            raise ValueError(f"Unsupported server backend: {backend}")

        self.port = free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        log_dir = log_dir or (default_cache_dir() / "logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"{backend}_{self.port}.log"
        self.log_fh = self.log_path.open("w", encoding="utf-8")

        try:
            self._start_local_server(
                backend=backend,
                model_id=model_id,
                parallel=parallel,
                omlx_model_dir=omlx_model_dir,
                omlx_bin=omlx_bin,
                pinned=pinned,
            )
        except Exception:
            self.close()
            raise

    def _start_local_server(
        self,
        *,
        backend: str,
        model_id: str | None,
        parallel: int,
        omlx_model_dir: Path | None,
        omlx_bin: Path | None,
        pinned: bool,
    ) -> None:
        uv_bin = shutil.which("uv") or "uv"

        if backend == "omlx":
            spec = PINNED_MODELS["omlx"]
            self.hf_model_repo = spec["repo_id"]
            self.model_id = model_id or spec["alias"]
            if omlx_model_dir is not None:
                mdir, self.hf_model_revision = omlx_model_dir, "custom_model_dir"
            else:
                mdir, self.hf_model_revision = self._ensure_omlx_model_dir(pinned=pinned)

            omlx_env = os.environ.get("OMLX_BIN")
            omlx_sys = (
                str(omlx_bin)
                if (omlx_bin and omlx_bin.exists())
                else (omlx_env if (omlx_env and Path(omlx_env).exists()) else shutil.which("omlx"))
            )
            if omlx_sys:
                prefix_cmd = [omlx_sys]
            else:
                rt = PINNED_RUNTIMES["omlx"]
                from_spec = f"git+{rt['repo']}@{rt['commit']}" if pinned else f"git+{rt['repo']}"
                prefix_cmd = [uv_bin, "tool", "run", "--python", rt["python"], "--from", from_spec, "omlx"]
            cmd = prefix_cmd + [
                "serve", "--model-dir", str(mdir), "--host", "127.0.0.1", "--port", str(self.port),
                "--max-concurrent-requests", str(max(4, parallel)), "--memory-guard", "safe", "--headless",
            ]
            health_url = f"{self.base_url}/v1/models"
        else:
            server_bin = shutil.which("llama-server")
            if not server_bin:
                raise RuntimeError(
                    "llama-server not found on PATH. Install llama.cpp >= b12611 "
                    "(https://github.com/ggml-org/llama.cpp/releases or `brew install llama.cpp`), "
                    "or connect to any OpenAI-compatible server via `--external-url http://host:port`."
                )
            try:
                vres = subprocess.run(
                    [server_bin, "--version"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
                )
                build_num = parse_llama_server_build((vres.stdout or "") + "\n" + (vres.stderr or ""))
                if build_num is not None and build_num < MIN_LLAMA_SERVER_BUILD:
                    raise RuntimeError(
                        f"llama-server build {build_num} is too old for Inkling-2-Mini "
                        f"(requires >= b{MIN_LLAMA_SERVER_BUILD}). Upgrade llama.cpp or use `--external-url`."
                    )
            except RuntimeError:
                raise
            except Exception:
                pass
            gguf_path, rev = ensure_inkling_gguf(pinned=pinned)
            self.hf_model_repo = PINNED_MODELS["gguf"]["repo_id"]
            self.hf_model_revision = rev
            self.model_id = model_id or PINNED_MODELS["gguf"]["model_id"]
            ctx_total = max(32768, parallel * 14336)
            self.slot_ctx_limit = ctx_total
            cmd = [
                server_bin, "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(self.port),
                "-ngl", "0" if backend == "llama_server_cpu" else "99",
                "-np", str(parallel), "--kv-unified", "-c", str(ctx_total), "-cb", "--jinja",
            ]
            if backend != "llama_server_cpu":
                cmd.extend(["--flash-attn", "on"])
            health_url = f"{self.base_url}/health"

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{backend} exited early ({self.proc.returncode}); see {self.log_path}")
            try:
                with urlopen(health_url, timeout=2) as r:
                    if r.status == 200:
                        if backend == "omlx":
                            ids = [m["id"] for m in json.loads(r.read()).get("data", [])]
                            if not ids:
                                time.sleep(0.5)
                                continue
                            self.model_id = ids[0]
                        self.load_seconds = round(time.perf_counter() - t0, 2)
                        return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"{backend} health timeout after 300s; see {self.log_path}")

    @staticmethod
    def _ensure_omlx_model_dir(*, pinned: bool = True) -> tuple[Path, str]:
        spec = PINNED_MODELS["omlx"]
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(spec["repo_id"], revision=spec["revision"] if pinned else None)).resolve()
        resolved_rev = spec["revision"] if pinned else snap.name
        mdir = default_cache_dir() / "omlx_models" / resolved_rev
        mdir.mkdir(parents=True, exist_ok=True)
        link = mdir / spec["alias"]
        if link.is_symlink() and link.resolve() == snap:
            return mdir, resolved_rev
        tmp_link = mdir / f".{spec['alias']}.tmp.{os.getpid()}"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        tmp_link.symlink_to(snap)
        os.replace(tmp_link, link)
        return mdir, resolved_rev

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            finally:
                self.log_fh = None

    def generate_batch_detailed(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_tokens: int = 1536,
        reasoning_effort: str | None = None,
        temp: float = 0.0,
        seed: int | None = None,
        parallel: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        url = f"{self.base_url}/v1/chat/completions"
        workers = parallel or self.parallel
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        def call_one(item: tuple[int, list[dict[str, str]]]) -> dict[str, Any]:
            idx, msgs = item
            payload: dict[str, Any] = {
                "model": self.model_id,
                "messages": msgs,
                "temperature": temp,
                "max_tokens": max_tokens,
            }
            if seed is not None:
                payload["seed"] = seed
            if self.send_reasoning_effort and reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
                if self.backend == "omlx" and not self.external:
                    payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
            data_bytes = json.dumps(payload).encode("utf-8")
            last_err: Exception | None = None
            for attempt in range(5):
                try:
                    req = Request(url, data=data_bytes, headers=headers)
                    with urlopen(req, timeout=600) as resp:
                        data = json.loads(resp.read())
                    choice = data["choices"][0]
                    msg = choice["message"]
                    finish_reason = choice.get("finish_reason") or "stop"
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    if reasoning and "<think>" not in content:
                        content = f"<think>{reasoning}</think>\n{content}"
                    usage = data.get("usage") or {}
                    return {
                        "text": content,
                        "finish_reason": finish_reason,
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "max_tokens_used": max_tokens,
                        "temp_used": temp,
                        "seed_used": seed,
                    }
                except HTTPError as e:
                    err_body = ""
                    try:
                        err_body = e.read().decode("utf-8", errors="replace")[:500]
                    except (OSError, ValueError):
                        pass
                    if 400 <= e.code < 500 and e.code not in (408, 429):
                        raise RuntimeError(f"HTTP {e.code} from {url} (request {idx}): {err_body or e.reason}") from e
                    last_err = RuntimeError(f"HTTP {e.code}: {err_body or e.reason}")
                    time.sleep(0.4 * (attempt + 1))
                except Exception as e:
                    last_err = e
                    time.sleep(0.4 * (attempt + 1))
            raise RuntimeError(f"Request {idx} failed after 5 retries: {last_err}")

        t0 = time.perf_counter()
        if len(messages_list) > 1:
            r0 = call_one((0, messages_list[0]))
            with ThreadPoolExecutor(max_workers=min(workers, len(messages_list))) as ex:
                rest = list(ex.map(call_one, [(i, m) for i, m in enumerate(messages_list[1:], 1)]))
            results = [r0] + rest
        elif len(messages_list) == 1:
            results = [call_one((0, messages_list[0]))]
        else:
            results = []
        wall = time.perf_counter() - t0
        gtok = sum(r["completion_tokens"] for r in results)
        ptok = sum(r["prompt_tokens"] for r in results)
        return results, {
            "wall_s": round(wall, 2),
            "n_requests": len(messages_list),
            "prompt_tokens": ptok,
            "gen_tokens": gtok,
            "gen_tok_per_s": round(gtok / wall, 2) if wall > 0 else 0.0,
        }


# ---------------------------------------------------------------------------
# Adaptive Doubling Auto-Retry & Atomic Pass-1 / Pass-2 Grading Engine
# ---------------------------------------------------------------------------

def generate_with_doubling_retry(
    runner: OpenAIBatchServerRunner,
    messages_list: list[list[dict[str, str]]],
    validator: Callable[[int, str, str], bool],
    *,
    initial_max_tokens: int,
    max_tokens_cap: int = 8192,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
    stage_label: str = "pass1",
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run batch inference and retry ONLY truncated or malformed items, doubling max_tokens."""
    if not messages_list:
        return [], {
            "wall_s": 0.0, "n_requests": 0, "prompt_tokens": 0, "gen_tokens": 0,
            "gen_tok_per_s": 0.0, "retry_counts": [], "still_broken_after_retries": 0,
        }

    eff_cap = max_tokens_cap
    if runner.slot_ctx_limit is not None:
        eff_cap = min(eff_cap, max(initial_max_tokens, runner.slot_ctx_limit - 6144))

    results, stats0 = runner.generate_batch_detailed(
        messages_list, max_tokens=initial_max_tokens, reasoning_effort=reasoning_effort, temp=0.0, seed=None
    )
    for r in results:
        r["attempts"] = 1
        r["retried"] = False
        r["retry2_nondeterministic"] = False

    total_wall = float(stats0["wall_s"])
    total_prompt_tokens = int(stats0["prompt_tokens"])
    total_gen_tokens = int(stats0["gen_tokens"])
    retry_counts: list[int] = []

    for retry_idx in range(1, max_retries + 1):
        broken_idxs = [i for i, r in enumerate(results) if not validator(i, r["text"], r["finish_reason"])]
        if not broken_idxs:
            break
        retry_counts.append(len(broken_idxs))
        new_mt = min(eff_cap, initial_max_tokens * (2 ** retry_idx))
        use_temp = 0.0 if retry_idx == 1 else 0.2
        use_seed = None if retry_idx == 1 else RETRY2_SEED
        retry_msgs = []
        for i in broken_idxs:
            m_copy = [dict(x) for x in messages_list[i]]
            if retry_idx >= 2:
                m_copy.append({
                    "role": "user",
                    "content": "Keep your internal reasoning brief and output ONLY the complete, valid JSON object now.",
                })
            retry_msgs.append(m_copy)
        if verbose:
            print(
                f"  [AUTO-RETRY {stage_label} #{retry_idx}] Re-running {len(broken_idxs)}/{len(messages_list)} "
                f"items (max_tokens={new_mt}, temp={use_temp}, seed={use_seed})...",
                file=sys.stderr,
            )
        r_new, st_r = runner.generate_batch_detailed(
            retry_msgs, max_tokens=new_mt, reasoning_effort=reasoning_effort, temp=use_temp, seed=use_seed
        )
        total_wall = round(total_wall + float(st_r["wall_s"]), 2)
        total_prompt_tokens += int(st_r["prompt_tokens"])
        total_gen_tokens += int(st_r["gen_tokens"])
        fixed = 0
        for i, rn in zip(broken_idxs, r_new):
            rn["attempts"] = retry_idx + 1
            rn["retried"] = True
            rn["retry2_nondeterministic"] = retry_idx >= 2
            results[i] = rn
            if validator(i, rn["text"], rn["finish_reason"]):
                fixed += 1
        if verbose:
            print(f"  [AUTO-RETRY {stage_label} #{retry_idx}] Rescued {fixed}/{len(broken_idxs)} in {st_r['wall_s']:.1f}s.", file=sys.stderr)

    still_broken = sum(1 for i, r in enumerate(results) if not validator(i, r["text"], r["finish_reason"]))
    return results, {
        "wall_s": total_wall,
        "n_requests": len(messages_list),
        "prompt_tokens": total_prompt_tokens,
        "gen_tokens": total_gen_tokens,
        "gen_tok_per_s": round(total_gen_tokens / total_wall, 2) if total_wall > 0 else 0.0,
        "retry_counts": retry_counts,
        "still_broken_after_retries": still_broken,
    }


def validate_and_extract_pass2_grades(
    raw_text: str, finish_reason: str, expected_ids: set[int]
) -> tuple[dict[int, tuple[int, str | None]], bool, str]:
    """Validate Pass-2 response atomically: require complete, unique integer IDs and strict int C1."""
    if finish_reason == "length":
        return {}, False, "truncated_length"
    arr, ok = parse_pass2_response(raw_text)
    if not ok:
        return {}, False, "invalid_json"
    parsed_map: dict[int, tuple[int, str | None]] = {}
    for item in arr:
        if not isinstance(item, dict):
            return {}, False, "non_dict_entry"
        item_id, c1_val = item.get("id"), item.get("c1")
        if type(item_id) is not int or not is_valid_c1_int(c1_val):
            return {}, False, "invalid_id_or_c1_type"
        if item_id in parsed_map:
            return {}, False, f"duplicate_id_{item_id}"
        reason = item.get("reason")
        parsed_map[item_id] = (c1_val, reason if isinstance(reason, str) else None)
    if not expected_ids.issubset(parsed_map.keys()):
        return {}, False, f"missing_ids_{sorted(expected_ids - set(parsed_map.keys()))}"
    return parsed_map, True, "ok"


def select_winner(candidates: list[dict[str, Any]], grades: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pick the highest C1 >= 2 product (tie-broken by search rank), separating empty & incomplete grading."""
    if not candidates:
        return {"status": "NO_CANDIDATES", "winner_record_id": None, "winner_c1": None, "winner_rank": None, "n_unresolved": 0}
    eligible = []
    n_unresolved = 0
    for c in candidates:
        g = grades[c["record_id"]]
        c1 = g["c1"]
        if not is_valid_c1_int(c1):
            n_unresolved += 1
        elif c1 >= 2:
            eligible.append((c1, -int(c["rank"]), c, g))
    if not eligible:
        if n_unresolved > 0:
            return {"status": "INCOMPLETE_GRADING", "winner_record_id": None, "winner_c1": None, "winner_rank": None, "n_unresolved": n_unresolved}
        return {"status": "NO_SUITABLE_PRODUCT", "winner_record_id": None, "winner_c1": 1, "winner_rank": None, "n_unresolved": 0}
    best_c1, neg_rank, c, g = max(eligible, key=lambda x: (x[0], x[1]))
    return {
        "status": "MATCHED",
        "winner_record_id": c["record_id"],
        "winner_title": c["title"],
        "winner_c1": best_c1,
        "winner_rank": -neg_rank,
        "winner_quote_norm_ok": g.get("quote_norm_ok"),
        "n_unresolved": n_unresolved,
    }


def deduplicate_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in candidates:
        rid = str(c["record_id"])
        if rid not in seen:
            seen.add(rid)
            out.append(c)
    return out


def grade_shortlists_chunk(
    runner: OpenAIBatchServerRunner,
    scenarios: list[dict[str, Any]],
    *,
    ctx_mode: str = "general_query",
    pass2_calibration: bool = True,
    ontology_guard: bool = True,
    pass1_max_tokens: int = 1536,
    pass2_max_tokens: int = 2048,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
    catalogue_parquet_sha256: str | None = None,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Pass-1 single-card grading + deterministic guard + optional Pass-2 listwise calibration."""
    sys_p1, sys_p2 = get_system_prompts(ctx_mode)
    p1_sha, p2_sha = sha256_text(sys_p1), sha256_text(sys_p2)

    cleaned_scenarios: list[dict[str, Any]] = []
    msgs: list[list[dict[str, str]]] = []
    keys: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for sc_idx, sc in enumerate(scenarios):
        cands = deduplicate_candidates(sc.get("candidates") or [])
        sc_copy = {**sc, "candidates": cands}
        cleaned_scenarios.append(sc_copy)
        for c in cands:
            ctx = build_card_context(sc_copy, c, ctx_mode=ctx_mode)
            msgs.append([
                {"role": "system", "content": sys_p1},
                {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)},
            ])
            keys.append((sc_idx, sc_copy, c))

    def _p1_valid(_i: int, text: str, finish: str) -> bool:
        if finish == "length":
            return False
        p = parse_single_response(text)
        return bool(p["valid_json"] and is_valid_c1_int(p["c1"]))

    p1_res, p1_stats = generate_with_doubling_retry(
        runner, msgs, _p1_valid, initial_max_tokens=pass1_max_tokens, max_tokens_cap=6144,
        max_retries=max_retries, reasoning_effort=reasoning_effort, stage_label="pass1", verbose=verbose,
    )

    by_idx: dict[int, dict[str, dict[str, Any]]] = {i: {} for i in range(len(cleaned_scenarios))}
    cand_ontology: dict[tuple[int, str], str | None] = {}
    for (sc_idx, _sc, c), res in zip(keys, p1_res):
        parsed = parse_single_response(res["text"])
        desc = c.get("description_full") or c.get("description") or ""
        q_chk = verify_quote(parsed.get("quote"), c["title"], str(desc))
        c1_val = parsed["c1"] if is_valid_c1_int(parsed["c1"]) else "?"
        rec: dict[str, Any] = {
            "record_id": c["record_id"],
            "rank": int(c["rank"]),
            "title": c["title"],
            "c1": c1_val,
            "c1_pass1": c1_val,
            "quote": parsed.get("quote"),
            "quote_strict_ok": q_chk["strict"],
            "quote_norm_ok": q_chk["normalized"],
            "hard_reject_flag": parsed.get("hard_reject_flag"),
            "transformation_tier": parsed.get("transformation_tier"),
            "reasoning": parsed.get("reasoning"),
            "valid_json": parsed.get("valid_json", True),
            "finish_reason": res["finish_reason"],
            "attempts": res["attempts"],
            "max_tokens_used": res["max_tokens_used"],
            "retry2_nondeterministic": res.get("retry2_nondeterministic", False),
            "ontology_guard_applied": False,
        }
        ont = c.get("product_ontology_class")
        cand_ontology[(sc_idx, c["record_id"])] = ont
        if ontology_guard and ont == "non_eo_contextual" and rec["c1"] != 1:
            rec["c1_pass1_raw"] = rec["c1_pass1"]
            rec["c1"] = 1
            rec["c1_pass1"] = 1
            rec["ontology_guard_applied"] = True
        by_idx[sc_idx][c["record_id"]] = rec

    p2_stats: dict[str, Any] = {
        "wall_s": 0.0, "n_requests": 0, "prompt_tokens": 0, "gen_tokens": 0,
        "gen_tok_per_s": 0.0, "retry_counts": [], "still_broken_after_retries": 0,
    }
    p2_audit: dict[int, dict[str, Any]] = {}
    if pass2_calibration:
        lw_msgs: list[list[dict[str, str]]] = []
        lw_meta: list[tuple[int, dict[str, Any], list[tuple[int, dict[str, Any], dict[str, Any]]]]] = []
        for sc_idx, sc in enumerate(cleaned_scenarios):
            contenders = [
                (idx, c, by_idx[sc_idx][c["record_id"]])
                for idx, c in enumerate(sc["candidates"], 1)
                if is_valid_c1_int(by_idx[sc_idx][c["record_id"]]["c1"]) and by_idx[sc_idx][c["record_id"]]["c1"] >= 2
            ]
            if len(contenders) >= 2:
                body = build_pass2_payload(sc, contenders, ctx_mode=ctx_mode)
                lw_msgs.append([
                    {"role": "system", "content": sys_p2},
                    {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
                ])
                lw_meta.append((sc_idx, sc, contenders))

        if lw_msgs:
            expected_ids_by_idx = [{idx for idx, _, _ in contenders} for _, _, contenders in lw_meta]

            def _p2_valid(idx: int, text: str, finish: str) -> bool:
                _, ok, _ = validate_and_extract_pass2_grades(text, finish, expected_ids_by_idx[idx])
                return ok

            lw_res, p2_stats = generate_with_doubling_retry(
                runner, lw_msgs, _p2_valid, initial_max_tokens=pass2_max_tokens, max_tokens_cap=8192,
                max_retries=max_retries, reasoning_effort=reasoning_effort, stage_label="pass2", verbose=verbose,
            )
            for (sc_idx, _sc, contenders), expected_ids, res_lw in zip(lw_meta, expected_ids_by_idx, lw_res):
                parsed_map, ok, status_reason = validate_and_extract_pass2_grades(
                    res_lw["text"], res_lw["finish_reason"], expected_ids
                )
                by_id = {idx: c["record_id"] for idx, c, _ in contenders}
                if ok:
                    for item_id, (new_c1, reason_txt) in parsed_map.items():
                        if item_id not in by_id:
                            continue
                        rid = by_id[item_id]
                        rec = by_idx[sc_idx][rid]
                        rec["c1"] = new_c1
                        rec["pass2_reason"] = reason_txt
                        if ontology_guard and cand_ontology.get((sc_idx, rid)) == "non_eo_contextual" and rec["c1"] != 1:
                            rec["c1"] = 1
                            rec["ontology_guard_applied"] = True
                    p2_audit[sc_idx] = {
                        "pass2_applied": True, "pass2_fallback_reason": None,
                        "n_contenders": len(contenders), "n_calibrated": len(expected_ids),
                        "attempts": res_lw["attempts"], "max_tokens_used": res_lw["max_tokens_used"],
                        "finish_reason": res_lw["finish_reason"],
                        "retry2_nondeterministic": res_lw.get("retry2_nondeterministic", False),
                    }
                else:
                    p2_audit[sc_idx] = {
                        "pass2_applied": False, "pass2_fallback_reason": status_reason,
                        "n_contenders": len(contenders), "n_calibrated": 0,
                        "attempts": res_lw["attempts"], "max_tokens_used": res_lw["max_tokens_used"],
                        "finish_reason": res_lw["finish_reason"],
                        "retry2_nondeterministic": res_lw.get("retry2_nondeterministic", False),
                    }

    outputs: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_re_logged = reasoning_effort if (runner.send_reasoning_effort and reasoning_effort) else None
    for sc_idx, sc in enumerate(cleaned_scenarios):
        grades_ordered = [by_idx[sc_idx][c["record_id"]] for c in sc["candidates"]]
        outputs.append({
            "case_key": sc["case_key"],
            "query": sc.get("output") or sc.get("query") or "",
            "provenance": {
                "generated_at_utc": now_utc,
                "rubric_version": RUBRIC_VERSION,
                "backend": runner.backend,
                "model": runner.model_id,
                "hf_model_repo": runner.hf_model_repo,
                "hf_model_revision": runner.hf_model_revision,
                "ctx_mode": ctx_mode,
                "pass1_prompt_sha256": p1_sha,
                "pass2_listwise": pass2_calibration,
                "pass2_prompt_sha256": p2_sha if pass2_calibration else None,
                "reasoning_effort": eff_re_logged,
                "retry2_seed": RETRY2_SEED,
                "ontology_guard": ontology_guard,
                "catalogue_parquet_sha256": catalogue_parquet_sha256,
            },
            "pass2_audit": p2_audit.get(sc_idx),
            "winner": select_winner(sc["candidates"], by_idx[sc_idx]),
            "grades": grades_ordered,
        })

    return outputs, {"pass1": p1_stats, "pass2": p2_stats}
