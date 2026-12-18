"""Pluggable VLM reviewer with JPEG payload compression, connection pooling, retries, and Drive caching."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image

from ..edge.detector import canonicalize_defect_name
from ..schemas import VLMReviewResult

PROMPT_VERSION = "wb-v1.2"
DEFAULT_VLM_BASE_URL = "https://mapi.szsuanli.com/v1"
DEFAULT_VLM_MODEL = "qwen3-vl-plus"


def _load_env_file_if_exists(env_path: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        loaded[k.strip()] = v.strip().strip("'\"")
    return loaded


def build_micro_roi_vlm_view(
    raw_img: Image.Image,
    focus_norm_xy: tuple[float, float] = (0.5, 0.5),
    focus_box: tuple[float, float, float, float] | None = None,
    crop_size: int = 384,
) -> tuple[bytes, str]:
    """Compose `[384x384 Global Context | 384x384 True 1:1 Native Peak Micro-ROI]` JPEG (~36 KB).

    Caps the micro-crop window at <= 42% of the full chip width around the hotspot center so
    1-2px thin broken bond wires or small foreign particles are always genuinely magnified,
    never diluted by a wide CAM bounding box.
    """
    rgb = raw_img.convert("RGB")
    w, h = rgb.size
    max_local_span = max(160, int(round(min(w, h) * 0.42)))

    if focus_box is not None:
        bx0, by0, bx1, by1 = focus_box
        cx = int(round((bx0 + bx1) * 0.5))
        cy = int(round((by0 + by1) * 0.5))
        raw_box_span = int(round(max(bx1 - bx0, by1 - by0) * 1.15))
        span = min(max_local_span, max(min(crop_size, max_local_span), raw_box_span))
    else:
        cx = int(round(focus_norm_xy[0] * w))
        cy = int(round(focus_norm_xy[1] * h))
        span = min(crop_size, max_local_span)

    span = min(span, w, h)
    half = span // 2
    x0 = max(0, min(w - span, cx - half))
    y0 = max(0, min(h - span, cy - half))
    x1 = min(w, x0 + span)
    y1 = min(h, y0 + span)

    micro_crop = rgb.crop((x0, y0, x1, y1)).resize((crop_size, crop_size), Image.LANCZOS)

    overview = rgb.resize((crop_size, crop_size), Image.BILINEAR)
    from PIL import ImageDraw

    draw = ImageDraw.Draw(overview)
    sx, sy = crop_size / max(float(w), 1.0), crop_size / max(float(h), 1.0)
    draw.rectangle(
        [x0 * sx, y0 * sy, x1 * sx, y1 * sy],
        outline=(255, 230, 0),
        width=3,
    )

    composite = Image.new("RGB", (crop_size * 2 + 6, crop_size), color=(24, 26, 32))
    composite.paste(overview, (0, 0))
    composite.paste(micro_crop, (crop_size + 6, 0))

    buf = io.BytesIO()
    composite.save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue(), "image/jpeg"


def compress_image_for_vlm_upload(
    image_bytes: bytes,
    max_side: int = 1024,
    jpeg_quality: int = 85,
    context: dict[str, Any] | None = None,
) -> tuple[bytes, str]:
    """Prepare VLM image payload (`micro_roi` 22KB production mode or `full_1024` overview mode)."""
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if context and context.get("vlm_upload_mode") == "micro_roi":
        fbox = context.get("focus_box")
        fxy = tuple(context.get("focus_norm_xy") or (0.5, 0.5))
        return build_micro_roi_vlm_view(
            im,
            focus_norm_xy=(float(fxy[0]), float(fxy[1])),
            focus_box=tuple(float(v) for v in fbox) if fbox else None,
        )
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize(
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON object from VLM response (handles markdown code fences)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def build_wirebond_review_prompt(context: dict[str, Any]) -> str:
    """Build semiconductor packaging domain prompt for Optical AOI (1A) and X-Ray AXI (1B)."""
    station = context.get("station_type", "AOI_OPTICAL")
    imaging_guide = (
        "当前为【塑封前光学显微 AOI】图像（含芯片焊盘与键合金线）。\n"
        "请以【高召回、宁严勿漏】为原则，仔细检查画面中每一根金线与每一个焊盘：\n"
        "1) 只要观察到以下任一异常特征，必须判定为真实缺陷 `\"NG\"`：\n"
        "   - 塌线/线弧弯曲变形（`sagged_wire`）：金线明显下垂、呈现不规则波浪/S型/折线弯曲或贴近基板；\n"
        "   - 断线（`broken_wire`）：金线中间或焊点根部断裂、悬空或线尾翘起；\n"
        "   - 漏焊/缺线（`missing_wire`）：焊盘上有焊球、压痕或空焊盘却没有引出完整金线；\n"
        "   - 焊球偏移/脱焊（`off_center_ball` / `lifted_ball` / `lifted_stitch`）或晶粒异物划伤（`die_surface_contamination`）。\n"
        "2) 注意：金属焊盘表面本身存在颗粒反光与局部亮斑，这是光学显微成像的正常背景质感，**切勿因为看到焊盘反光就将已经弯曲、塌陷或断开的金线误判为 `pad_specular_glare` 而放行**。\n"
        "3) 只有当所有金线笔直连续、弧度正常、焊点饱满且无缺失时，才判定为 `\"OK\"`。"
        if station == "AOI_OPTICAL"
        else "当前为【塑封后 X-Ray 透视 AXI】图像（左图为全芯片概览及黄框定位，右图为该黄框区域的 1:1 高清微距放大特写）。\n"
        "请仔细逐根核查右图微距特写及左图全貌中的金线与引脚：\n"
        "1) 若发现任何断线悬空/卷曲（broken_wire）、金球颈部断裂（broken_ball_neck）、第二焊点鱼尾脱焊（lifted_stitch）、"
        "引线明显弯曲偏移或碰线（wire_sweep / wire_touch / depress_wire）、内引脚偏移（inner_shift_lead）或深色高密度异物点（foreign_material），"
        "必须严格判定为真实缺陷 `\"NG\"`（宁严勿漏）；\n"
        "2) 仅当所有金线从芯片焊盘到外引脚根根连续笔直、间距均匀对称、焊球饱满且无任何异物黑点时，才判定为投影伪影 `\"OK\"`（xray_wire_crossing_projection）。"
    )
    return (
        "你是资深半导体后道封测（OSAT）引线键合（Wire Bonding）失效分析与视觉质检专家。\n"
        f"{imaging_guide}\n\n"
        "【边缘端初筛与机台实时工况上下文】:\n"
        f"{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        "请仔细观察图像，仅输出严格合法的 JSON 对象，字段如下：\n"
        "{\n"
        '  "is_real_defect": true 或 false,\n'
        '  "final_verdict": "NG" 或 "OK",\n'
        '  "refined_defect_class": "good 或具体缺陷英文类名(如 sagged_wire, broken_wire, missing_wire, lifted_stitch, wire_sweep 等)",\n'
        '  "severity": "NONE" | "MINOR" | "MAJOR" | "CRITICAL",\n'
        '  "false_alarm_type": "若为误报填写伪缺陷类型(如 pad_specular_glare / normal_layout_variation / xray_wire_crossing_projection)，否则填 none",\n'
        '  "visual_evidence": "一句话描述视觉形态判据（中文）",\n'
        '  "suspected_process_cause": "结合机台参数推测最可能的封测工艺诱因（中文）",\n'
        '  "recommended_action": "给产线设备工程师的处置建议（中文）"\n'
        "}"
    )


class DriveVLMCache:
    """Thread-safe append-only JSONL cache on Google Drive keyed by (image_sha256, prompt_version, provider)."""

    def __init__(self, cache_file: str | Path) -> None:
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                        self._entries[rec["cache_key"]] = rec["result"]
                    except Exception:
                        continue

    @staticmethod
    def make_key(image_bytes: bytes, provider_name: str) -> str:
        digest = hashlib.sha256(image_bytes).hexdigest()[:24]
        return f"{PROMPT_VERSION}:{provider_name}:{digest}"

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = result
            with self.cache_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"cache_key": key, "result": result}, ensure_ascii=False)
                    + "\n"
                )


class VLMProvider(ABC):
    """Abstract multimodal model client."""

    provider_name: str

    @abstractmethod
    def analyze_image(
        self, image_bytes: bytes, mime_type: str, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        """Return parsed JSON dictionary matching VLMReviewResult fields."""


class OpenAICompatibleVLMProvider(VLMProvider):
    """Persistent keep-alive OpenAI-compatible VLM client with JPEG downscaling & retries."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_VLM_BASE_URL,
        max_retries: int = 4,
        max_image_side: int = 1024,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.max_image_side = max_image_side
        self.provider_name = f"openai_compat:{model}"
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0),
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=12),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def analyze_image(
        self, image_bytes: bytes, mime_type: str, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        compact_bytes, compact_mime = compress_image_for_vlm_upload(
            image_bytes,
            max_side=self.max_image_side,
            jpeg_quality=85,
            context=context,
        )
        b64 = base64.b64encode(compact_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{compact_mime};base64,{b64}"},
                        },
                    ],
                }
            ],
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(
                    f"{self.base_url}/chat/completions", json=payload
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_json_object(content)
            except (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.HTTPStatusError,
                json.JSONDecodeError,
                KeyError,
            ) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    backoff = 1.5 * (2 ** (attempt - 1))
                    print(
                        f"    [VLM Retry {attempt}/{self.max_retries}] {type(exc).__name__}: {exc} "
                        f"(retrying in {backoff:.1f}s...)"
                    )
                    time.sleep(backoff)
        assert last_err is not None
        raise last_err


class GeminiRESTVLMProvider(VLMProvider):
    """Zero-SDK direct REST client for Google Gemini multimodal models."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.provider_name = f"gemini:{model}"
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0)
        )

    def analyze_image(
        self, image_bytes: bytes, mime_type: str, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        compact_bytes, compact_mime = compress_image_for_vlm_upload(image_bytes)
        b64 = base64.b64encode(compact_bytes).decode("ascii")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": compact_mime, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(url, json=payload)
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return _extract_json_object(text)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
        assert last_err is not None
        raise last_err


class HeuristicMockVLMProvider(VLMProvider):
    """Offline fallback VLM simulator using image pixel statistics + machine telemetry cues."""

    provider_name = "offline_heuristic_mock_vlm"

    def analyze_image(
        self, image_bytes: bytes, mime_type: str, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        gray = arr.mean(axis=2)

        top_cls = str(context.get("top_defect_class", "unknown_anomaly"))
        top_score = float(context.get("top_defect_score", 0.0))
        triage_reason = str(context.get("triage_reason", ""))
        cap_count = int(context.get("capillary_touch_count", 20000))
        usg_power = float(context.get("usg_power_mw", 95.0))
        stage_temp = float(context.get("stage_temp_c", 175.0))

        bright_ratio = float((gray > 244.0).mean())
        dark_cluster_ratio = float((gray < 24.0).mean())

        if triage_reason.startswith("unknown_patchcore_anomaly"):
            if bright_ratio > 0.0018 and dark_cluster_ratio < 0.015:
                return {
                    "is_real_defect": False,
                    "final_verdict": "OK",
                    "refined_defect_class": "good",
                    "severity": "NONE",
                    "false_alarm_type": "pad_specular_glare",
                    "visual_evidence": "高异常分区域呈现规则高饱和镜面亮斑，金线连续且焊球轮廓完整，属同轴光源焊盘反光伪缺陷。",
                    "suspected_process_cause": "光学显微镜同轴照明局部反光，非键合工艺失效。",
                    "recommended_action": "无需停机剔除；建议微调偏振片角度或降低同轴光增益。",
                }
            return {
                "is_real_defect": True,
                "final_verdict": "NG",
                "refined_defect_class": "die_surface_contamination",
                "severity": "MAJOR",
                "false_alarm_type": "none",
                "visual_evidence": "晶粒有源区表面可见明显深色不规则异物颗粒伴随放射状划痕，超出常规 8 类引线缺陷范畴。",
                "suspected_process_cause": "固晶/装片夹具微尘掉落或吸嘴划伤晶粒钝化层。",
                "recommended_action": "隔离当前条带进行高倍镜复检，清洁固晶吸嘴与焊线工作台负压除尘通道。",
            }

        if bright_ratio > 0.0022 and top_score < 0.52:
            return {
                "is_real_defect": False,
                "final_verdict": "OK",
                "refined_defect_class": "good",
                "severity": "NONE",
                "false_alarm_type": "pad_specular_glare",
                "visual_evidence": f"候选框 ({top_cls}) 紧邻高反光焊盘边缘，线弧与焊点形态正常，判定为反光伪影误触发。",
                "suspected_process_cause": "金属铝垫镜面反光干扰边缘小模型特征提取。",
                "recommended_action": "放行良品，可将该反光负样本回流至下一版训练集。",
            }

        if cap_count > 44000 or usg_power < 83.0:
            cause = (
                f"劈刀累计打线已达 {cap_count} 次（超警戒阈值）且超声功率偏低 ({usg_power:.1f} mW)，"
                "导致第二焊点鱼尾键合能量不足产生翘起/偏心。"
            )
            action = "立即安排该机台更换陶瓷劈刀（Capillary）并执行超声换能器阻抗校准。"
        elif stage_temp > 188.0:
            cause = (
                f"加热台温度偏高 ({stage_temp:.1f} °C) 引发金线热软化及局部气流扰动，导致线弧塌陷或偏移。"
            )
            action = "检查加热块温控热电偶闭环及保护气吹气流量稳定性。"
        else:
            cause = "偶发性引线张力波动或焊盘表面轻微氧化导致键合不良。"
            action = "剔除当前不良单元并抽检同条带相邻芯片拉力/推球强度。"

        refined = top_cls if top_cls not in ("good", "unknown_anomaly") else "lifted_stitch"
        return {
            "is_real_defect": True,
            "final_verdict": "NG",
            "refined_defect_class": refined,
            "severity": "MAJOR"
            if refined in ("lifted_stitch", "sagging_loop", "wire_sweep")
            else "CRITICAL",
            "false_alarm_type": "none",
            "visual_evidence": f"局部放大可见明确 {refined} 形态特征，焊点结合面或金线连续性异常，确认为真实缺陷。",
            "suspected_process_cause": cause,
            "recommended_action": action,
        }


def create_vlm_provider_from_env(
    workspace: str | Path | None = None,
) -> VLMProvider:
    """Auto-configure VLMProvider from env vars or private Drive `vlm_config.env`."""
    file_vars: dict[str, str] = {}
    if workspace is not None:
        ws = Path(workspace)
        for candidate in (ws / "vlm_config.env", ws / ".env"):
            file_vars.update(_load_env_file_if_exists(candidate))

    def _cfg(*keys: str, default: str = "") -> str:
        for k in keys:
            val = os.environ.get(k, "").strip() or file_vars.get(k, "").strip()
            if val:
                return val
        return default

    openai_key = _cfg("LLM_API_KEY", "VLM_API_KEY", "OPENAI_API_KEY")
    gemini_key = _cfg("GEMINI_API_KEY")
    base_url = _cfg("LLM_BASE_URL", "VLM_BASE_URL", default=DEFAULT_VLM_BASE_URL)
    model = _cfg("LLM_MODEL", "VLM_MODEL", default=DEFAULT_VLM_MODEL)

    if openai_key:
        return OpenAICompatibleVLMProvider(
            api_key=openai_key,
            model=model,
            base_url=base_url,
        )
    if gemini_key:
        return GeminiRESTVLMProvider(
            api_key=gemini_key,
            model=model or "gemini-2.5-flash",
        )
    return HeuristicMockVLMProvider()


class WireBondVLMReviewer:
    """High-level coordinator running VLM semantic review with Drive JSONL caching & fallback."""

    def __init__(self, provider: VLMProvider, cache_path: str | Path) -> None:
        self.provider = provider
        self.cache = DriveVLMCache(cache_path)
        self._fallback = HeuristicMockVLMProvider()

    def review_uncertain_unit(
        self,
        unit_id: str,
        image_path: str | Path,
        context: dict[str, Any],
    ) -> VLMReviewResult:
        img_file = Path(image_path)
        img_bytes = img_file.read_bytes()
        mime = "image/png" if img_file.suffix.lower() == ".png" else "image/jpeg"
        key = self.cache.make_key(img_bytes, self.provider.provider_name)

        cached_dict = self.cache.get(key)
        if cached_dict is not None:
            return VLMReviewResult(
                unit_id=unit_id,
                is_real_defect=bool(cached_dict["is_real_defect"]),
                final_verdict=cached_dict["final_verdict"],
                refined_defect_class=str(cached_dict["refined_defect_class"]),
                severity=cached_dict["severity"],
                false_alarm_type=str(cached_dict["false_alarm_type"]),
                visual_evidence=str(cached_dict["visual_evidence"]),
                suspected_process_cause=str(cached_dict["suspected_process_cause"]),
                recommended_action=str(cached_dict["recommended_action"]),
                provider_name=self.provider.provider_name,
                cached=True,
            )

        prompt = build_wirebond_review_prompt(context)
        try:
            parsed = self.provider.analyze_image(img_bytes, mime, prompt, context)
            used_provider = self.provider.provider_name
            self.cache.put(key, parsed)
        except Exception as exc:
            print(
                f"    [VLM Fallback] {unit_id} live API failed after retries ({exc}); "
                "using heuristic fallback so batch continues."
            )
            parsed = self._fallback.analyze_image(img_bytes, mime, prompt, context)
            used_provider = f"{self.provider.provider_name}(fallback)"

        raw_cls = str(parsed.get("refined_defect_class", "unknown"))
        norm_cls = "good" if raw_cls.strip().lower() == "good" else canonicalize_defect_name(raw_cls)
        return VLMReviewResult(
            unit_id=unit_id,
            is_real_defect=bool(parsed.get("is_real_defect", True)),
            final_verdict="NG" if parsed.get("final_verdict") == "NG" else "OK",
            refined_defect_class=norm_cls,
            severity=parsed.get("severity", "MAJOR"),
            false_alarm_type=str(parsed.get("false_alarm_type", "none")),
            visual_evidence=str(parsed.get("visual_evidence", "")),
            suspected_process_cause=str(parsed.get("suspected_process_cause", "")),
            recommended_action=str(parsed.get("recommended_action", "")),
            provider_name=used_provider,
            cached=False,
        )
