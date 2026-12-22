"""Configuration schema and YAML/environment loader."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import secrets
import shlex
import socket
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from ipaddress import IPv4Address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from keystone_perception.config import (
    DEFAULT_VISION_MODEL,
    camera_allowed,
    normalize_camera_id,
)
from keystone_perception.config import VisionConfig as PerceptionVisionConfig
from yarl import URL

from .brand import DEFAULT_HOSTNAME, env_var
from .homebrew import resolve_tool
from .hw_probe import DEFAULT_VAAPI_DEVICE
from .peer_networks import normalize_trusted_peers

LOG = logging.getLogger(__name__)


def _normalize_allowed_cameras(raw: Any, key: str) -> list[str]:
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, list):
        raise ValueError(f"{key} must be a list or comma-separated string (got {raw!r})")
    cameras_by_id: dict[str, str] = {}
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"{key} has invalid camera ID {value!r}")
        camera_id = str(value).strip()
        if camera_id:
            cameras_by_id.setdefault(normalize_camera_id(camera_id), camera_id)
    return list(cameras_by_id.values())


def detect_local_ip(target_host: str = "192.168.1.1") -> str:
    """Best-effort detection of the LAN IPv4 address used to reach the controller."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((target_host, 7442))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


# IEEE-registered Ubiquiti OUI prefixes accepted by UniFi Protect 7.4.118+
# for AI Key (aiprocessor) and AI Port (aiport) devices.
UBIQUITI_MAC_PREFIXES: frozenset[str] = frozenset(
    {
        "00156D", "002722", "0418D6", "0CEA14", "18E829", "1C0B8B", "1C6A1B", "245A4C",
        "24A43C", "28704E", "2CE5BD", "44D9E7", "58D61F", "602232", "682E3C", "687251",
        "68D79A", "6C63F8", "70A741", "7483C2", "74ACB9", "74F92C", "74FA29", "784558",
        "788A20", "802AA8", "847848", "8C3066", "8CEDE1", "9041B2", "942A6F", "9C05D6",
        "A4F8FF", "A89C6C", "AC8BA9", "B4FBE4", "CC35D9", "D021F9", "D489C1", "D8B370",
        "D8C262", "DC9FDB", "E063DA", "E43883", "F09FC2", "F492BF", "F4E2C6", "FCECDA",
    }
)
_UBIQUITI_MAC_PREFIX_LIST: tuple[str, ...] = tuple(sorted(UBIQUITI_MAC_PREFIXES))


def is_ubiquiti_mac(mac: str) -> bool:
    """Return True if ``mac`` (or its factory equivalent without bit 0x02) has a Ubiquiti OUI."""
    try:
        normalized = normalize_mac(mac)
    except ValueError:
        return False
    factory_first = int(normalized[:2], 16) & ~0x02
    return f"{factory_first:02X}{normalized[2:6]}" in UBIQUITI_MAC_PREFIXES


def non_ubiquiti_mac_hint(
    mac: str, *, configured_mac: str, config_key: str, state_dir: Path, target: str
) -> str:
    """Return an actionable hint when Protect 7.4.118+ refuses a non-Ubiquiti MAC."""
    if is_ubiquiti_mac(mac):
        return ""
    reset_cmd = f"keystone reset-adoption --state-dir {shlex.quote(str(state_dir))} --target {target} --yes"
    docs_hint = " (see https://keystone.armstr.ng/docs/troubleshooting/#protect-7-4-118-mac)"
    if configured_mac:
        return (
            f" — Protect 7.4.118+ refuses non-Ubiquiti MAC prefixes ({config_key}={mac}); "
            f"update {config_key} to a Ubiquiti OUI MAC (or clear {config_key} and run '{reset_cmd}'), "
            f"then restart Keystone to re-adopt in Protect{docs_hint}"
        )
    return (
        f" — Protect 7.4.118+ refuses non-Ubiquiti MAC prefixes (MAC={mac}); "
        f"stop Keystone, run '{reset_cmd}', restart, and re-adopt in Protect{docs_hint}"
    )


def generate_unicast_mac() -> str:
    """Generate a unicast MAC with a Ubiquiti OUI prefix (12 uppercase hex chars, no separators)."""
    prefix = secrets.choice(_UBIQUITI_MAC_PREFIX_LIST)
    return prefix + secrets.token_bytes(3).hex().upper()


def normalize_mac(mac: str) -> str:
    cleaned = mac.replace(":", "").replace("-", "").strip().upper()
    if len(cleaned) != 12 or any(c not in "0123456789ABCDEF" for c in cleaned):
        raise ValueError(f"Invalid MAC address: {mac!r}")
    if int(cleaned[:2], 16) & 1:
        raise ValueError(f"MAC address must be unicast: {mac!r}")
    return cleaned


CONTROL_PROFILES = ("device-service", "ucp4")
PROTECT_API_PORT = 443
AIPORT_OBJECT_TYPES = ("person", "animal", "package", "vehicle", "licensePlate")
DEFAULT_THUMBNAIL_PRIORITY = ("person", "animal", "package", "vehicle")
# Protect 7.3.74+ runRetroactiveProcessing dispatches min(remaining, 50 * aiprocessors -
# UI_TASK_NUM) multipleImages jobs per batch and waits 10s whenever that budget is <= 0.
PROTECT_RETRO_BUDGET_PER_PROCESSOR = 50


@dataclass
class ControllerConfig:
    host: str = "192.168.1.1"
    control_port: int = 7442
    search_port: int = 7443
    media_port: int = 7444
    control_profile: str = "device-service"  # "device-service" (Protect 7.3+) or "ucp4"
    control_fingerprint: str = ""
    search_fingerprint: str = ""
    auto_pin_tls: bool = True  # Trust-on-first-use if fingerprint not pinned yet
    trusted_peers: list[str] = field(default_factory=list)
    api_key: str = field(default="", repr=False)  # Optional Protect integration API key for camera names
    api_fingerprint: str = ""  # UniFi OS HTTPS (443) can use a different cert from Protect


@dataclass
class DeviceConfig:
    enabled: bool = True  # Set false for standalone AI-Port-only instances (no AI Key or PostgreSQL)
    hostname: str = DEFAULT_HOSTNAME
    model: str = "UP-AI-KEY"
    sysid: str = "0xa5f0"
    firmware_version: str = "2.2.8"
    mac: str = ""  # Auto-generated and persisted in state_dir if blank
    advertise_ip: str = ""  # Auto-detected toward controller.host if blank
    bind_host: str = "0.0.0.0"
    mgmt_port: int = 8080
    mgmt_use_tls: bool = True
    discovery_enabled: bool = True
    discovery_port: int = 10001
    discovery_controller_port: int = 0  # Optional cross-VLAN Protect UDP discovery port (from ss -ulpn)
    username: str = "ubnt"
    password: str = "ubnt"  # Factory enrollment password; Protect rotates on adoption
    sync_postgres_password: bool = False  # Sync rotated password to local PG 'unifi-protect' role
    psql_path: str = ""  # Optional override for the PostgreSQL client executable
    postgres_admin_url: str = ""  # Optional libpq DSN for psql sync (e.g. Docker Compose pgvector)


@dataclass
class VisionConfig(PerceptionVisionConfig):
    """``vision:`` settings: the shared caption settings plus Keystone's scheduling options."""

    # Providers: those of keystone_perception plus "openvino" (built-in local model).
    # openvino models: qwen3-vl-2b | qwen3-vl-4b | qwen3-vl-8b, or a model folder.
    max_concurrency: int = 1
    process_past_deadline: bool = True
    cross_camera_context_seconds: int = 90  # 0 disables cross-camera context sharing
    cross_camera_min_similarity: float = 0.62
    cross_camera_relaxed_similarity: float = 0.35  # Cross-view / lighting-shift floor for VLM-verified context
    cross_camera_max_sightings: int = 3  # Max chronological cross-camera sightings injected into the prompt
    caption_object_types: list[str] = field(default_factory=list)
    # provider openvino only: device ("" = acceleration.openvino_device), where models are kept
    # (default <state_dir>/models/vision) and whether a missing model is downloaded on first use.
    device: str = ""
    model_dir: str = ""
    auto_download: bool = True


@dataclass
class AccelerationConfig:
    """Hardware acceleration for ONNX inference and AI Port video decode."""

    provider: str = "auto"  # "auto" | "cpu" | "openvino" | "coreml" | "cuda" | "migraphx"
    cpu_models: list[str] = field(default_factory=list)  # Per-model overrides by inference label
    npu_models: dict[str, str] = field(default_factory=dict)  # Inference label -> .hef/.dxnn file or URL
    npu_token: str = field(default="", repr=False)  # Bearer token for http:// entries in npu_models
    openvino_device: str = "AUTO:GPU,CPU"  # "GPU" | "NPU" | "CPU" | "AUTO:GPU,CPU" | "AUTO:NPU,GPU,CPU"
    openvino_cache_dir: str = ""  # Defaults to <state_dir>/ov_cache
    openvino_precision: str = "FP16"  # "FP16" | "FP32" | "ACCURACY" (applied on GPU/NPU)
    # Pass OpenVINO's GPU_ENABLE_LARGE_ALLOCATIONS=YES on GPU sessions so OpenCL USM
    # buffers bypass Intel NEO's 16 MiB device USM pool, preventing xe CCS page-fault
    # CAT errors on Intel Xe2/Xe3 GPUs. Ignored on CPU/NPU-only configs.
    openvino_gpu_large_allocations: bool = True
    # Who runs ONNX models on an OpenVINO GPU: "onnxruntime" (onnxruntime-openvino's bundled
    # OpenVINO), "openvino" (the openvino package, the one the OpenVINO caption model uses) or
    # "auto" (openvino when vision.provider is openvino, so one GPU plugin drives the GPU).
    openvino_onnx_backend: str = "auto"
    coreml_compute_units: str = "CPUAndNeuralEngine"
    coreml_model_format: str = "MLProgram"
    coreml_cache_dir: str = ""  # Defaults to <state_dir>/coreml_cache
    migraphx_precision: str = "FP32"  # "FP16" | "FP32"
    migraphx_cache_dir: str = ""  # Defaults to <state_dir>/migraphx_cache
    ffmpeg_hwaccel: str = "auto"  # "none" | "auto" | "vaapi" | "videotoolbox"
    ffmpeg_device: str = DEFAULT_VAAPI_DEVICE
    ffmpeg_transcode: str = "auto"
    ffmpeg_transcode_rc_mode: str = "bitrate"
    ffmpeg_transcode_qp: int = 26
    # When the GPU context is lost (e.g. an Intel xe engine reset), exit so systemd/Docker
    # restart Keystone with a fresh one. After gpu_loss_max_restarts such restarts within
    # gpu_loss_window_minutes, start on the CPU instead to avoid a restart loop.
    restart_on_gpu_loss: bool = True
    gpu_loss_max_restarts: int = 3
    gpu_loss_window_minutes: int = 30
    enabled: bool = True


MAX_CAMERA_FACE_SCAN_ROTATIONS = 4


def normalize_face_scan_rotations(
    raw: Any, *, field_name: str = "face_scan_rotations"
) -> list[int]:
    """Normalize clockwise face-scan rotation angles (degrees in -180..180, excluding 0)."""
    if raw is None:
        return []
    items = [raw] if isinstance(raw, int) and not isinstance(raw, bool) else raw
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of integer degrees between -180 and 180")
    normalized: list[int] = []
    seen_mod: set[int] = set()
    for value in items:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"{field_name} entries must be integers between -180 and 180 (got {value!r})"
            )
        if not -180 <= value <= 180:
            raise ValueError(f"{field_name} angles must be between -180 and 180 (got {value})")
        mod = value % 360
        if mod == 0 or mod in seen_mod:
            continue
        seen_mod.add(mod)
        normalized.append(180 if value == -180 else value)
    if len(normalized) > MAX_CAMERA_FACE_SCAN_ROTATIONS:
        raise ValueError(
            f"{field_name} accepts at most {MAX_CAMERA_FACE_SCAN_ROTATIONS} angles "
            f"(got {len(normalized)})"
        )
    return normalized


CAMERA_CONFIDENCE_THRESHOLD_TYPES: tuple[str, ...] = ("person", "vehicle", "animal")


def _parse_camera_float(
    raw: Any, *, field_name: str, lo: float, hi: float
) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be between {lo:g} and {hi:g} (got {raw!r})")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be between {lo:g} and {hi:g} (got {raw!r})"
        ) from exc
    if not math.isfinite(val) or not lo <= val <= hi:
        raise ValueError(f"{field_name} must be between {lo:g} and {hi:g} (got {raw!r})")
    return val


def _parse_camera_confidence_threshold(
    raw: Any, *, field_name: str
) -> float | dict[str, float] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        if not raw:
            raise ValueError(
                f"{field_name} mapping must not be empty; valid keys: {CAMERA_CONFIDENCE_THRESHOLD_TYPES}"
            )
        parsed: dict[str, float] = {}
        for key, value in raw.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{field_name} keys must be one of {CAMERA_CONFIDENCE_THRESHOLD_TYPES} (got {key!r})"
                )
            norm = key.strip().lower()
            if norm not in CAMERA_CONFIDENCE_THRESHOLD_TYPES:
                raise ValueError(
                    f"{field_name} keys must be one of {CAMERA_CONFIDENCE_THRESHOLD_TYPES} (got {key!r})"
                )
            if norm in parsed:
                raise ValueError(f"{field_name} has duplicate key {norm!r}")
            if value is None:
                raise ValueError(
                    f"{field_name}.{norm} must be between 0.05 and 0.99 (got None)"
                )
            val = _parse_camera_float(
                value, field_name=f"{field_name}.{norm}", lo=0.05, hi=0.99
            )
            assert val is not None
            parsed[norm] = val
        return parsed
    return _parse_camera_float(raw, field_name=field_name, lo=0.05, hi=0.99)


@dataclass
class CameraContextConfig:
    name: str = ""
    hint: str = ""
    face_scan_rotations: list[int] = field(default_factory=list)
    confidence_threshold: float | dict[str, float] | None = None
    substream_discovery: bool | None = None


def lookup_camera_config(
    cameras: Mapping[str, CameraContextConfig],
    camera_id: str,
) -> CameraContextConfig | None:
    """Look up a camera entry by exact key first, then normalized Protect ID or MAC."""
    if not cameras or not camera_id:
        return None
    entry = cameras.get(camera_id)
    if entry is not None:
        return entry
    norm = normalize_camera_id(camera_id)
    for key, entry in cameras.items():
        if normalize_camera_id(key) == norm:
            return entry
    return None


@dataclass
class EmbeddingsConfig:
    enabled: bool = True
    backend: str = "clip"  # "clip" (CLIP ViT-L/14 ONNX, 768-dim) or "ollama" (nomic-embed-text)
    model: str = "openai-vit-l-14"
    model_dir: str = ""  # Defaults to the profile's directory under <state_dir>/models
    auto_download: bool = True
    hf_repo: str = ""  # Defaults to the selected model profile's repository
    # CLIP ONNX weights: fp32 (default) | int8 (recommended for 2-4 GiB hosts) | fp16 | uint8 | q4 | q4f16
    quantization: str = "fp32"
    coreai_vision_model: str = ""  # Optional ViT-L/14 .aimodel package on Apple Silicon
    coreai_python: str = ""  # Optional separate Python environment with coreai-core
    lazy_text_model: bool = True  # Load the CLIP text encoder on the first text query, not at startup
    text_model_idle_unload_seconds: int = 0  # >0 unloads the idle text encoder again (lazy mode only)
    threads: int = 4
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "nomic-embed-text"
    # Opt-in: lets Protect 7.3.74+ backfill Find Anything embeddings for historical events.
    retroactive_processing: bool = False
    # Target max queued retroactive (multipleImages) jobs. The default holds one full Protect batch.
    retroactive_max_queued: int = PROTECT_RETRO_BUDGET_PER_PROCESSOR
    # Optional pause after each retroactive event so low-power hosts keep CPU headroom.
    retroactive_batch_delay_ms: int = 0
    reverification: bool = True
    max_objects_per_event: int = 8


@dataclass
class SearchOllamaConfig:
    base_url: str = ""
    model: str = ""


@dataclass
class SearchTranslationConfig:
    enabled: bool = False
    backend: str = "dictionary"
    fallback_to_original: bool = True
    timeout_seconds: float = 5.0
    cache_size: int = 256
    ollama: SearchOllamaConfig = field(default_factory=SearchOllamaConfig)


@dataclass
class SearchConfig:
    language: str = "en"
    auto_default_language: str = "en"
    translation: SearchTranslationConfig = field(default_factory=SearchTranslationConfig)

    @property
    def uses_ollama(self) -> bool:
        return self.language != "en" and self.translation.enabled and self.translation.backend == "ollama"


@dataclass
class AnimalReidConfig:
    enabled: bool | None = None
    review_days: int = 30
    review_limit: int = 500
    shadow: bool = False
    min_similarity: float | None = None
    min_margin: float | None = None
    single_min_similarity: float | None = None


@dataclass
class FacesConfig:
    """Local face detection and recognition against a known-faces gallery."""

    enabled: bool = False
    gallery_dir: str = ""  # Defaults to <state_dir>/faces (<gallery_dir>/<Person Name>/*.jpg)
    model_dir: str = ""  # Defaults to <state_dir>/models/face
    auto_download: bool = True
    detector: str = "scrfd_2.5g"  # scrfd_2.5g | scrfd_500m | yunet
    recognizer: str = "w600k_r50"  # w600k_r50 | w600k_mbf | sface
    threads: int = 2
    det_size: int = 640
    min_det_score: float = 0.6
    min_face_px: int = 40  # Minimum face box short side (source pixels) to attempt matching
    min_reference_face_px: int = 64
    min_sharpness: float = 15.0  # Laplacian variance of the native-resolution face crop
    max_yaw: float = 0.75  # Reject near-profile faces (0 = frontal)
    min_similarity: float = 0.45  # Combined (top-k mean + centroid)/2 cosine score
    min_margin: float = 0.10  # Required gap to the runner-up identity
    top_k: int = 3
    max_faces_per_frame: int = 8
    max_frames: int = 6  # Frames scanned per event (Protect thumbnails first, then VLM frames)
    frame_max_side: int = 2560  # Decode frames at up to this size (no upscaling) when enabled
    refresh_interval_seconds: float = 60.0
    propagate: bool = True
    propagation_seconds: int = 90
    propagation_min_similarity: float = 0.85  # CLIP person-crop similarity to inherit a name (fail-safe)
    propagation_min_margin: float = 0.05
    propagation_companion_min_similarity: float = 0.40  # Companion-object CLIP floor when unambiguous
    # Native UniFi Protect Face Recognition: AI Key supportFaceRecognition (legacy G4/G5 cameras)
    # and AI Port "face" smart detections (paired ONVIF cameras), sharing the same SCRFD + ArcFace
    # models. Works with an empty gallery: Protect's own Known Faces UI manages the names.
    native_protect: bool = True


@dataclass
class EnhanceConfig:
    """Protect Face Image Enhancement (``enhanceImage``) served locally."""

    enabled: bool = False
    backend: str = "gfpgan"  # "gfpgan" (GFPGAN v1.4 ONNX, ~340 MB) | "pillow" (zero-download)
    model_dir: str = ""  # Defaults to <state_dir>/models/gfpgan
    auto_download: bool = True
    preload: bool = False  # Load the model at startup instead of on the first enhanceImage
    threads: int = 2
    max_output_side: int = 512  # Long side of the JPEG stored in Protect's enhancedImages
    jpeg_quality: int = 92
    idle_unload_seconds: int = 300  # 0 keeps the model resident once loaded
    allowed_cameras: list[str] = field(default_factory=list)

    def allows_camera(self, camera_id: str | None) -> bool:
        return camera_allowed(self.allowed_cameras, camera_id)


@dataclass
class SttConfig:
    """Native Protect Speech-to-Text (featureFlag supportTts / speechToText command)."""

    enabled: bool = False  # Off by default: avoids surprise model downloads and RAM use
    backend: str = "onnx"  # "onnx" | "openvino" (native GPU) | "openai" (/v1/audio/transcriptions)
    model: str = "whisper-base"  # onnx: whisper-tiny | whisper-base | whisper-small; openai: server model id
    quantization: str = "int8"  # onnx only: int8 (default, ~77 MB for base) | fp32
    model_dir: str = ""  # Defaults to <state_dir>/models/<model> for ONNX; required for OpenVINO
    auto_download: bool = True
    language: str = ""  # "" / "auto" = detect per 30 s window, or an ISO code such as "en"
    threads: int = 2
    base_url: str = ""  # openai backend, e.g. http://127.0.0.1:8000/v1
    api_key: str = ""
    timeout_seconds: float = 90.0
    max_audio_seconds: float = 120.0
    cuda_encoder: bool = False  # Requires fp32 and acceleration.provider: cuda
    window_seconds: float = 0.0  # openai only: JSON text with approximate window timestamps
    allowed_cameras: list[str] = field(default_factory=list)

    def allows_camera(self, camera_id: str | None) -> bool:
        return camera_allowed(self.allowed_cameras, camera_id)


@dataclass
class LprConfig:
    """Local license plate recognition (YOLOX plate detector + fast-plate-ocr) for native Protect LPR."""

    enabled: bool = False  # Off by default: avoids surprise model downloads (~25 MB) and CPU use
    native_protect: bool = True  # Advertise supportLicensePlateRecognition / AI Port "licensePlate"
    detector: str = "yolox_tiny"  # yolox_tiny (open-lpr, 20 MB) | yolox_s (Autolane US plates, 36 MB)
    ocr_model: str = "cct_s_v2"  # cct_s_v2 (5 MB) | cct_xs_v2 (3 MB) fast-plate-ocr global models
    model_dir: str = ""  # Defaults to <state_dir>/models/lpr
    auto_download: bool = True
    threads: int = 2
    min_det_score: float = 0.45
    min_ocr_confidence: float = 0.65
    min_plate_chars: int = 3
    max_plate_chars: int = 10
    min_plate_px: int = 24  # Minimum plate box short side (source pixels)
    max_frames: int = 6  # Frames scanned per AI Key event
    stationary_cooldown_seconds: int = 3600  # AI Key only; 0 disables suppression
    # Plate formats used to fix look-alike characters (0/O, 1/I, 8/B ...): us, de
    plate_formats: list[str] = field(default_factory=lambda: ["us"])
    reader: str = "local"  # AI Key only
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = ""
    openai_api_key: str = field(default="", repr=False)
    openai_max_crops: int = 3
    openai_timeout_seconds: float = 20.0


@dataclass
class NotifierConfig:
    webhook_url: str = ""
    webhook_headers: dict[str, str] = field(default_factory=dict)
    mqtt_host: str = ""
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_topic_prefix: str = "keystone"


@dataclass
class WebConfig:
    enabled: bool = True
    bind_host: str = "127.0.0.1"
    port: int = 8088
    allowed_clients: list[str] = field(default_factory=list)  # Empty allows any client
    external_origin: str = ""
    external_origins: list[str] = field(default_factory=list)


MIN_ANALYZE_WIDTH = 320


DEFAULT_AUDIO_VAD_MIN_DBFS = -45.0
DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD = 0.20
DEFAULT_AUDIO_ALARMS_MIN_DBFS = -42.0


@dataclass(frozen=True)
class OnvifMotionSource:
    events_url: str
    username: str = ""
    password_env: str = ""
    source_token: str = ""

    def __post_init__(self) -> None:
        from .onvif_events import onvif_endpoint_url

        if not all(isinstance(v, str) for v in (
            self.events_url, self.username, self.password_env, self.source_token
        )):
            raise ValueError("ONVIF motion source fields must be strings")
        onvif_endpoint_url(self.events_url)
        if self.password_env and (
            not self.username or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.password_env)
        ):
            raise ValueError("password_env requires a username and an environment variable name")


@dataclass
class AiPortConfig:
    enabled: bool = False
    hostname: str = f"{DEFAULT_HOSTNAME}-aiport"
    model: str = "UP AI PORT X"  # Supports up to 10x 1080p ONVIF cameras (3.0 capacity pts)
    sysid: str = "0xa5f5"
    firmware_version: str = "5.0.0"
    mac: str = ""  # Auto-generated and persisted under <state_dir>/aiport if blank
    bind_host: str = ""  # Optional dedicated bind IP for :443 (defaults to device.bind_host)
    advertise_ip: str = ""  # Optional dedicated LAN IP advertised to Protect (defaults to device.advertise_ip)
    mgmt_port: int = 443
    mgmt_use_tls: bool = True
    # Pull paired UniFi cameras (UiStreamControl) from Protect's RTSPS restream on TCP 7441
    # instead of plain RTSP on 7447. Protect serves the same stream token on both.
    restream_tls: bool = False
    username: str = "ubnt"
    password: str = "ubnt"
    detector_variant: str = "yolox_m"  # "yolox_tiny" (416px) | "yolox_s"/"yolox_m"/"yolox_l" (640px)
    detector_model_dir: str = ""  # Defaults to <state_dir>/models/yolox
    detector_auto_download: bool = True
    detector_threads: int = 2
    detect_fps: float = 1.0
    camera_clock: str = ""  # Experimental: ALL or one Protect camera device ID
    camera_motion_events: str = "off"
    onvif_motion_sources: dict[str, OnvifMotionSource] = field(default_factory=dict)
    analyze_max_width: int = 960  # Analyzer frame width cap (never upscales); min 320
    # Width of the frames smart-detection snapshots are cropped from (never upscales). Above
    # analyze_max_width, ffmpeg also emits frames at this width; at or below it (or 0), snapshots
    # use the analyzer frames.
    snapshot_max_width: int = 1920
    # Snapshot-resolution crops scanned per analyzed frame around small unexplained foreground
    # motion (0 = off, max 4). Each crop costs one extra YOLOX inference.
    motion_crops: int = 0
    # Protect object types kept from motion crops (default: ["animal"]; allowed: animal, person, vehicle).
    motion_crop_types: list[str] = field(default_factory=lambda: ["animal"])
    # When motion_crops > 0 and "animal" is active, also classify small unexplained foreground
    # motion blobs with the shared CLIP encoder to catch wildlife COCO YOLOX misses (e.g. squirrels).
    motion_crop_clip_animals: bool = True
    motion_threshold: float = 1.8
    confidence_threshold: float = 0.55
    leave_grace_seconds: float = 3.5
    reentry_seconds: float = 0.0
    thumbnail_priority: list[str] = field(default_factory=lambda: list(DEFAULT_THUMBNAIL_PRIORITY))
    stationary_timeout_seconds: float = 12.0
    # Speech detection (Protect alrmSpeak / EventSmartAudio) via Silero VAD. Costs nothing until
    # Protect enables speech detection for an audio-capable camera (enableAlrmSpeak=1).
    audio_vad_enabled: bool = True
    audio_vad_model_dir: str = ""  # Defaults to <state_dir>/models/silero-vad
    audio_vad_auto_download: bool = True
    audio_vad_threads: int = 1
    audio_vad_threshold: float = 0.55
    audio_vad_min_speech_ms: int = 600
    audio_vad_hangover_ms: int = 2000
    audio_vad_max_event_seconds: float = 90.0
    audio_vad_min_dbfs: float = DEFAULT_AUDIO_VAD_MIN_DBFS
    audio_vad_yamnet_verify: bool = True  # Confirm Silero VAD candidates with YAMNet (rejects birds/animals)
    audio_vad_yamnet_threshold: float = DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD
    # Smart Audio alarm classification (the other 8 Protect alrm* types) via Apache-2.0 YAMNet ONNX.
    # Lazy-loaded only when Protect enables at least one non-speech audio alarm on an audio camera.
    audio_alarms_enabled: bool = True
    audio_alarms_model_dir: str = ""  # Defaults to <state_dir>/models/yamnet
    audio_alarms_auto_download: bool = True
    audio_alarms_threads: int = 1
    audio_alarms_threshold: float = 0.35
    audio_alarms_hop_ms: int = 480
    audio_alarms_hangover_ms: int = 3500
    audio_alarms_cooldown_ms: int = 5000
    audio_alarms_max_event_seconds: float = 90.0
    audio_alarms_min_dbfs: float = DEFAULT_AUDIO_ALARMS_MIN_DBFS
    # Initial FLV audio header wait before falling back to video-only (retried on reconnect).
    flv_audio_header_timeout: float = 15.0
    # Query ONVIF Media GetProfiles/GetStreamUri so Protect video2/video3 use a native H.264 substream.
    substream_discovery: bool = True
    # Optional CLIP check before a YOLOX animal candidate reaches the smart-event tracker.
    animal_clip_verify: bool = False
    animal_clip_min_margin: float = -0.02
    animal_clip_timeout_seconds: float = 2.0
    animal_clip_cache_seconds: float = 8.0
    animal_clip_positive_prompts: list[str] = field(default_factory=lambda: [
        "a photo of a dog", "a photo of a domestic cat", "a photo of a bird", "a photo of a horse",
        "a photo of a sheep", "a photo of a cow", "a photo of a bear",
    ])
    animal_clip_negative_prompts: list[str] = field(default_factory=lambda: [
        "a photo of a person wearing a coat", "a photo of a person walking", "a photo of a person's legs and shoes",
        "a photo of a bag or a suitcase", "a photo of a piece of clothing", "a photo of furniture",
        "a photo of an empty hallway", "a photo of an empty floor", "a photo of a vehicle",
    ])
    # Package detection (Protect "package" + "packageMaincam") via Apache-2.0 D-FINE Small
    # Objects365 ONNX + optional CLIP zero-shot verification. Lazy: nothing downloads or loads
    # until Protect enables "package" on at least one paired camera.
    package_enabled: bool = True
    package_quantization: str = "int8"  # int8 (~11 MB, default) | fp16 (~21 MB) | fp32 (~42 MB)
    package_model_dir: str = ""  # Defaults to <state_dir>/models/dfine-package
    package_auto_download: bool = True
    package_confidence_threshold: float = 0.45
    package_clip_verify: bool = True
    package_clip_min_margin: float = 0.02
    package_scan_interval_seconds: float = 2.0
    package_threads: int = 2


@dataclass
class Config:
    state_dir: Path = Path("./state")
    ffmpeg_path: str = ""
    log_level: str = "INFO"
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    aiport: AiPortConfig = field(default_factory=AiPortConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    acceleration: AccelerationConfig = field(default_factory=AccelerationConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    animal_reid: AnimalReidConfig = field(default_factory=AnimalReidConfig)
    faces: FacesConfig = field(default_factory=FacesConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    lpr: LprConfig = field(default_factory=LprConfig)
    notifier: NotifierConfig = field(default_factory=NotifierConfig)
    web: WebConfig = field(default_factory=WebConfig)
    cameras: dict[str, CameraContextConfig] = field(default_factory=dict)
    vehicles: dict[str, str] = field(default_factory=dict)
    max_video_duration_ms: int = 120_000
    caption_window_ms: int = 15_000
    max_queue_size: int = 64
    search: SearchConfig = field(default_factory=SearchConfig)

    @property
    def effective_aiport_bind_host(self) -> str:
        """Bind address for the AI Port HTTPS listener (falls back to device.bind_host)."""
        return (self.aiport.bind_host or self.device.bind_host).strip()

    @property
    def effective_aiport_advertise_ip(self) -> str:
        """LAN IP advertised to Protect for the AI Port (falls back to device.advertise_ip)."""
        return (self.aiport.advertise_ip or self.device.advertise_ip).strip()

    def resolve_defaults(self) -> Config:
        if isinstance(self.device.enabled, str):
            self.device.enabled = _as_bool(self.device.enabled)
        if isinstance(self.aiport.enabled, str):
            self.aiport.enabled = _as_bool(self.aiport.enabled)
        if not self.device.enabled and not self.aiport.enabled:
            raise ValueError("At least one of device.enabled or aiport.enabled must be true")
        self.state_dir = Path(self.state_dir).expanduser().resolve()
        if not self.ffmpeg_path:
            self.ffmpeg_path = resolve_tool("ffmpeg") or "/usr/bin/ffmpeg"
        if not self.device.advertise_ip:
            self.device.advertise_ip = detect_local_ip(self.controller.host)
        if self.device.mac:
            self.device.mac = normalize_mac(self.device.mac)
        if self.aiport.mac:
            self.aiport.mac = normalize_mac(self.aiport.mac)
        disc_ctrl_port = int(self.device.discovery_controller_port or 0)
        if not 0 <= disc_ctrl_port <= 65535:
            raise ValueError(
                f"device.discovery_controller_port must be between 0 and 65535 (got {disc_ctrl_port})"
            )
        self.device.discovery_controller_port = disc_ctrl_port
        if not self.aiport.detector_model_dir:
            self.aiport.detector_model_dir = str(self.state_dir / "models" / "yolox")
        if not self.aiport.audio_vad_model_dir:
            self.aiport.audio_vad_model_dir = str(self.state_dir / "models" / "silero-vad")
        if not self.aiport.audio_alarms_model_dir:
            self.aiport.audio_alarms_model_dir = str(self.state_dir / "models" / "yamnet")
        if not self.aiport.package_model_dir:
            self.aiport.package_model_dir = str(self.state_dir / "models" / "dfine-package")
        if not self.faces.gallery_dir:
            self.faces.gallery_dir = str(self.state_dir / "faces")
        if not self.faces.model_dir:
            self.faces.model_dir = str(self.state_dir / "models" / "face")
        if not self.enhance.model_dir:
            self.enhance.model_dir = str(self.state_dir / "models" / "gfpgan")
        if not self.vision.model_dir:
            self.vision.model_dir = str(self.state_dir / "models" / "vision")
        if not self.acceleration.openvino_cache_dir:
            self.acceleration.openvino_cache_dir = str(self.state_dir / "ov_cache")
        self.validate_controller()
        self.validate_web()
        self.validate_acceleration()
        self.validate_vision()
        if self.acceleration.openvino_onnx_backend == "auto":
            # Two OpenVINO GPU plugins in one process can crash the caption model (see ort_runtime).
            # Only the AI Key starts a caption client, so an AI-Port-only instance keeps ONNX Runtime.
            captions = self.device.enabled and self.vision.provider == "openvino"
            self.acceleration.openvino_onnx_backend = "openvino" if captions else "onnxruntime"
        self.validate_cameras()
        self.validate_search()
        self.validate_resource_tuning()
        self.validate_stt()
        self.validate_lpr()
        if not self.lpr.model_dir:
            self.lpr.model_dir = str(self.state_dir / "models" / "lpr")
        if not self.stt.model_dir and self.stt.backend == "onnx":
            self.stt.model_dir = str(self.state_dir / "models" / self.stt.model)
        return self

    def validate_controller(self) -> None:
        """Normalize and validate controller.* settings."""
        profile = (self.controller.control_profile or "device-service").strip().lower()
        if profile not in CONTROL_PROFILES:
            raise ValueError(
                f"controller.control_profile must be one of {CONTROL_PROFILES} "
                f"(got {self.controller.control_profile!r})"
            )
        self.controller.control_profile = profile
        try:
            self.controller.trusted_peers = normalize_trusted_peers(self.controller.trusted_peers)
        except ValueError as exc:
            raise ValueError(f"controller.trusted_peers: {exc}") from exc

    def validate_cameras(self) -> None:
        """Normalize and validate per-camera settings under cameras.*."""
        for key, entry in self.cameras.items():
            entry.face_scan_rotations = normalize_face_scan_rotations(
                entry.face_scan_rotations,
                field_name=f"cameras.{key}.face_scan_rotations",
            )
            entry.confidence_threshold = _parse_camera_confidence_threshold(
                entry.confidence_threshold,
                field_name=f"cameras.{key}.confidence_threshold",
            )
            if isinstance(entry.substream_discovery, str) and entry.substream_discovery.strip().lower() in _BOOL_STRINGS:
                entry.substream_discovery = _as_bool(entry.substream_discovery)
            if entry.substream_discovery is not None and not isinstance(entry.substream_discovery, bool):
                raise ValueError(f"cameras.{key}.substream_discovery must be a boolean")

    def validate_web(self) -> None:
        """Validate the public dashboard origins and normalize allowed clients."""
        origin = self.web.external_origin
        if origin != "" and not _is_exact_origin(origin, legacy=True):
            raise ValueError("web.external_origin must be an exact HTTPS origin, e.g. https://dashboard.example")

        origins = self.web.external_origins
        if not isinstance(origins, list) or any(not isinstance(entry, str) for entry in origins):
            raise ValueError("web.external_origins must be a list of exact origins")
        for index, entry in enumerate(origins):
            if not _is_exact_origin(entry):
                raise ValueError(
                    f"web.external_origins[{index}] must be an exact HTTP(S) origin, "
                    "e.g. http://192.0.2.10:8088 or https://dashboard.example"
                )
        self.web.external_origins = list(dict.fromkeys(origins))

        try:
            self.web.allowed_clients = normalize_trusted_peers(self.web.allowed_clients)
        except ValueError as exc:
            raise ValueError(f"web.allowed_clients: {exc}") from exc

    def validate_stt(self) -> None:
        """Normalize stt.* settings (raises ValueError on invalid values)."""
        from .stt import STT_BACKENDS, normalize_stt_model, normalize_stt_quantization

        stt = self.stt
        if isinstance(stt.enabled, str):
            stt.enabled = _as_bool(stt.enabled)
        if isinstance(stt.cuda_encoder, str):
            stt.cuda_encoder = _as_bool(stt.cuda_encoder)
        stt.backend = (stt.backend or "onnx").strip().lower()
        if stt.backend not in STT_BACKENDS:
            raise ValueError(f"stt.backend must be one of {STT_BACKENDS} (got {stt.backend!r})")
        if stt.backend == "onnx":
            stt.model = normalize_stt_model(stt.model)
            stt.quantization = normalize_stt_quantization(stt.quantization)
        elif stt.enabled and stt.backend == "openvino" and not stt.model_dir:
            raise ValueError("stt.model_dir is required when stt.backend is 'openvino'")
        elif stt.enabled and stt.backend == "openai" and not stt.base_url:
            raise ValueError("stt.base_url is required when stt.backend is 'openai'")
        stt.language = (stt.language or "").strip().lower()
        stt.threads = max(1, int(stt.threads))
        stt.timeout_seconds = float(stt.timeout_seconds)
        stt.max_audio_seconds = float(stt.max_audio_seconds)
        if stt.timeout_seconds <= 0 or stt.max_audio_seconds <= 0:
            raise ValueError("stt.timeout_seconds and stt.max_audio_seconds must be > 0")
        window_error = "stt.window_seconds must be 0 or between 1 and 30 seconds"
        try:
            stt.window_seconds = float(stt.window_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError(window_error) from exc
        if stt.window_seconds != 0 and not 1 <= stt.window_seconds <= 30:
            raise ValueError(window_error)
        stt.allowed_cameras = _normalize_allowed_cameras(stt.allowed_cameras, "stt.allowed_cameras")

    def validate_lpr(self) -> None:
        """Normalize lpr.* settings (raises ValueError on invalid values)."""
        from .lpr import normalize_detector, normalize_ocr_model, normalize_plate_formats

        lpr = self.lpr
        for key in ("enabled", "native_protect", "auto_download"):
            if isinstance(getattr(lpr, key), str):
                setattr(lpr, key, _as_bool(getattr(lpr, key)))
        lpr.detector = normalize_detector(lpr.detector)
        lpr.ocr_model = normalize_ocr_model(lpr.ocr_model)
        lpr.threads = int(lpr.threads)
        if not 1 <= lpr.threads <= 16:
            raise ValueError("lpr.threads must be between 1 and 16")
        lpr.min_det_score = float(lpr.min_det_score)
        if not 0.05 <= lpr.min_det_score <= 0.99:
            raise ValueError("lpr.min_det_score must be between 0.05 and 0.99")
        lpr.min_ocr_confidence = float(lpr.min_ocr_confidence)
        if not 0.05 <= lpr.min_ocr_confidence <= 0.99:
            raise ValueError("lpr.min_ocr_confidence must be between 0.05 and 0.99")
        lpr.min_plate_chars = int(lpr.min_plate_chars)
        lpr.max_plate_chars = int(lpr.max_plate_chars)
        if not 1 <= lpr.min_plate_chars <= lpr.max_plate_chars <= 10:
            raise ValueError("lpr.min_plate_chars/max_plate_chars must satisfy 1 <= min <= max <= 10")
        lpr.min_plate_px = int(lpr.min_plate_px)
        if not 8 <= lpr.min_plate_px <= 512:
            raise ValueError("lpr.min_plate_px must be between 8 and 512")
        lpr.max_frames = int(lpr.max_frames)
        if not 1 <= lpr.max_frames <= 32:
            raise ValueError("lpr.max_frames must be between 1 and 32")
        cooldown = lpr.stationary_cooldown_seconds
        if isinstance(cooldown, str):
            cooldown = int(cooldown)
        if isinstance(cooldown, bool) or cooldown < 0:
            raise ValueError("lpr.stationary_cooldown_seconds must be >= 0")
        lpr.stationary_cooldown_seconds = int(cooldown)
        lpr.plate_formats = normalize_plate_formats(lpr.plate_formats)
        lpr.reader = str(lpr.reader).strip().lower()
        if lpr.reader not in {"local", "openai"}:
            raise ValueError("lpr.reader must be 'local' or 'openai'")
        if lpr.enabled and lpr.reader == "openai":
            lpr.openai_model = str(lpr.openai_model or "").strip()
            lpr.openai_base_url = str(lpr.openai_base_url or "").strip()
            lpr.openai_api_key = str(lpr.openai_api_key or "").strip()
            lpr.openai_max_crops = int(lpr.openai_max_crops)
            lpr.openai_timeout_seconds = float(lpr.openai_timeout_seconds)
            if not lpr.openai_model or not lpr.openai_base_url:
                raise ValueError("lpr.openai_model and lpr.openai_base_url are required for the OpenAI plate reader")
            if lpr.openai_max_crops < 1:
                raise ValueError("lpr.openai_max_crops must be >= 1")
            if not math.isfinite(lpr.openai_timeout_seconds) or lpr.openai_timeout_seconds <= 0:
                raise ValueError("lpr.openai_timeout_seconds must be finite and > 0")

    def validate_resource_tuning(self) -> None:
        """Normalize and validate the low-RAM / CPU tuning knobs (raises ValueError)."""
        from .embedder import (
            CLIP_MODEL_SOURCES,
            LAION_CLIP_MODEL,
            normalize_clip_model,
            normalize_quantization,
        )

        emb = self.embeddings
        emb.backend = str(emb.backend or "clip").strip().lower()
        emb.model = normalize_clip_model(emb.model, backend=emb.backend)
        emb.quantization = normalize_quantization(emb.quantization, model=emb.model)
        default_repo = CLIP_MODEL_SOURCES[emb.model][0]
        emb.hf_repo = str(emb.hf_repo or "").strip() or default_repo
        if not emb.model_dir:
            dirname = "clip-vit-l-14-laion2b" if emb.model == LAION_CLIP_MODEL else "clip-vit-l-14"
            if emb.hf_repo != default_repo:
                repo_hash = hashlib.sha256(emb.hf_repo.encode("utf-8")).hexdigest()[:12]
                dirname = f"{dirname}-{repo_hash}"
            emb.model_dir = str(self.state_dir / "models" / dirname)
        coreai_model = str(self.embeddings.coreai_vision_model or "").strip()
        self.embeddings.coreai_vision_model = (
            str(Path(coreai_model).expanduser().resolve()) if coreai_model else ""
        )
        coreai_python = str(self.embeddings.coreai_python or "").strip()
        self.embeddings.coreai_python = (
            str(Path(coreai_python).expanduser().absolute()) if coreai_python else ""
        )
        if isinstance(self.embeddings.lazy_text_model, str):
            self.embeddings.lazy_text_model = _as_bool(self.embeddings.lazy_text_model)
        idle = int(self.embeddings.text_model_idle_unload_seconds or 0)
        if idle < 0:
            raise ValueError("embeddings.text_model_idle_unload_seconds must be >= 0")
        self.embeddings.text_model_idle_unload_seconds = idle
        if isinstance(self.embeddings.retroactive_processing, str):
            self.embeddings.retroactive_processing = _as_bool(
                self.embeddings.retroactive_processing
            )
        retro_cap = int(self.embeddings.retroactive_max_queued)
        if retro_cap < 1:
            raise ValueError("embeddings.retroactive_max_queued must be >= 1")
        self.embeddings.retroactive_max_queued = retro_cap
        retro_delay = int(self.embeddings.retroactive_batch_delay_ms or 0)
        if retro_delay < 0:
            raise ValueError("embeddings.retroactive_batch_delay_ms must be >= 0")
        self.embeddings.retroactive_batch_delay_ms = retro_delay
        width = int(self.aiport.analyze_max_width)
        if width < MIN_ANALYZE_WIDTH:
            raise ValueError(
                f"aiport.analyze_max_width must be >= {MIN_ANALYZE_WIDTH} (got {width})"
            )
        self.aiport.analyze_max_width = width - (width % 2)  # MJPEG/yuv420 needs even widths
        snapshot_width = int(self.aiport.snapshot_max_width or 0)
        if snapshot_width and snapshot_width < MIN_ANALYZE_WIDTH:
            raise ValueError(
                f"aiport.snapshot_max_width must be 0 or >= {MIN_ANALYZE_WIDTH} (got {snapshot_width})"
            )
        self.aiport.snapshot_max_width = snapshot_width - (snapshot_width % 2)
        reentry = float(self.aiport.reentry_seconds)
        if not 0 <= reentry <= 60:
            raise ValueError("aiport.reentry_seconds must be between 0 and 60")
        self.aiport.reentry_seconds = reentry
        raw_priority = self.aiport.thumbnail_priority
        if isinstance(raw_priority, str):
            raw_priority = _as_str_list(raw_priority)
        valid_types = ", ".join(AIPORT_OBJECT_TYPES)
        if not isinstance(raw_priority, list):
            raise ValueError(f"aiport.thumbnail_priority must be a list of object types: {valid_types}")
        types_by_name = {kind.lower(): kind for kind in AIPORT_OBJECT_TYPES}
        thumbnail_priority: list[str] = []
        for item in raw_priority:
            canonical = types_by_name.get(item.strip().lower()) if isinstance(item, str) else None
            if canonical is None:
                raise ValueError(f"aiport.thumbnail_priority entries must be one of {valid_types} (got {item!r})")
            if canonical not in thumbnail_priority:
                thumbnail_priority.append(canonical)
        self.aiport.thumbnail_priority = thumbnail_priority
        if isinstance(self.aiport.substream_discovery, str):
            self.aiport.substream_discovery = _as_bool(self.aiport.substream_discovery)
        if not isinstance(self.aiport.substream_discovery, bool):
            raise ValueError("aiport.substream_discovery must be a boolean")
        self.validate_aiport_audio()
        self.validate_aiport_animals()
        self.validate_aiport_package()
        self.validate_enhance()

    def validate_aiport_audio(self) -> None:
        """Normalize and validate aiport.audio_vad_*, audio_alarms_*, and flv_audio_header_timeout."""
        ap = self.aiport
        for key in (
            "audio_vad_enabled",
            "audio_vad_auto_download",
            "audio_vad_yamnet_verify",
            "audio_alarms_enabled",
            "audio_alarms_auto_download",
        ):
            if isinstance(getattr(ap, key), str):
                setattr(ap, key, _as_bool(getattr(ap, key)))
        ap.audio_vad_threads = int(ap.audio_vad_threads)
        if not 1 <= ap.audio_vad_threads <= 16:
            raise ValueError("aiport.audio_vad_threads must be between 1 and 16")
        ap.audio_vad_threshold = float(ap.audio_vad_threshold)
        if not 0.05 <= ap.audio_vad_threshold <= 0.99:
            raise ValueError("aiport.audio_vad_threshold must be between 0.05 and 0.99")
        ap.audio_vad_min_speech_ms = int(ap.audio_vad_min_speech_ms)
        if not 32 <= ap.audio_vad_min_speech_ms <= 10_000:
            raise ValueError("aiport.audio_vad_min_speech_ms must be between 32 and 10000")
        ap.audio_vad_hangover_ms = int(ap.audio_vad_hangover_ms)
        if not 100 <= ap.audio_vad_hangover_ms <= 60_000:
            raise ValueError("aiport.audio_vad_hangover_ms must be between 100 and 60000")
        ap.audio_vad_max_event_seconds = float(ap.audio_vad_max_event_seconds)
        if not 5.0 <= ap.audio_vad_max_event_seconds <= 3600.0:
            raise ValueError("aiport.audio_vad_max_event_seconds must be between 5 and 3600")
        ap.audio_vad_min_dbfs = float(ap.audio_vad_min_dbfs)
        if not -90.0 <= ap.audio_vad_min_dbfs <= 0.0:
            raise ValueError("aiport.audio_vad_min_dbfs must be between -90 and 0")
        ap.audio_vad_yamnet_threshold = float(ap.audio_vad_yamnet_threshold)
        if not 0.05 <= ap.audio_vad_yamnet_threshold <= 0.95:
            raise ValueError("aiport.audio_vad_yamnet_threshold must be between 0.05 and 0.95")
        ap.audio_alarms_threads = int(ap.audio_alarms_threads)
        if not 1 <= ap.audio_alarms_threads <= 16:
            raise ValueError("aiport.audio_alarms_threads must be between 1 and 16")
        ap.audio_alarms_threshold = float(ap.audio_alarms_threshold)
        if not 0.05 <= ap.audio_alarms_threshold <= 0.99:
            raise ValueError("aiport.audio_alarms_threshold must be between 0.05 and 0.99")
        ap.audio_alarms_hop_ms = int(ap.audio_alarms_hop_ms)
        if not 100 <= ap.audio_alarms_hop_ms <= 2000:
            raise ValueError("aiport.audio_alarms_hop_ms must be between 100 and 2000")
        ap.audio_alarms_hangover_ms = int(ap.audio_alarms_hangover_ms)
        if not 100 <= ap.audio_alarms_hangover_ms <= 60_000:
            raise ValueError("aiport.audio_alarms_hangover_ms must be between 100 and 60000")
        ap.audio_alarms_cooldown_ms = int(ap.audio_alarms_cooldown_ms)
        if not 0 <= ap.audio_alarms_cooldown_ms <= 300_000:
            raise ValueError("aiport.audio_alarms_cooldown_ms must be between 0 and 300000")
        ap.audio_alarms_max_event_seconds = float(ap.audio_alarms_max_event_seconds)
        if not 5.0 <= ap.audio_alarms_max_event_seconds <= 3600.0:
            raise ValueError("aiport.audio_alarms_max_event_seconds must be between 5 and 3600")
        ap.audio_alarms_min_dbfs = float(ap.audio_alarms_min_dbfs)
        if not -90.0 <= ap.audio_alarms_min_dbfs <= 0.0:
            raise ValueError("aiport.audio_alarms_min_dbfs must be between -90 and 0")
        ap.flv_audio_header_timeout = float(ap.flv_audio_header_timeout)
        if not 2.0 <= ap.flv_audio_header_timeout <= 120.0:
            raise ValueError("aiport.flv_audio_header_timeout must be between 2 and 120")

    def validate_aiport_animals(self) -> None:
        ap = self.aiport
        raw_crops = ap.motion_crops
        if isinstance(raw_crops, str):
            raw_crops = int(raw_crops.strip())
        if isinstance(raw_crops, bool) or not isinstance(raw_crops, int) or not 0 <= raw_crops <= 4:
            raise ValueError(f"aiport.motion_crops must be an integer between 0 and 4 (got {ap.motion_crops!r})")
        ap.motion_crops = raw_crops
        raw_types = ap.motion_crop_types
        if isinstance(raw_types, str):
            raw_types = _as_str_list(raw_types)
        if not isinstance(raw_types, list) or not raw_types:
            raise ValueError("aiport.motion_crop_types must be a nonempty list of object types")
        valid_crop_types = {"animal", "person", "vehicle"}
        norm_types: list[str] = []
        for item in raw_types:
            if not isinstance(item, str) or item.strip().lower() not in valid_crop_types:
                raise ValueError(
                    f"aiport.motion_crop_types entries must be in {sorted(valid_crop_types)} (got {item!r})"
                )
            val = item.strip().lower()
            if val not in norm_types:
                norm_types.append(val)
        ap.motion_crop_types = norm_types
        if isinstance(ap.motion_crop_clip_animals, str):
            ap.motion_crop_clip_animals = _as_bool(ap.motion_crop_clip_animals)
        if not isinstance(ap.motion_crop_clip_animals, bool):
            raise ValueError("aiport.motion_crop_clip_animals must be a boolean")
        if isinstance(ap.animal_clip_verify, str):
            ap.animal_clip_verify = _as_bool(ap.animal_clip_verify)
        if not isinstance(ap.animal_clip_verify, bool):
            raise ValueError("aiport.animal_clip_verify must be a boolean")
        ap.animal_clip_min_margin = float(ap.animal_clip_min_margin)
        if not -1.0 <= ap.animal_clip_min_margin <= 1.0:
            raise ValueError("aiport.animal_clip_min_margin must be between -1 and 1")
        ap.animal_clip_timeout_seconds = float(ap.animal_clip_timeout_seconds)
        if not 0.1 <= ap.animal_clip_timeout_seconds <= 30:
            raise ValueError("aiport.animal_clip_timeout_seconds must be between 0.1 and 30")
        ap.animal_clip_cache_seconds = float(ap.animal_clip_cache_seconds)
        if not math.isfinite(ap.animal_clip_cache_seconds) or ap.animal_clip_cache_seconds < 0:
            raise ValueError("aiport.animal_clip_cache_seconds must be finite and nonnegative")
        for key in ("animal_clip_positive_prompts", "animal_clip_negative_prompts"):
            prompts = getattr(ap, key)
            if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
                raise ValueError(f"aiport.{key} must be a nonempty list of text prompts")
            setattr(ap, key, [p.strip() for p in prompts])

    def validate_aiport_package(self) -> None:
        """Normalize and validate aiport.package_* (raises ValueError)."""
        from .aiport_package import normalize_package_quantization

        ap = self.aiport
        for key in ("package_enabled", "package_auto_download", "package_clip_verify"):
            if isinstance(getattr(ap, key), str):
                setattr(ap, key, _as_bool(getattr(ap, key)))
        ap.package_quantization = normalize_package_quantization(ap.package_quantization)
        ap.package_threads = int(ap.package_threads)
        if not 1 <= ap.package_threads <= 16:
            raise ValueError("aiport.package_threads must be between 1 and 16")
        ap.package_confidence_threshold = float(ap.package_confidence_threshold)
        if not 0.05 <= ap.package_confidence_threshold <= 0.99:
            raise ValueError("aiport.package_confidence_threshold must be between 0.05 and 0.99")
        ap.package_clip_min_margin = float(ap.package_clip_min_margin)
        if not -1.0 <= ap.package_clip_min_margin <= 1.0:
            raise ValueError("aiport.package_clip_min_margin must be between -1.0 and 1.0")
        ap.package_scan_interval_seconds = float(ap.package_scan_interval_seconds)
        if not 0.25 <= ap.package_scan_interval_seconds <= 300.0:
            raise ValueError("aiport.package_scan_interval_seconds must be between 0.25 and 300")

    def validate_enhance(self) -> None:
        """Normalize and validate enhance.* (raises ValueError)."""
        from .enhancer import normalize_backend

        enh = self.enhance
        for key in ("enabled", "auto_download", "preload"):
            if isinstance(getattr(enh, key), str):
                setattr(enh, key, _as_bool(getattr(enh, key)))
        enh.backend = normalize_backend(enh.backend)
        enh.threads = int(enh.threads)
        if enh.threads < 1:
            raise ValueError("enhance.threads must be >= 1")
        enh.max_output_side = int(enh.max_output_side)
        if not 64 <= enh.max_output_side <= 2048:
            raise ValueError("enhance.max_output_side must be between 64 and 2048")
        enh.jpeg_quality = int(enh.jpeg_quality)
        if not 50 <= enh.jpeg_quality <= 100:
            raise ValueError("enhance.jpeg_quality must be between 50 and 100")
        enh.idle_unload_seconds = int(enh.idle_unload_seconds or 0)
        if enh.idle_unload_seconds < 0:
            raise ValueError("enhance.idle_unload_seconds must be >= 0")
        enh.allowed_cameras = _normalize_allowed_cameras(enh.allowed_cameras, "enhance.allowed_cameras")

    def validate_acceleration(self) -> None:
        """Normalize and validate acceleration.* (raises ValueError on invalid values)."""
        from .npu_runtime import npu_provider
        from .ort_runtime import (
            COREML_COMPUTE_UNITS,
            COREML_MODEL_FORMATS,
            MIGRAPHX_PRECISIONS,
            OPENVINO_ONNX_BACKENDS,
            normalize_accel_provider,
            normalize_ffmpeg_hwaccel,
            normalize_openvino_precision,
        )

        acc = self.acceleration
        acc.enabled = _as_bool(acc.enabled) if isinstance(acc.enabled, str) else bool(acc.enabled)
        acc.provider = normalize_accel_provider(acc.provider)
        if not isinstance(acc.cpu_models, list) or any(
            not isinstance(label, str) or not label.strip() for label in acc.cpu_models
        ):
            raise ValueError("acceleration.cpu_models must be a list of model labels")
        acc.cpu_models = [label.strip() for label in acc.cpu_models]
        if acc.npu_models is None:
            acc.npu_models = {}
        if not isinstance(acc.npu_models, dict) or any(
            not isinstance(item, str) or not item.strip() for pair in acc.npu_models.items() for item in pair
        ):
            raise ValueError("acceleration.npu_models must map model labels to compiled model files")
        acc.npu_models = {label.strip(): path.strip() for label, path in acc.npu_models.items()}
        for path in acc.npu_models.values():
            npu_provider(path)
        acc.openvino_device = (acc.openvino_device or "AUTO:GPU,CPU").strip() or "AUTO:GPU,CPU"
        acc.openvino_precision = normalize_openvino_precision(acc.openvino_precision)
        backend = str(acc.openvino_onnx_backend or "auto").strip().lower()
        if backend not in OPENVINO_ONNX_BACKENDS:
            raise ValueError(
                f"acceleration.openvino_onnx_backend must be one of {OPENVINO_ONNX_BACKENDS} "
                f"(got {acc.openvino_onnx_backend!r})"
            )
        acc.openvino_onnx_backend = backend
        acc.openvino_gpu_large_allocations = (
            _as_bool(acc.openvino_gpu_large_allocations)
            if isinstance(acc.openvino_gpu_large_allocations, str)
            else bool(acc.openvino_gpu_large_allocations)
        )
        for field_name, choices in (
            ("coreml_compute_units", COREML_COMPUTE_UNITS),
            ("coreml_model_format", COREML_MODEL_FORMATS),
            ("migraphx_precision", MIGRAPHX_PRECISIONS),
            ("ffmpeg_transcode", ("auto", "none", "vaapi")),
            ("ffmpeg_transcode_rc_mode", ("bitrate", "cqp")),
        ):
            value = str(getattr(acc, field_name) or choices[0]).strip()
            normalized = next((choice for choice in choices if choice.lower() == value.lower()), None)
            if normalized is None:
                raise ValueError(f"acceleration.{field_name} must be one of {choices} (got {value!r})")
            setattr(acc, field_name, normalized)
        for field_name, default_dir in (
            ("coreml_cache_dir", "coreml_cache"),
            ("migraphx_cache_dir", "migraphx_cache"),
        ):
            cache_dir = str(getattr(acc, field_name) or "").strip()
            setattr(
                acc,
                field_name,
                str(Path(cache_dir).expanduser().resolve() if cache_dir else self.state_dir / default_dir),
            )
        acc.ffmpeg_hwaccel = normalize_ffmpeg_hwaccel(acc.ffmpeg_hwaccel)
        acc.ffmpeg_device = (acc.ffmpeg_device or "").strip() or DEFAULT_VAAPI_DEVICE
        qp_error = "acceleration.ffmpeg_transcode_qp must be an integer from 1 to 51"
        try:
            qp = int(str(acc.ffmpeg_transcode_qp))
        except ValueError as exc:
            raise ValueError(qp_error) from exc
        if not 1 <= qp <= 51:
            raise ValueError(qp_error)
        acc.ffmpeg_transcode_qp = qp
        acc.restart_on_gpu_loss = (
            _as_bool(acc.restart_on_gpu_loss)
            if isinstance(acc.restart_on_gpu_loss, str)
            else bool(acc.restart_on_gpu_loss)
        )
        acc.gpu_loss_max_restarts = int(acc.gpu_loss_max_restarts)
        if acc.gpu_loss_max_restarts < 1:
            raise ValueError("acceleration.gpu_loss_max_restarts must be >= 1")
        acc.gpu_loss_window_minutes = int(acc.gpu_loss_window_minutes)
        if acc.gpu_loss_window_minutes < 1:
            raise ValueError("acceleration.gpu_loss_window_minutes must be >= 1")

    def validate_search(self) -> None:
        from .languages import LANGUAGE_CODES

        search = self.search
        for key, allowed in (
            ("language", LANGUAGE_CODES | {"auto"}),
            ("auto_default_language", LANGUAGE_CODES),
        ):
            value = getattr(search, key)
            if not isinstance(value, str) or value.strip().lower() not in allowed:
                raise ValueError(f"search.{key} must be one of {', '.join(sorted(allowed))}")
            setattr(search, key, value.strip().lower())

        translation = search.translation
        for key in ("enabled", "fallback_to_original"):
            if not isinstance(getattr(translation, key), bool):
                raise ValueError(f"search.translation.{key} must be a boolean")
        if isinstance(translation.backend, str):
            translation.backend = translation.backend.strip().lower()
        if not isinstance(translation.backend, str) or translation.backend not in {"none", "dictionary", "ollama"}:
            raise ValueError("search.translation.backend must be 'none', 'dictionary', or 'ollama'")

        timeout = translation.timeout_seconds
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("search.translation.timeout_seconds must be greater than 0 and at most 60")
        if type(translation.cache_size) is not int or not 0 <= translation.cache_size <= 4096:
            raise ValueError("search.translation.cache_size must be an integer from 0 to 4096")

        ollama = translation.ollama
        for key in ("base_url", "model"):
            value = getattr(ollama, key)
            if not isinstance(value, str):
                raise ValueError(f"search.translation.ollama.{key} must be a string")
            setattr(ollama, key, value.strip())
        if ollama.base_url:
            _validate_search_ollama_url(ollama.base_url)
        if ollama.model and not _is_ollama_model_name(ollama.model):
            raise ValueError("search.translation.ollama.model must be a model name without whitespace")
        if search.uses_ollama:
            self.search_ollama_settings()

    def search_ollama_settings(self) -> tuple[str, str]:
        ollama = self.search.translation.ollama
        reuse_vision = self.vision.provider.strip().lower() == "ollama"
        base_url = ollama.base_url or (self.vision.base_url if reuse_vision else VisionConfig.base_url)
        model = ollama.model or (self.vision.model if reuse_vision else "")
        _validate_search_ollama_url(base_url)
        if not _is_ollama_model_name(model):
            raise ValueError("search.translation.ollama.model requires an Ollama text-generation model")
        return base_url, model

    def validate_vision(self) -> None:
        """Normalize and validate vision.* request, token budget and cross-camera settings."""
        from keystone_perception.vlm import (
            SUBJECT_TYPES,
            VISION_MULTIMODAL_CONTENT_ORDERS,
            VISION_STRUCTURED_OUTPUTS,
            normalize_frame_layout,
            normalize_vision_option,
        )

        if isinstance(self.vision.process_past_deadline, str):
            self.vision.process_past_deadline = _as_bool(self.vision.process_past_deadline)
        if isinstance(self.vision.auto_download, str):
            self.vision.auto_download = _as_bool(self.vision.auto_download)
        if str(self.vision.provider or "").strip().lower() == "openvino":
            from .vlm_openvino import normalize_openvino_model

            self.vision.provider = "openvino"
            self.vision.model = normalize_openvino_model(self.vision.model, ollama_default=DEFAULT_VISION_MODEL)
            self.vision.device = str(self.vision.device or "").strip()
            # One local model runs one caption at a time; more would only queue on the GPU.
            self.vision.max_concurrency = 1
        if isinstance(self.vision.reasoning_first, str):
            self.vision.reasoning_first = _as_bool(self.vision.reasoning_first)
        object_types = self.vision.caption_object_types
        if isinstance(object_types, str):
            object_types = object_types.split(",")
        valid_types = ", ".join(SUBJECT_TYPES)
        if not isinstance(object_types, list):
            raise ValueError(
                f"vision.caption_object_types must be a list or comma-separated string (got {object_types!r}). "
                f"Valid types: {valid_types}"
            )
        normalized = []
        for value in object_types:
            kind = value.strip().lower() if isinstance(value, str) else value
            if kind == "":
                continue
            if kind not in SUBJECT_TYPES:
                raise ValueError(f"vision.caption_object_types has invalid type {value!r}. Valid types: {valid_types}")
            if kind not in normalized:
                normalized.append(kind)
        self.vision.caption_object_types = normalized
        self.vision.allowed_cameras = _normalize_allowed_cameras(
            self.vision.allowed_cameras, "vision.allowed_cameras"
        )
        self.vision.frame_layout = normalize_frame_layout(self.vision.frame_layout)
        if self.vision.provider == "openvino" and self.vision.frame_layout == "separate":
            # One labelled strip keeps prefill short on a local model: Qwen3-VL spends a token per
            # 32x32 px, so a 3-frame strip is ~430 image tokens against ~1,500 for three 960 px frames.
            self.vision.frame_layout = "strip"
        self.vision.multimodal_content_order = normalize_vision_option(
            "multimodal_content_order",
            self.vision.multimodal_content_order,
            VISION_MULTIMODAL_CONTENT_ORDERS,
        )
        self.vision.structured_output = normalize_vision_option(
            "structured_output", self.vision.structured_output, VISION_STRUCTURED_OUTPUTS
        )
        # YAML reads unquoted no/yes/on/off as booleans (e.g. Norwegian "no").
        if self.vision.language is not None and not isinstance(self.vision.language, str):
            raise ValueError('vision.language must be text; quote YAML values such as "no"')
        self.vision.cross_camera_context_seconds = max(0, int(self.vision.cross_camera_context_seconds))
        self.vision.reasoning_max_tokens = max(0, int(self.vision.reasoning_max_tokens))
        self.vision.cross_camera_min_similarity = float(self.vision.cross_camera_min_similarity)
        if not 0.0 <= self.vision.cross_camera_min_similarity <= 1.0:
            raise ValueError("vision.cross_camera_min_similarity must be between 0.0 and 1.0")
        self.vision.cross_camera_relaxed_similarity = float(
            self.vision.cross_camera_relaxed_similarity
        )
        if not 0.0 <= self.vision.cross_camera_relaxed_similarity <= 1.0:
            raise ValueError("vision.cross_camera_relaxed_similarity must be between 0.0 and 1.0")
        self.vision.cross_camera_max_sightings = int(self.vision.cross_camera_max_sightings)
        if not 1 <= self.vision.cross_camera_max_sightings <= 8:
            raise ValueError("vision.cross_camera_max_sightings must be between 1 and 8")
        self.faces.propagation_companion_min_similarity = float(
            self.faces.propagation_companion_min_similarity
        )
        if not 0.0 <= self.faces.propagation_companion_min_similarity <= 1.0:
            raise ValueError("faces.propagation_companion_min_similarity must be between 0.0 and 1.0")
        self.vision.provider = self.vision.provider.strip().lower()


_BOOL_STRINGS = frozenset({"1", "true", "yes", "on", "0", "false", "no", "off"})


def _as_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _is_exact_origin(origin: str, *, legacy: bool = False) -> bool:
    """Keep the original HTTPS-only rules for web.external_origin."""
    try:
        url = URL(origin)
        if str(url.origin()) != origin or "*" in origin or any(c.isspace() for c in origin):
            return False
        if legacy:
            return url.scheme == "https"
        # Browsers parse hosts ending in a number as IPv4 and expand shorthand that yarl preserves.
        host = url.raw_host or ""
        if re.search(r"(?:^|\.)(?:[0-9]+|0x[0-9a-f]*)\.?$", host):
            IPv4Address(host)
        return url.scheme in ("http", "https")
    except (TypeError, ValueError):
        return False


def _as_str_list(val: str) -> list[str]:
    text = val.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = yaml.safe_load(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


def _search_env_bool(value: str) -> bool:
    if value.strip().lower() not in _BOOL_STRINGS:
        raise ValueError("search translation environment settings must be boolean")
    return _as_bool(value)


def _is_ollama_model_name(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value.isprintable() and not any(c.isspace() for c in value)


def _validate_search_ollama_url(value: str) -> None:
    try:
        url = urlsplit(value if isinstance(value, str) else "")
        if (
            url.scheme in {"http", "https"} and url.hostname and url.username is None
            and not any(char in value for char in "?#\\") and (url.port is None or url.port > 0)
            and value.isprintable() and not any(c.isspace() for c in value)
        ):
            return
    except ValueError:
        pass
    raise ValueError("search.translation.ollama.base_url must be an HTTP(S) URL without credentials, query, or fragment")


def _parse_cameras(raw: dict[str, Any], unknown_keys: list[str]) -> dict[str, CameraContextConfig]:
    parsed: dict[str, CameraContextConfig] = {}
    field_names = {item.name for item in fields(CameraContextConfig)}
    for cam_id, entry in raw.items():
        key = str(cam_id).strip()
        if not key or entry is None:
            continue
        if isinstance(entry, CameraContextConfig):
            parsed[key] = entry
        elif isinstance(entry, str):
            parsed[key] = CameraContextConfig(hint=entry.strip())
        elif isinstance(entry, dict):
            unknown_keys.extend(f"cameras.{key}.{setting}" for setting in entry if setting not in field_names)
            parsed[key] = CameraContextConfig(
                name=str(entry.get("name") or "").strip(),
                hint=str(entry.get("hint") or "").strip(),
                face_scan_rotations=entry.get("face_scan_rotations", []),
                confidence_threshold=entry.get("confidence_threshold"),
                substream_discovery=entry.get("substream_discovery"),
            )
    return parsed


def _parse_vehicles(raw: dict[str, Any]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for plate, label in raw.items():
        norm = "".join(ch for ch in str(plate).upper() if ch.isalnum())
        val = " ".join(str(label or "").split())[:80]
        if norm and val:
            parsed[norm] = val
    return parsed


def _parse_onvif_motion_sources(raw: Any) -> dict[str, OnvifMotionSource]:
    if not isinstance(raw, dict):
        raise ValueError("aiport.onvif_motion_sources must map paired camera MACs to source settings")
    parsed: dict[str, OnvifMotionSource] = {}
    for mac, settings in raw.items():
        key = normalize_mac(str(mac))
        if key in parsed or not isinstance(settings, dict):
            raise ValueError(f"Invalid or duplicate ONVIF motion source for {mac!r}")
        try:
            parsed[key] = OnvifMotionSource(**settings)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid aiport.onvif_motion_sources entry for {mac!r}: {exc}") from exc
    return parsed


def _merge_dict(obj: Any, data: dict[str, Any], unknown_keys: list[str], prefix: str = "") -> None:
    field_names = {item.name for item in fields(obj)}
    for key, value in data.items():
        if key not in field_names:
            unknown_keys.append(f"{prefix}{key}")
            continue
        if value is None:
            continue
        current = getattr(obj, key)
        if isinstance(obj, Config) and key == "cameras" and isinstance(value, dict):
            setattr(obj, key, _parse_cameras(value, unknown_keys))
        elif isinstance(obj, AiPortConfig) and key == "camera_motion_events":
            mode = "off" if value is False else value
            if mode not in ("auto", "off"):
                raise ValueError("aiport.camera_motion_events must be auto or off")
            obj.camera_motion_events = mode
        elif isinstance(obj, AiPortConfig) and key == "onvif_motion_sources":
            obj.onvif_motion_sources = _parse_onvif_motion_sources(value)
        elif isinstance(obj, Config) and key == "vehicles" and isinstance(value, dict):
            setattr(obj, key, _parse_vehicles(value))
        elif isinstance(current, Path):
            setattr(obj, key, Path(value))
        elif is_dataclass(current) and isinstance(value, dict):
            _merge_dict(current, value, unknown_keys, f"{prefix}{key}.")
        elif isinstance(current, SearchConfig | SearchTranslationConfig | SearchOllamaConfig):
            raise ValueError(f"search configuration section {key!r} must be a mapping")
        else:
            setattr(obj, key, value)


# Unraid template dropdowns. Unraid sends a dropdown's whole option list when its
# value is empty, as older templates' blank-first provider fields did. Booleans are
# covered by their cast function.
_UNRAID_DROPDOWN_ENV = {"VISION_PROVIDER", "ACCEL_PROVIDER", "ACCEL_FFMPEG_HWACCEL", "WEB_BIND_HOST"}


def _format_override_value(attr: str, value: Any) -> str:
    # An override can replace an unvalidated YAML list containing a full URL with credentials.
    if attr == "external_origins" and (
        not isinstance(value, list) or not all(_is_exact_origin(entry) for entry in value)
    ):
        return "***"
    if (
        attr in {"api_key", "password", "token", "postgres_admin_url", "webhook_url"}
        or (attr.endswith(("_api_key", "_password", "_token")) and attr != "sync_postgres_password")
    ):
        return "***"
    text = str(value).lower() if isinstance(value, bool) else str(value)
    if attr.endswith("_url"):
        text = re.sub(r"^(\s*(?:(?:[\w+.-]+:)?//)?)[^/?#]*@", r"\1", text, count=1)
    return text.replace("\r", r"\r").replace("\n", r"\n")


def load_config(
    config_path: str | Path | None = None,
    *,
    use_env: bool = True,
    env_messages: list[tuple[int, str]] | None = None,
    yaml_warnings: list[str] | None = None,
) -> Config:
    """Load config and log unknown YAML keys, or collect warnings for startup logging."""
    cfg = Config()
    raw: dict[str, Any] = {}
    path_str = str(config_path) if config_path else (os.environ.get(env_var("CONFIG"), "") if use_env else "")
    if path_str:
        path = Path(path_str).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must be a YAML mapping: {path}")
        vision = raw.get("vision")
        if isinstance(vision, dict) and not isinstance(vision.get("extra_body", {}), dict):
            raise ValueError("vision.extra_body must be a mapping")
        unknown_keys: list[str] = []
        _merge_dict(cfg, raw, unknown_keys)
        for key in unknown_keys:
            message = f"Ignoring unknown YAML key {key!r}"
            if yaml_warnings is None:
                LOG.warning("%s", message)
            else:
                yaml_warnings.append(message)

    if not use_env:
        return cfg.resolve_defaults()

    # Environment variable overrides (all keyed through brand.env_var)
    env_map: list[tuple[str, Any, str, Any]] = [
        ("STATE_DIR", cfg, "state_dir", Path),
        ("FFMPEG_PATH", cfg, "ffmpeg_path", str),
        ("LOG_LEVEL", cfg, "log_level", str),
        ("CONTROLLER_HOST", cfg.controller, "host", str),
        ("CONTROLLER_TRUSTED_PEERS", cfg.controller, "trusted_peers", str),
        ("CONTROLLER_CONTROL_PORT", cfg.controller, "control_port", int),
        ("CONTROLLER_SEARCH_PORT", cfg.controller, "search_port", int),
        ("CONTROLLER_MEDIA_PORT", cfg.controller, "media_port", int),
        ("CONTROLLER_PROFILE", cfg.controller, "control_profile", str),
        ("CONTROLLER_FINGERPRINT", cfg.controller, "control_fingerprint", str),
        ("CONTROLLER_SEARCH_FINGERPRINT", cfg.controller, "search_fingerprint", str),
        ("CONTROLLER_API_KEY", cfg.controller, "api_key", str),
        ("CONTROLLER_API_FINGERPRINT", cfg.controller, "api_fingerprint", str),
        ("CONTROLLER_AUTO_PIN_TLS", cfg.controller, "auto_pin_tls", _as_bool),
        ("DEVICE_ENABLED", cfg.device, "enabled", _as_bool),
        ("DEVICE_HOSTNAME", cfg.device, "hostname", str),
        ("DEVICE_MAC", cfg.device, "mac", str),
        ("DEVICE_ADVERTISE_IP", cfg.device, "advertise_ip", str),
        ("DEVICE_BIND_HOST", cfg.device, "bind_host", str),
        ("DEVICE_MGMT_PORT", cfg.device, "mgmt_port", int),
        ("DEVICE_DISCOVERY_ENABLED", cfg.device, "discovery_enabled", _as_bool),
        ("DEVICE_DISCOVERY_CONTROLLER_PORT", cfg.device, "discovery_controller_port", int),
        ("DEVICE_USERNAME", cfg.device, "username", str),
        ("DEVICE_PASSWORD", cfg.device, "password", str),
        ("DEVICE_SYNC_POSTGRES_PASSWORD", cfg.device, "sync_postgres_password", _as_bool),
        ("DEVICE_PSQL_PATH", cfg.device, "psql_path", str),
        ("DEVICE_POSTGRES_ADMIN_URL", cfg.device, "postgres_admin_url", str),
        ("AIPORT_ENABLED", cfg.aiport, "enabled", _as_bool),
        ("AIPORT_HOSTNAME", cfg.aiport, "hostname", str),
        ("AIPORT_MAC", cfg.aiport, "mac", str),
        ("AIPORT_BIND_HOST", cfg.aiport, "bind_host", str),
        ("AIPORT_ADVERTISE_IP", cfg.aiport, "advertise_ip", str),
        ("AIPORT_MGMT_PORT", cfg.aiport, "mgmt_port", int),
        ("AIPORT_RESTREAM_TLS", cfg.aiport, "restream_tls", _as_bool),
        ("AIPORT_DETECTOR_VARIANT", cfg.aiport, "detector_variant", str),
        ("AIPORT_REENTRY_SECONDS", cfg.aiport, "reentry_seconds", float),
        ("AIPORT_THUMBNAIL_PRIORITY", cfg.aiport, "thumbnail_priority", _as_str_list),
        ("AIPORT_DETECT_FPS", cfg.aiport, "detect_fps", float),
        ("AIPORT_CAMERA_CLOCK", cfg.aiport, "camera_clock", str),
        ("AIPORT_ANALYZE_MAX_WIDTH", cfg.aiport, "analyze_max_width", int),
        ("AIPORT_SNAPSHOT_MAX_WIDTH", cfg.aiport, "snapshot_max_width", int),
        ("AIPORT_MOTION_CROPS", cfg.aiport, "motion_crops", int),
        ("AIPORT_MOTION_CROP_TYPES", cfg.aiport, "motion_crop_types", _as_str_list),
        ("AIPORT_MOTION_CROP_CLIP_ANIMALS", cfg.aiport, "motion_crop_clip_animals", _as_bool),
        ("AIPORT_AUDIO_VAD_ENABLED", cfg.aiport, "audio_vad_enabled", _as_bool),
        ("AIPORT_AUDIO_VAD_MODEL_DIR", cfg.aiport, "audio_vad_model_dir", str),
        ("AIPORT_AUDIO_VAD_AUTO_DOWNLOAD", cfg.aiport, "audio_vad_auto_download", _as_bool),
        ("AIPORT_AUDIO_VAD_THREADS", cfg.aiport, "audio_vad_threads", int),
        ("AIPORT_AUDIO_VAD_THRESHOLD", cfg.aiport, "audio_vad_threshold", float),
        ("AIPORT_AUDIO_VAD_MIN_SPEECH_MS", cfg.aiport, "audio_vad_min_speech_ms", int),
        ("AIPORT_AUDIO_VAD_HANGOVER_MS", cfg.aiport, "audio_vad_hangover_ms", int),
        ("AIPORT_AUDIO_VAD_MAX_EVENT_SECONDS", cfg.aiport, "audio_vad_max_event_seconds", float),
        ("AIPORT_AUDIO_VAD_MIN_DBFS", cfg.aiport, "audio_vad_min_dbfs", float),
        ("AIPORT_AUDIO_VAD_YAMNET_VERIFY", cfg.aiport, "audio_vad_yamnet_verify", _as_bool),
        ("AIPORT_AUDIO_VAD_YAMNET_THRESHOLD", cfg.aiport, "audio_vad_yamnet_threshold", float),
        ("AIPORT_AUDIO_ALARMS_ENABLED", cfg.aiport, "audio_alarms_enabled", _as_bool),
        ("AIPORT_AUDIO_ALARMS_MODEL_DIR", cfg.aiport, "audio_alarms_model_dir", str),
        ("AIPORT_AUDIO_ALARMS_AUTO_DOWNLOAD", cfg.aiport, "audio_alarms_auto_download", _as_bool),
        ("AIPORT_AUDIO_ALARMS_THREADS", cfg.aiport, "audio_alarms_threads", int),
        ("AIPORT_AUDIO_ALARMS_THRESHOLD", cfg.aiport, "audio_alarms_threshold", float),
        ("AIPORT_AUDIO_ALARMS_HOP_MS", cfg.aiport, "audio_alarms_hop_ms", int),
        ("AIPORT_AUDIO_ALARMS_HANGOVER_MS", cfg.aiport, "audio_alarms_hangover_ms", int),
        ("AIPORT_AUDIO_ALARMS_COOLDOWN_MS", cfg.aiport, "audio_alarms_cooldown_ms", int),
        (
            "AIPORT_AUDIO_ALARMS_MAX_EVENT_SECONDS",
            cfg.aiport,
            "audio_alarms_max_event_seconds",
            float,
        ),
        ("AIPORT_AUDIO_ALARMS_MIN_DBFS", cfg.aiport, "audio_alarms_min_dbfs", float),
        ("AIPORT_FLV_AUDIO_HEADER_TIMEOUT", cfg.aiport, "flv_audio_header_timeout", float),
        ("AIPORT_SUBSTREAM_DISCOVERY", cfg.aiport, "substream_discovery", _as_bool),
        ("AIPORT_ANIMAL_CLIP_VERIFY", cfg.aiport, "animal_clip_verify", _as_bool),
        ("AIPORT_ANIMAL_CLIP_MIN_MARGIN", cfg.aiport, "animal_clip_min_margin", float),
        ("AIPORT_ANIMAL_CLIP_TIMEOUT_SECONDS", cfg.aiport, "animal_clip_timeout_seconds", float),
        ("AIPORT_ANIMAL_CLIP_CACHE_SECONDS", cfg.aiport, "animal_clip_cache_seconds", float),
        ("AIPORT_ANIMAL_CLIP_POSITIVE_PROMPTS", cfg.aiport, "animal_clip_positive_prompts", yaml.safe_load),
        ("AIPORT_ANIMAL_CLIP_NEGATIVE_PROMPTS", cfg.aiport, "animal_clip_negative_prompts", yaml.safe_load),
        ("AIPORT_PACKAGE_ENABLED", cfg.aiport, "package_enabled", _as_bool),
        ("AIPORT_PACKAGE_QUANTIZATION", cfg.aiport, "package_quantization", str),
        ("AIPORT_PACKAGE_MODEL_DIR", cfg.aiport, "package_model_dir", str),
        ("AIPORT_PACKAGE_AUTO_DOWNLOAD", cfg.aiport, "package_auto_download", _as_bool),
        ("AIPORT_PACKAGE_CONFIDENCE_THRESHOLD", cfg.aiport, "package_confidence_threshold", float),
        ("AIPORT_PACKAGE_CLIP_VERIFY", cfg.aiport, "package_clip_verify", _as_bool),
        ("AIPORT_PACKAGE_CLIP_MIN_MARGIN", cfg.aiport, "package_clip_min_margin", float),
        ("AIPORT_PACKAGE_SCAN_INTERVAL_SECONDS", cfg.aiport, "package_scan_interval_seconds", float),
        ("AIPORT_PACKAGE_THREADS", cfg.aiport, "package_threads", int),
        ("VISION_PROVIDER", cfg.vision, "provider", str),
        ("VISION_BASE_URL", cfg.vision, "base_url", str),
        ("VISION_MODEL", cfg.vision, "model", str),
        ("VISION_DEVICE", cfg.vision, "device", str),
        ("VISION_MODEL_DIR", cfg.vision, "model_dir", str),
        ("VISION_AUTO_DOWNLOAD", cfg.vision, "auto_download", _as_bool),
        ("VISION_LANGUAGE", cfg.vision, "language", str),
        ("VISION_API_KEY", cfg.vision, "api_key", str),
        ("VISION_KEEP_ALIVE", cfg.vision, "keep_alive", str),
        ("VISION_TIMEOUT", cfg.vision, "timeout_seconds", float),
        ("VISION_PROCESS_PAST_DEADLINE", cfg.vision, "process_past_deadline", _as_bool),
        ("VISION_CAPTION_OBJECT_TYPES", cfg.vision, "caption_object_types", str),
        ("VISION_ALLOWED_CAMERAS", cfg.vision, "allowed_cameras", str),
        ("VISION_MAX_FRAMES", cfg.vision, "max_frames", int),
        ("VISION_FRAME_LAYOUT", cfg.vision, "frame_layout", str),
        ("VISION_MULTIMODAL_CONTENT_ORDER", cfg.vision, "multimodal_content_order", str),
        ("VISION_STRUCTURED_OUTPUT", cfg.vision, "structured_output", str),
        ("VISION_CROSS_CAMERA_SECONDS", cfg.vision, "cross_camera_context_seconds", int),
        ("VISION_CROSS_CAMERA_MIN_SIMILARITY", cfg.vision, "cross_camera_min_similarity", float),
        (
            "VISION_CROSS_CAMERA_RELAXED_SIMILARITY",
            cfg.vision,
            "cross_camera_relaxed_similarity",
            float,
        ),
        ("VISION_CROSS_CAMERA_MAX_SIGHTINGS", cfg.vision, "cross_camera_max_sightings", int),
        ("ACCEL_ENABLED", cfg.acceleration, "enabled", _as_bool),
        ("ACCEL_PROVIDER", cfg.acceleration, "provider", str),
        ("ACCEL_CPU_MODELS", cfg.acceleration, "cpu_models", lambda value: value.split(",")),
        ("ACCEL_NPU_TOKEN", cfg.acceleration, "npu_token", str),
        ("ACCEL_OPENVINO_DEVICE", cfg.acceleration, "openvino_device", str),
        ("ACCEL_OPENVINO_CACHE_DIR", cfg.acceleration, "openvino_cache_dir", str),
        ("ACCEL_PRECISION", cfg.acceleration, "openvino_precision", str),
        ("ACCEL_COREML_COMPUTE_UNITS", cfg.acceleration, "coreml_compute_units", str),
        ("ACCEL_COREML_MODEL_FORMAT", cfg.acceleration, "coreml_model_format", str),
        ("ACCEL_COREML_CACHE_DIR", cfg.acceleration, "coreml_cache_dir", str),
        ("ACCEL_MIGRAPHX_PRECISION", cfg.acceleration, "migraphx_precision", str),
        ("ACCEL_MIGRAPHX_CACHE_DIR", cfg.acceleration, "migraphx_cache_dir", str),
        ("ACCEL_OPENVINO_ONNX_BACKEND", cfg.acceleration, "openvino_onnx_backend", str),
        (
            "ACCEL_OPENVINO_GPU_LARGE_ALLOCATIONS",
            cfg.acceleration,
            "openvino_gpu_large_allocations",
            _as_bool,
        ),
        ("ACCEL_FFMPEG_HWACCEL", cfg.acceleration, "ffmpeg_hwaccel", str),
        ("ACCEL_FFMPEG_DEVICE", cfg.acceleration, "ffmpeg_device", str),
        ("ACCEL_FFMPEG_TRANSCODE", cfg.acceleration, "ffmpeg_transcode", str),
        ("ACCEL_FFMPEG_TRANSCODE_RC_MODE", cfg.acceleration, "ffmpeg_transcode_rc_mode", str),
        ("ACCEL_FFMPEG_TRANSCODE_QP", cfg.acceleration, "ffmpeg_transcode_qp", int),
        ("SEARCH_LANGUAGE", cfg.search, "language", str),
        ("SEARCH_AUTO_DEFAULT_LANGUAGE", cfg.search, "auto_default_language", str),
        ("SEARCH_TRANSLATION_ENABLED", cfg.search.translation, "enabled", _search_env_bool),
        ("SEARCH_TRANSLATION_BACKEND", cfg.search.translation, "backend", str),
        (
            "SEARCH_TRANSLATION_FALLBACK_TO_ORIGINAL",
            cfg.search.translation, "fallback_to_original", _search_env_bool,
        ),
        ("SEARCH_TRANSLATION_TIMEOUT_SECONDS", cfg.search.translation, "timeout_seconds", float),
        ("SEARCH_TRANSLATION_CACHE_SIZE", cfg.search.translation, "cache_size", int),
        ("SEARCH_TRANSLATION_OLLAMA_BASE_URL", cfg.search.translation.ollama, "base_url", str),
        ("SEARCH_TRANSLATION_OLLAMA_MODEL", cfg.search.translation.ollama, "model", str),
        ("EMBEDDINGS_ENABLED", cfg.embeddings, "enabled", _as_bool),
        ("EMBEDDINGS_BACKEND", cfg.embeddings, "backend", str),
        ("EMBEDDINGS_MODEL", cfg.embeddings, "model", str),
        ("EMBEDDINGS_MODEL_DIR", cfg.embeddings, "model_dir", str),
        ("EMBEDDINGS_AUTO_DOWNLOAD", cfg.embeddings, "auto_download", _as_bool),
        ("EMBEDDINGS_THREADS", cfg.embeddings, "threads", int),
        ("EMBEDDINGS_QUANTIZATION", cfg.embeddings, "quantization", str),
        ("EMBEDDINGS_COREAI_VISION_MODEL", cfg.embeddings, "coreai_vision_model", str),
        ("EMBEDDINGS_COREAI_PYTHON", cfg.embeddings, "coreai_python", str),
        ("EMBEDDINGS_LAZY_TEXT_MODEL", cfg.embeddings, "lazy_text_model", _as_bool),
        (
            "EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS",
            cfg.embeddings,
            "text_model_idle_unload_seconds",
            int,
        ),
        ("EMBEDDINGS_RETROACTIVE", cfg.embeddings, "retroactive_processing", _as_bool),
        (
            "EMBEDDINGS_RETROACTIVE_MAX_QUEUED",
            cfg.embeddings,
            "retroactive_max_queued",
            int,
        ),
        (
            "EMBEDDINGS_RETROACTIVE_BATCH_DELAY_MS",
            cfg.embeddings,
            "retroactive_batch_delay_ms",
            int,
        ),
        ("FACES_ENABLED", cfg.faces, "enabled", _as_bool),
        ("FACES_GALLERY_DIR", cfg.faces, "gallery_dir", str),
        ("FACES_MODEL_DIR", cfg.faces, "model_dir", str),
        ("FACES_AUTO_DOWNLOAD", cfg.faces, "auto_download", _as_bool),
        ("FACES_THREADS", cfg.faces, "threads", int),
        ("FACES_MIN_SIMILARITY", cfg.faces, "min_similarity", float),
        ("FACES_MIN_MARGIN", cfg.faces, "min_margin", float),
        ("FACES_PROPAGATE", cfg.faces, "propagate", _as_bool),
        ("FACES_PROPAGATION_SECONDS", cfg.faces, "propagation_seconds", int),
        ("FACES_PROPAGATION_MIN_SIMILARITY", cfg.faces, "propagation_min_similarity", float),
        (
            "FACES_PROPAGATION_COMPANION_MIN_SIMILARITY",
            cfg.faces,
            "propagation_companion_min_similarity",
            float,
        ),
        ("FACES_NATIVE_PROTECT", cfg.faces, "native_protect", _as_bool),
        ("ENHANCE_ENABLED", cfg.enhance, "enabled", _as_bool),
        ("ENHANCE_BACKEND", cfg.enhance, "backend", str),
        ("ENHANCE_MODEL_DIR", cfg.enhance, "model_dir", str),
        ("ENHANCE_AUTO_DOWNLOAD", cfg.enhance, "auto_download", _as_bool),
        ("ENHANCE_PRELOAD", cfg.enhance, "preload", _as_bool),
        ("ENHANCE_THREADS", cfg.enhance, "threads", int),
        ("ENHANCE_MAX_OUTPUT_SIDE", cfg.enhance, "max_output_side", int),
        ("ENHANCE_JPEG_QUALITY", cfg.enhance, "jpeg_quality", int),
        ("ENHANCE_IDLE_UNLOAD_SECONDS", cfg.enhance, "idle_unload_seconds", int),
        ("ENHANCE_ALLOWED_CAMERAS", cfg.enhance, "allowed_cameras", str),
        ("STT_ENABLED", cfg.stt, "enabled", _as_bool),
        ("STT_BACKEND", cfg.stt, "backend", str),
        ("STT_MODEL", cfg.stt, "model", str),
        ("STT_QUANTIZATION", cfg.stt, "quantization", str),
        ("STT_CUDA_ENCODER", cfg.stt, "cuda_encoder", _as_bool),
        ("STT_MODEL_DIR", cfg.stt, "model_dir", str),
        ("STT_AUTO_DOWNLOAD", cfg.stt, "auto_download", _as_bool),
        ("STT_LANGUAGE", cfg.stt, "language", str),
        ("STT_THREADS", cfg.stt, "threads", int),
        ("STT_BASE_URL", cfg.stt, "base_url", str),
        ("STT_API_KEY", cfg.stt, "api_key", str),
        ("STT_TIMEOUT", cfg.stt, "timeout_seconds", float),
        ("STT_MAX_AUDIO_SECONDS", cfg.stt, "max_audio_seconds", float),
        ("STT_WINDOW_SECONDS", cfg.stt, "window_seconds", float),
        ("STT_ALLOWED_CAMERAS", cfg.stt, "allowed_cameras", str),
        ("LPR_ENABLED", cfg.lpr, "enabled", _as_bool),
        ("LPR_NATIVE_PROTECT", cfg.lpr, "native_protect", _as_bool),
        ("LPR_DETECTOR", cfg.lpr, "detector", str),
        ("LPR_OCR_MODEL", cfg.lpr, "ocr_model", str),
        ("LPR_MODEL_DIR", cfg.lpr, "model_dir", str),
        ("LPR_AUTO_DOWNLOAD", cfg.lpr, "auto_download", _as_bool),
        ("LPR_THREADS", cfg.lpr, "threads", int),
        ("LPR_MIN_DET_SCORE", cfg.lpr, "min_det_score", float),
        ("LPR_MIN_OCR_CONFIDENCE", cfg.lpr, "min_ocr_confidence", float),
        ("LPR_MIN_PLATE_CHARS", cfg.lpr, "min_plate_chars", int),
        ("LPR_MAX_PLATE_CHARS", cfg.lpr, "max_plate_chars", int),
        ("LPR_MIN_PLATE_PX", cfg.lpr, "min_plate_px", int),
        ("LPR_MAX_FRAMES", cfg.lpr, "max_frames", int),
        ("LPR_STATIONARY_COOLDOWN_SECONDS", cfg.lpr, "stationary_cooldown_seconds", int),
        ("LPR_PLATE_FORMATS", cfg.lpr, "plate_formats", str),
        ("LPR_READER", cfg.lpr, "reader", str),
        ("LPR_OPENAI_BASE_URL", cfg.lpr, "openai_base_url", str),
        ("LPR_OPENAI_MODEL", cfg.lpr, "openai_model", str),
        ("LPR_OPENAI_API_KEY", cfg.lpr, "openai_api_key", str),
        ("LPR_OPENAI_MAX_CROPS", cfg.lpr, "openai_max_crops", int),
        ("LPR_OPENAI_TIMEOUT", cfg.lpr, "openai_timeout_seconds", float),
        ("WEBHOOK_URL", cfg.notifier, "webhook_url", str),
        ("MQTT_HOST", cfg.notifier, "mqtt_host", str),
        ("MQTT_PORT", cfg.notifier, "mqtt_port", int),
        ("MQTT_USERNAME", cfg.notifier, "mqtt_username", str),
        ("MQTT_PASSWORD", cfg.notifier, "mqtt_password", str),
        ("MQTT_TOPIC_PREFIX", cfg.notifier, "mqtt_topic_prefix", str),
        ("WEB_ENABLED", cfg.web, "enabled", _as_bool),
        ("WEB_BIND_HOST", cfg.web, "bind_host", str),
        ("WEB_PORT", cfg.web, "port", int),
        ("WEB_ALLOWED_CLIENTS", cfg.web, "allowed_clients", str),
        ("WEB_EXTERNAL_ORIGIN", cfg.web, "external_origin", str),
        ("WEB_EXTERNAL_ORIGINS", cfg.web, "external_origins", _as_str_list),
    ]
    # Dotted paths of every nested section, so an option such as search.translation.enabled
    # can be reported; a top-level-only map raised KeyError for those at startup.
    sections: dict[int, str] = {}
    pending: list[tuple[str, Any]] = [("", cfg)]
    while pending:
        prefix, node = pending.pop()
        for key, value in vars(node).items():
            if is_dataclass(value):
                sections[id(value)] = f"{prefix}{key}"
                pending.append((f"{prefix}{key}.", value))
    for suffix, target, attr, cast in env_map:
        name = env_var(suffix)
        raw_val = os.environ.get(name)
        if not raw_val:
            continue
        ignored = "|" in raw_val and (cast is _as_bool or suffix in _UNRAID_DROPDOWN_ENV)
        value = None if ignored else cast(raw_val)
        old = getattr(target, attr)
        if env_messages is not None and (ignored or value != old):
            section = "" if target is cfg else sections[id(target)]
            key = f"{section}.{attr}" if section else attr
            yaml_section: Any = raw
            for part in section.split(".") if section else ():
                yaml_section = yaml_section.get(part) if isinstance(yaml_section, dict) else None
            in_yaml = isinstance(yaml_section, dict) and yaml_section.get(attr) is not None
            if ignored:
                source = "config.yaml" if in_yaml else "its default"
                env_messages.append((
                    logging.WARNING,
                    f"Ignoring {name} because its value looks like an Unraid option list. "
                    f"Using {key} from {source}.",
                ))
            else:
                source = "config.yaml" if in_yaml else "default"
                env_messages.append((
                    logging.INFO,
                    f"{key}={_format_override_value(attr, value)} from {name} "
                    f"({source}: {_format_override_value(attr, old)})",
                ))
        if not ignored:
            setattr(target, attr, value)

    return cfg.resolve_defaults()
