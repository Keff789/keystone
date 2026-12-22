"""Main runtime orchestrator wiring discovery, HTTPS mgmt, WSS control, worker, search, and UI."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
from typing import Any

from aiohttp import web
from keystone_perception.onnx_adapters import YoloxOnnxDetector
from keystone_perception.pipeline import PerceptionService, UnsupportedAdapterError

from .acceleration import acceleration_diagnostics
from .aiport import AiPortService, parse_protect_camera_names, poll_protect_camera_names
from .brand import APP_NAME, APP_VERSION
from .config import Config, normalize_camera_id
from .control import ControlService, DeviceStateStore, join_cancelled_task
from .discovery import DiscoveryService, DiscoveryTarget
from .embedder import Embedder, create_embedder
from .enhancer import FaceEnhancer
from .event_clips import EventClips
from .face import FaceRecognizer
from .frame_cache import EventFrameCache
from .history import HistoryStore
from .lpr import LicensePlateRecognizer
from .notifier import EventNotifier
from .ort_runtime import (
    GPU_WATCHDOG,
    coreml_available,
    cuda_available,
    inference_health,
    migraphx_available,
    openvino_available,
)
from .ram_tags import RamTagVocabulary
from .search import SearchService
from .search_db import SearchDbMonitor
from .stt import Transcriber, create_transcriber
from .tls import (
    PeerCertificateError,
    build_client_ssl_context,
    build_server_ssl_context,
    ensure_device_certificate,
    format_endpoint,
    load_or_pin_fingerprint,
)
from .vlm import VisionClient
from .web_ui import create_status_app
from .worker import ACTIVITY_MAX_ITEMS, WorkerService

LOG = logging.getLogger(__name__)


class KeystoneRuntime:
    """Top-level lifecycle manager for all Keystone services."""

    def __init__(
        self,
        config: Config,
        *,
        embedder: Embedder | None = None,
        vision: VisionClient | None = None,
        stt: Transcriber | None = None,
        lpr: LicensePlateRecognizer | None = None,
    ) -> None:
        self.config = config.resolve_defaults()
        ai_key = self.config.device.enabled
        self.store: DeviceStateStore | None = (
            DeviceStateStore(self.config.state_dir, self.config.device.mac) if ai_key else None
        )
        self.history = HistoryStore(self.config.state_dir / "activity.sqlite3")
        token = os.environ.get("KEYSTONE_EVENT_CLIP_TOKEN", "").strip()
        self.event_clips = EventClips(token, self.config.ffmpeg_path) if self.config.web.enabled else None
        self.frame_cache = EventFrameCache() if self.config.web.enabled else None
        self.vocab = RamTagVocabulary()
        self.vision: VisionClient | None = (
            vision
            if vision is not None
            else (VisionClient(self.config.vision, acceleration=self.config.acceleration) if ai_key else None)
        )
        accel = self.config.acceleration
        # Before any model loads: may put every model on the CPU after repeated GPU losses.
        GPU_WATCHDOG.configure(
            self.config.state_dir,
            enabled=accel.restart_on_gpu_loss,
            max_restarts=accel.gpu_loss_max_restarts,
            window_minutes=accel.gpu_loss_window_minutes,
        )
        self.embedder: Embedder | None = (
            embedder
            if embedder is not None
            else (create_embedder(self.config.embeddings, acceleration=accel) if ai_key else None)
        )
        self.notifier = EventNotifier(self.config.notifier)
        self.faces: FaceRecognizer | None = (
            FaceRecognizer(self.config.faces, acceleration=accel)
            if self.config.faces.enabled
            else None
        )
        self.enhancer: FaceEnhancer | None = (
            FaceEnhancer(self.config.enhance, acceleration=accel)
            if ai_key and self.config.enhance.enabled
            else None
        )
        self.stt: Transcriber | None = (
            (stt or create_transcriber(
                self.config.stt, acceleration=accel, vad_model_dir=self.config.aiport.audio_vad_model_dir,
            ))
            if ai_key and self.config.stt.enabled
            else None
        )
        # One shared recognizer (one copy of the weights) for the AI Key worker and the AI Port.
        self.lpr: LicensePlateRecognizer | None = (
            (lpr or LicensePlateRecognizer(self.config.lpr, acceleration=accel))
            if self.config.lpr.enabled
            else None
        )

        self.control: ControlService | None = None
        self.worker: WorkerService | None = None
        self.search: SearchService | None = None
        self.search_db = SearchDbMonitor(self.config)
        self._stopping = False
        self.aiport: AiPortService | None = None
        self.discovery: DiscoveryService | None = None
        self._mgmt_runner: web.AppRunner | None = None
        self._web_runner: web.AppRunner | None = None
        self._camera_names_task: asyncio.Task[None] | None = None
        self._vision_prepare_task: asyncio.Task[None] | None = None
        self._protect_camera_names: dict[str, str] = {}
        self._protect_camera_display_names: dict[str, str] = {}

    def _update_camera_names(self, cameras: Any) -> None:
        self._protect_camera_names, self._protect_camera_display_names = (
            parse_protect_camera_names(cameras, self.config.cameras)
        )

    def _lookup_protect_camera_name(self, camera_id: str) -> str:
        return self._protect_camera_names.get(normalize_camera_id(camera_id), "")

    def _status_cameras(self) -> dict[str, str]:
        if self.aiport is not None:
            attr = "protect_camera_names" if self.config.device.enabled else "paired_protect_camera_names"
            discovered = getattr(self.aiport, attr, None) or {}
        else:
            discovered = self._protect_camera_display_names
        configured_norms = {
            normalize_camera_id(cid)
            for cid, cam in self.config.cameras.items()
            if cam.name
        }
        cameras = {
            cid: name
            for cid, name in discovered.items()
            if name and normalize_camera_id(cid) not in configured_norms
        }
        for cid, cam in self.config.cameras.items():
            if cam.name:
                cameras[cid] = cam.name
        return cameras

    def get_status(self) -> dict[str, Any]:
        ai_key = self.config.device.enabled
        console_info = (self.store.state.get("console_info") or {}) if self.store else {}
        vision_local = getattr(self.vision, "local", None) if ai_key else None
        emb_enabled = ai_key and self.config.embeddings.enabled and self.embedder is not None
        protect_ai = self.control.protect_ai_settings if self.control else {}
        inference = inference_health()
        animals = self.worker.animal_reid if self.worker else None
        return {
            "app": APP_NAME,
            "version": APP_VERSION,
            "mac": self.store.mac if self.store else (self.aiport.mac if self.aiport else ""),
            "advertiseIp": (
                self.config.device.advertise_ip if ai_key else self.config.effective_aiport_advertise_ip
            ),
            "discovery": self.discovery.status() if self.discovery else None,
            "controllerHost": self.config.controller.host,
            "control": {
                "enabled": ai_key,
                "adopted": self.store.adopted if self.store else False,
                "connected": self.control.connected if self.control else False,
                "connections": self.control.connections if self.control else 0,
                "lastError": self.control.last_error if self.control else None,
                "consoleName": console_info.get("consoleName"),
                "protectVersion": console_info.get("protectVersion"),
                "protectAiSettings": protect_ai,
                "protectFaceRecognitionUpdatedAtMs": (
                    self.control.protect_face_recognition_updated_at_ms if self.control else None
                ),
                "commands": dict(self.control.command_counts) if self.control else {},
            },
            "search": {
                "connected": self.search.connected if self.search else False,
                "lastError": self.search.last_error if self.search else None,
                "queriesServed": self.search.queries_served if self.search else 0,
                "imageQueriesServed": self.search.image_queries_served if self.search else 0,
                "semanticIndex": (
                    self.search.semantic_index.status()
                    if self.search
                    else {"ready": False, "supported": False}
                ),
            },
            "searchDb": self.search_db.status(),
            "aiport": self.aiport.status() if self.aiport else {"enabled": False},
            "animalReview": animals is not None,
            "animalReid": animals.status() if animals else {"enabled": False},
            "worker": self.worker.status() if self.worker else {},
            "vision": {
                "provider": self.config.vision.provider if ai_key else "disabled",
                "model": self.config.vision.model if ai_key else "",
                "baseUrl": self.config.vision.base_url if ai_key and vision_local is None else "",
                "frameLayout": self.config.vision.frame_layout,
                "maxFrames": self.config.vision.max_frames,
                "ready": ai_key and getattr(self.vision, "ready", False),
                "lastError": getattr(self.vision, "last_error", None) if ai_key else None,
                **({"local": vision_local.status()} if vision_local is not None else {}),
                **(
                    {"protectAiSummary": protect_ai["aiSummary"]}
                    if ai_key and "aiSummary" in protect_ai
                    else {}
                ),
            },
            "cameras": self._status_cameras(),
            "acceleration": self._acceleration_status(inference),
            "inference": inference,
            "faces": self.faces.status() if self.faces else {"enabled": False},
            "enhance": self.enhancer.status() if self.enhancer else {"enabled": False},
            "stt": self._stt_status(protect_ai),
            "lpr": self._lpr_status(),
            "embeddings": (
                {
                    "enabled": True,
                    "backend": self.config.embeddings.backend,
                    "provider": getattr(self.embedder, "active_provider", "ready"),
                    "retroactiveProcessing": bool(
                        self.control.retroactive_enabled if self.control else False
                    ),
                    "retroactiveMaxQueued": self.config.embeddings.retroactive_max_queued,
                    "retroactiveBatchDelayMs": self.config.embeddings.retroactive_batch_delay_ms,
                    **(self.embedder.status() if hasattr(self.embedder, "status") else {}),
                }
                if emb_enabled
                else {"enabled": False}
            ),
        }

    def _acceleration_status(self, inference: dict[str, dict[str, Any]]) -> dict[str, Any]:
        accel = self.config.acceleration
        active: dict[str, str] = {}
        if self.config.device.enabled and self.config.embeddings.enabled and self.embedder is not None:
            active["embeddingsVision"] = str(getattr(self.embedder, "active_provider", "unloaded"))
            text_prov = getattr(self.embedder, "text_active_provider", None)
            if text_prov is not None:
                active["embeddingsText"] = str(text_prov)
        if self.aiport is not None:
            det = getattr(self.aiport, "detector", None)
            if det is not None:
                active["aiportDetector"] = str(getattr(det, "active_provider", "unloaded"))
        if self.faces is not None:
            active["faceDetector"] = str(
                getattr(self.faces.analyzer, "detector_provider", "unloaded")
            )
            active["faceRecognizer"] = str(
                getattr(self.faces.analyzer, "recognizer_provider", "unloaded")
            )
        if self.lpr is not None:
            active["lprDetector"] = str(getattr(self.lpr, "detector_provider", "unloaded"))
            active["lprOcr"] = str(getattr(self.lpr, "ocr_provider", "unloaded"))
        if self.enhancer is not None:
            active["faceEnhancer"] = str(getattr(self.enhancer, "active_provider", "unloaded"))
        vision_local = getattr(self.vision, "local", None)
        if vision_local is not None:
            active["visionCaptioner"] = vision_local.active_provider
        if self.stt is not None:
            enc_prov = getattr(self.stt, "encoder_provider", None)
            dec_prov = getattr(self.stt, "decoder_provider", None)
            if enc_prov is not None:
                active["sttEncoder"] = str(enc_prov)
            if dec_prov is not None:
                active["sttDecoder"] = str(dec_prov)
        return {
            "enabled": accel.enabled,
            "provider": accel.provider,
            "openvinoAvailable": openvino_available(),
            "openvinoDevice": accel.openvino_device,
            "cacheDir": accel.openvino_cache_dir,
            "precision": accel.openvino_precision,
            "gpuLargeAllocations": accel.openvino_gpu_large_allocations,
            "coremlAvailable": coreml_available(),
            "coremlComputeUnits": accel.coreml_compute_units,
            "coremlModelFormat": accel.coreml_model_format,
            "coremlCacheDir": accel.coreml_cache_dir,
            "cudaAvailable": cuda_available(),
            "migraphxAvailable": migraphx_available(),
            "migraphxPrecision": accel.migraphx_precision,
            "migraphxCacheDir": accel.migraphx_cache_dir,
            "ffmpegHwaccel": accel.ffmpeg_hwaccel,
            "ffmpegDevice": accel.ffmpeg_device,
            "activeProviders": active,
            "fallbacks": {
                label: {
                    "requestedProvider": model["requestedProvider"],
                    "reason": model["fallbackReason"],
                }
                for label, model in inference.items() if model["fellBack"]
            },
            **acceleration_diagnostics(accel, self.config.ffmpeg_path),
            "gpuWatchdog": GPU_WATCHDOG.status(),
        }

    def get_activity(self) -> list[dict[str, Any]]:
        return self.history.latest_activity()

    def _live_activity(self) -> list[dict[str, Any]]:
        items = list(self.worker.recent_activity) if self.worker else []
        if self.aiport:
            items.extend(self.aiport.recent_activity)
        items.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
        return items[:ACTIVITY_MAX_ITEMS]

    def _lpr_status(self) -> dict[str, Any]:
        if self.lpr is None:
            return {"enabled": False}
        worker = self.worker.status() if self.worker else {}
        return {
            **self.lpr.status(),
            **worker.get("lprReader", {"reader": "local"}),
            "aiKeyEvents": worker.get("lprEvents", 0),
            "aiKeyPlates": worker.get("lprPlates", 0),
            "aiKeyUploads": worker.get("lprUploads", 0),
        }

    def _stt_status(self, protect_ai: dict[str, bool]) -> dict[str, Any]:
        if self.stt is None:
            return {"enabled": False}
        worker = self.worker.status() if self.worker else {}
        return {
            "enabled": True,
            **self.stt.status(),
            **(
                {"protectEnabled": protect_ai["stt"]}
                if "stt" in protect_ai
                else {}
            ),
            "queued": worker.get("sttQueued", 0),
            "active": worker.get("sttActive", 0),
            "completed": worker.get("sttCompleted", 0),
            "failed": worker.get("sttFailed", 0),
            "segments": worker.get("sttSegments", 0),
            "empty": worker.get("sttEmpty", 0),
        }

    async def start(self) -> None:
        self._stopping = False
        if self.config.controller.trusted_peers:
            LOG.warning(
                "controller.trusted_peers allows these additional Protect adoption sources: %s. "
                "Behind a shared NAT gateway, any host on that network arrives with the same IP.",
                ", ".join(self.config.controller.trusted_peers),
            )
        ai_key = self.config.device.enabled

        # Pin controller TLS fingerprints (control/media share :7442/:7444; search :7443 may differ)
        controller = self.config.controller
        try:
            control_fp, _ = await asyncio.to_thread(
                load_or_pin_fingerprint,
                self.config.state_dir,
                "control",
                controller.host,
                controller.control_port,
                configured_fingerprint=controller.control_fingerprint,
                auto_pin=controller.auto_pin_tls,
            )
        except PeerCertificateError as exc:
            endpoint = format_endpoint(controller.host, controller.control_port)
            reason = str(exc.__cause__ or exc)
            msg = (
                f"Could not fetch UniFi Protect control TLS certificate from {endpoint} ({reason}). "
                "Check controller.host (controller_ip in Home Assistant) and verify firewall rules "
                f"allow TCP {controller.control_port} from Keystone to Protect (on a UniFi gateway "
                "running Protect across VLANs, allow traffic to the Gateway zone / LAN Local, "
                "not only inter-VLAN rules)."
            )
            LOG.error("%s", msg)
            if isinstance(exc, TimeoutError):
                raise TimeoutError(msg) from exc
            raise PeerCertificateError(msg) from exc

        search_fp: str | None = None
        client_ssl = None
        server_ssl = None
        if ai_key:
            assert self.store is not None
            assert self.embedder is not None
            cert_path, key_path = ensure_device_certificate(
                self.config.state_dir, self.store.mac, self.config.device.advertise_ip
            )
            client_ssl = build_client_ssl_context(cert_path, key_path)
            server_ssl = (
                build_server_ssl_context(cert_path, key_path)
                if self.config.device.mgmt_use_tls
                else None
            )
            if self.config.embeddings.enabled:
                try:
                    search_fp, _ = await asyncio.to_thread(
                        load_or_pin_fingerprint,
                        self.config.state_dir,
                        "search",
                        self.config.controller.host,
                        self.config.controller.search_port,
                        configured_fingerprint=self.config.controller.search_fingerprint,
                        auto_pin=self.config.controller.auto_pin_tls,
                    )
                except Exception as exc:
                    LOG.warning(
                        "Could not fetch search port :%d cert at startup (%s); will retry pinning when connecting",
                        self.config.controller.search_port,
                        exc,
                    )
                # Warm up CLIP embedder in background or upfront so Find Anything answers immediately
                await self.embedder.prepare()

        # Face models + gallery. Failures degrade to "no identities" instead of blocking captions.
        if self.faces is not None:
            try:
                await self.faces.prepare()
            except Exception as exc:
                self.faces.last_error = str(exc)
                LOG.error("Face recognition disabled: %s", exc)

        # Face enhancement loads lazily on the first enhanceImage unless preload is requested.
        if self.enhancer is not None and self.config.enhance.preload:
            try:
                await self.enhancer.prepare()
            except Exception as exc:
                self.enhancer.last_error = str(exc)
                LOG.error("Face enhancer preload failed (will retry on demand): %s", exc)

        # Whisper model download/load. Failures are logged; jobs still answer Protect with an
        # empty transcript (the transcriber retries prepare() lazily on the next job).
        if self.stt is not None:
            try:
                await self.stt.prepare()
            except Exception as exc:
                LOG.error("Speech-to-text model not ready: %s", exc)

        # License plate models. A failure leaves LPR off for the AI Port (which only runs a
        # ready recognizer); AI Key jobs retry prepare() lazily on the next vehicle event.
        if self.lpr is not None:
            try:
                await self.lpr.prepare()
            except Exception as exc:
                LOG.error("License plate recognition not ready: %s", exc)

        # Built-in caption model: a first download takes minutes, so it loads in the background.
        # Captions wait for it; everything else starts now. Errors show in the vision status.
        if self.vision is not None and getattr(self.vision, "local", None) is not None:
            self._vision_prepare_task = asyncio.create_task(self.vision.prepare())

        if ai_key:
            assert self.store is not None
            assert self.vision is not None
            assert self.embedder is not None
            assert client_ssl is not None
            self.worker = WorkerService(
                self.config,
                self.store,
                self.vision,
                self.embedder,
                self.vocab,
                self.notifier,
                client_ssl_context=client_ssl,
                media_fingerprint=control_fp,
                faces=self.faces,
                enhancer=self.enhancer,
                stt=self.stt,
                lpr=self.lpr,
                history=self.history,
                frame_cache=self.frame_cache,
                event_clips=self.event_clips,
                on_indexed_delivery=(
                    self.search_db.record_indexed_delivery if self.search_db.monitored else None
                ),
            )
            self.search = SearchService(
                self.config,
                self.store,
                self.embedder,
                self.vocab,
                client_ssl_context=client_ssl,
                search_fingerprint=search_fp,
                media_fingerprint=control_fp,
            )

            async def _on_adopted() -> None:
                if not self._stopping and self.search is not None:
                    await self.search.start()

            def _on_reset_notify() -> None:
                if self.discovery is not None:
                    self.discovery.ensure_unicast_announce_loop()

            async def _on_reset() -> None:
                if self.search is not None:
                    await self.search.stop()

            self.control = ControlService(
                self.config,
                self.store,
                client_ssl_context=client_ssl,
                expected_fingerprint=control_fp,
                job_handler=self.worker.submit,
                queue_status=self.worker.status,
                on_adopted=_on_adopted,
                on_reset=_on_reset,
                on_reset_notify=_on_reset_notify,
            )

            if self.worker.animal_reid is not None:
                self.worker.animal_reid.protect_allowed = self.control.allows_animal_summary
                try:
                    await asyncio.to_thread(self.worker.animal_reid.store.initialize)
                except Exception:
                    LOG.warning("Animal integration settings unavailable, keeping publication off")

            # 1. Start HTTPS management API (/api/info, /api/adopt)
            mgmt_app = self.control.create_mgmt_app()
            self._mgmt_runner = web.AppRunner(mgmt_app, access_log=None)
            await self._mgmt_runner.setup()
            mgmt_site = web.TCPSite(
                self._mgmt_runner,
                host=self.config.device.bind_host,
                port=self.config.device.mgmt_port,
                ssl_context=server_ssl,
            )
            try:
                await mgmt_site.start()
            except OSError as exc:
                await self._mgmt_runner.cleanup()
                self._mgmt_runner = None
                if exc.errno == errno.EADDRINUSE:
                    msg = (
                        f"AI Key management listener failed to bind "
                        f"{self.config.device.bind_host}:{self.config.device.mgmt_port} "
                        "(address already in use). UniFi Protect always connects to an AI Key on TCP 8080, "
                        "so changing device.mgmt_port will fail adoption. Move the other service off that "
                        "port (in Home Assistant, change that app's host port in its Network settings), "
                        "set device.bind_host to a dedicated LAN IP, or run Keystone on a dedicated IP "
                        "(Docker macvlan)."
                    )
                    LOG.error("%s", msg)
                    raise OSError(exc.errno, msg) from exc
                raise
            LOG.info(
                "Management %s listening on %s:%d",
                "HTTPS" if server_ssl else "HTTP",
                self.config.device.bind_host,
                self.config.device.mgmt_port,
            )

        # 2. Start optional status web UI
        if self.config.web.enabled:
            await asyncio.to_thread(
                acceleration_diagnostics, self.config.acceleration, self.config.ffmpeg_path,
            )
            # The dashboard starts before AI Port. Resolve its detector on first use.
            def live_detector():
                detector = getattr(self.aiport, "detector", None)
                if detector is None:
                    raise UnsupportedAdapterError("YOLOX unavailable")
                return YoloxOnnxDetector(detector)

            ui_app = create_status_app(
                self.get_status,
                lambda: list(self.worker.recent_events) if self.worker else [],
                self._live_activity,
                history=self.history,
                allowed_clients=self.config.web.allowed_clients,
                external_origin=self.config.web.external_origin,
                external_origins=self.config.web.external_origins,
                vision_slot=self.worker.dashboard_vision_slot if self.worker else None,
                perception=PerceptionService(
                    self.vision, detectors={"yolox": live_detector}, max_concurrent_analyses=2,
                ),
                ffmpeg=self.config.ffmpeg_path,
                animal_shadow=self.worker.animal_reid if self.worker else None,
                frame_cache=self.frame_cache,
                event_clips=self.event_clips,
            )
            self._web_runner = web.AppRunner(ui_app, access_log=None)
            await self._web_runner.setup()
            ui_site = web.TCPSite(
                self._web_runner,
                host=self.config.web.bind_host,
                port=self.config.web.port,
            )
            try:
                await ui_site.start()
            except OSError as exc:
                await self._web_runner.cleanup()
                self._web_runner = None
                if exc.errno == errno.EADDRINUSE:
                    msg = (
                        f"Status UI failed to bind {self.config.web.bind_host}:{self.config.web.port} "
                        "(address already in use). Change web.port or set web.enabled: false."
                    )
                    LOG.error("%s", msg)
                    raise OSError(exc.errno, msg) from exc
                raise
            LOG.info(
                "Status UI listening on http://%s:%d",
                self.config.web.bind_host,
                self.config.web.port,
            )

        # 3. Start worker, optional AI Port X, UDP discovery, control WSS, and search WSS
        if self.worker is not None:
            await self.worker.start()

        if self.config.aiport.enabled:
            def _on_aiport_reset() -> None:
                if self.discovery is not None:
                    self.discovery.ensure_unicast_announce_loop()

            self.aiport = AiPortService(
                self.config,
                expected_fingerprint=control_fp,
                history=self.history,
                face_recognizer=self.faces,  # shared instance: zero duplicate model RAM
                lpr=self.lpr,  # shared instance: zero duplicate model RAM
                embedder=self.embedder if self.config.embeddings.enabled else None,
                on_reset=_on_aiport_reset,
            )
            if self.worker is not None:
                self.worker.detector = getattr(self.aiport, "detector", None)
                self.worker.wait_for_live_detection = self.aiport.wait_for_detection_idle
                self.worker.camera_name_lookup = getattr(
                    self.aiport, "lookup_protect_camera_name", None
                )
            await self.aiport.start()
        elif self.config.controller.api_key:
            if self.worker is not None:
                self.worker.camera_name_lookup = self._lookup_protect_camera_name
            self._camera_names_task = asyncio.create_task(
                poll_protect_camera_names(self.config, self._update_camera_names),
                name="keystone-camera-names",
            )

        if self.config.device.discovery_enabled:
            targets: list[DiscoveryTarget] = []
            if self.control is not None and self.store is not None:
                store = self.store
                targets.append(
                    DiscoveryTarget(
                        mac=store.mac,
                        advertise_ip=self.config.device.advertise_ip,
                        hostname=self.config.device.hostname,
                        info_provider=self.control.get_info,
                        adopted_provider=lambda: store.adopted,
                    )
                )
            if self.aiport is not None:
                aiport = self.aiport
                targets.append(
                    DiscoveryTarget(
                        mac=aiport.mac,
                        advertise_ip=aiport.advertise_ip,
                        hostname=self.config.aiport.hostname,
                        info_provider=aiport.get_discovery_info,
                        adopted_provider=lambda: aiport.adopted,
                    )
                )
            self.discovery = DiscoveryService(
                port=self.config.device.discovery_port,
                targets=targets,
                unicast_controller_host=self.config.controller.host,
                unicast_controller_port=self.config.device.discovery_controller_port,
            )
            await self.discovery.start()

        if self.control is not None:
            await self.search_db.start(self.control)
            if not self._stopping:
                await self.control.start()
        if not self._stopping and self.search is not None and self.config.embeddings.enabled:
            await self.search.start()

        if self.store is not None:
            LOG.info(
                "%s v%s ready (MAC=%s, IP=%s, controller=%s, adopted=%s, aiport=%s)",
                APP_NAME,
                APP_VERSION,
                self.store.mac,
                self.config.device.advertise_ip,
                self.config.controller.host,
                self.store.adopted,
                self.aiport.mac if self.aiport else "disabled",
            )
        else:
            LOG.info(
                "%s v%s ready (AI-Port-only mode, IP=%s, controller=%s, aiport=%s)",
                APP_NAME,
                APP_VERSION,
                self.config.effective_aiport_advertise_ip,
                self.config.controller.host,
                self.aiport.mac if self.aiport else "disabled",
            )

    async def stop(self) -> None:
        # Keep the service reachable if an await is interrupted and shutdown must be retried.
        self._stopping = True
        if self.control is not None:
            self.control.on_adopted = None
        close_flv_sinks = getattr(self.aiport, "close_flv_sinks", None)
        if close_flv_sinks is not None:
            await close_flv_sinks()
        if self._mgmt_runner is not None:
            await self._mgmt_runner.cleanup()
            self._mgmt_runner = None
        await self.search_db.stop()
        if self.control is not None:
            await self.control.stop()
        if self.search is not None:
            await self.search.stop()
            self.search = None
        aiport_cleanup_ok = True
        if self.discovery is not None:
            await self.discovery.stop()
            self.discovery = None
        camera_names_task = getattr(self, "_camera_names_task", None)
        if camera_names_task is not None:
            camera_names_task.cancel()
            await join_cancelled_task(camera_names_task)
            self._camera_names_task = None
        vision_prepare_task = getattr(self, "_vision_prepare_task", None)
        if vision_prepare_task is not None:
            # Cancelling the task can't stop its worker thread; signal the load first so it stops
            # at its next stage instead of compiling on and publishing a model after close().
            self.vision.begin_shutdown()
            vision_prepare_task.cancel()
            await join_cancelled_task(vision_prepare_task)
            self._vision_prepare_task = None
        if self.aiport is not None:
            aiport_cleanup_ok = await self.aiport.stop()
            if aiport_cleanup_ok:
                self.aiport = None
        if self.worker is not None:
            await self.worker.stop()
        if self._web_runner is not None:
            await self._web_runner.cleanup()
            self._web_runner = None
        if self.enhancer is not None:
            await self.enhancer.close()
        if self.vision is not None:
            await self.vision.close()
        if self.embedder is not None:
            await self.embedder.close()
        if self.stt is not None:
            await self.stt.close()
        await self.notifier.close()
        self.history.close()
        if not aiport_cleanup_ok:
            LOG.error(
                "AI Port shutdown left camera retirements incomplete; service retained for retry"
            )
