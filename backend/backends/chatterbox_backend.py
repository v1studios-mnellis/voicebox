"""
Chatterbox TTS backend implementation.

Wraps chatterbox-tts for zero-shot voice cloning, with the weights chosen by the
requested language:

* ``en`` -> ``ChatterboxTTS``, the original English model. Its ``exaggeration``
  parameter re-conditions the reference take per call, so it changes delivery
  colour: measured F0 111 Hz at 0.3 -> 139 Hz at 1.2 with speaker similarity
  0.93 -> 0.85 against the reference. Wording is unchanged, but duration is
  **not** invariant -- the same line at seed 7 ran 3.32 s at 0.3 and 2.56 s at
  1.5 -- so this is colour with a length side effect, not a pure colour knob.
* every other language -> ``ChatterboxMultilingualTTS`` (23 languages, Hebrew
  tuned here). The multilingual model's ``exaggeration`` invents words and
  stretches the take (0.9 and 1.5 both measured), so it keeps the fixed
  per-language value it has always used and ignores the request field.

Forces CPU on macOS due to known MPS tensor issues.

The English model builds a Perth watermarker in its constructor (an inaudible
watermark, bundled weights, CPU only). It needs ``setuptools`` (for
``pkg_resources``) and ``pyyaml``; without them ``perth.PerthImplicitWatermarker``
is ``None`` and loading the English model raises ``TypeError``.
"""

import asyncio
import logging
import math
import threading
from pathlib import Path
from typing import ClassVar, List, Optional, Tuple

import numpy as np

from . import TTSBackend
from .base import (
    is_model_cached,
    get_torch_device,
    empty_device_cache,
    manual_seed,
    combine_voice_prompts as _combine_voice_prompts,
    model_load_progress,
    patch_chatterbox_f32,
)

logger = logging.getLogger(__name__)

CHATTERBOX_HF_REPO = "ResembleAI/chatterbox"

# The files ChatterboxMultilingualTTS.from_pretrained() downloads, as of
# chatterbox-tts 0.1.7 (mtl_tts.py allow_patterns). The load runs with HF
# offline mode forced when this reports cached, so a partial snapshot must not
# count as cached -- if upstream adds a file to that list, add it here too.
_MTL_WEIGHT_FILES = [
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "ve.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
]

# The files ChatterboxTTS.from_pretrained() downloads, as of chatterbox-tts
# 0.1.7 (tts.py). A different weight format from the multilingual list above --
# .safetensors for the three models -- and neither list is a subset of the
# other, so the cache check is per model.
_EN_WEIGHT_FILES = [
    "ve.safetensors",
    "t3_cfg.safetensors",
    "s3gen.safetensors",
    "tokenizer.json",
    "conds.pt",
]

# The range both models accept for `exaggeration`; the English model is measured
# over exactly this span (spike 2026-12: 0.3 -> 1.5). Out-of-range values are
# clamped rather than trusted: the frontend and the factory both validate, but a
# direct API caller may not.
EXAGGERATION_MIN = 0.0
EXAGGERATION_MAX = 1.5
EXAGGERATION_DEFAULT = 0.5


def uses_english_model(language: Optional[str]) -> bool:
    """Whether a language code selects the English model.

    The multilingual model speaks English too, so the split has to be explicit:
    only ``en`` (with any region or script tag) takes the English weights, and
    no language at all means the ``en`` default.
    """
    code = (language or "en").strip().lower().replace("_", "-").split("-")[0]
    return code == "en"


def clamp_exaggeration(value: Optional[float]) -> Optional[float]:
    """Clamp a caller's ``exaggeration`` into ``EXAGGERATION_MIN..EXAGGERATION_MAX``.

    ``None`` means "use the engine default" and passes through. A NaN or
    infinite value raises: clamping it would quietly deliver the default and
    hide a broken client, and passing it on would produce a garbage take.
    """
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"exaggeration must be a finite number, got {value!r}")
    return min(EXAGGERATION_MAX, max(EXAGGERATION_MIN, value))


class ChatterboxTTSBackend:
    """Chatterbox TTS backend for voice cloning (English or multilingual)."""

    # Class-level lock for torch.load monkey-patching
    _load_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self):
        self.model = None
        self.model_size = "default"
        self._device = None
        self._model_load_lock = asyncio.Lock()
        # Which model `self.model` is: True for the English weights, False for
        # the multilingual ones, None before the first load.
        self._english: Optional[bool] = None

    def _get_device(self) -> str:
        return get_torch_device(force_cpu_on_mac=True, allow_xpu=True)

    def is_loaded(self) -> bool:
        return self.model is not None

    def _get_model_path(self, model_size: str = "default") -> str:
        return CHATTERBOX_HF_REPO

    def _is_model_cached(self, model_size: str = "default", language: Optional[str] = None) -> bool:
        files = _EN_WEIGHT_FILES if uses_english_model(language) else _MTL_WEIGHT_FILES
        return is_model_cached(CHATTERBOX_HF_REPO, required_files=files)

    async def load_model(self, model_size: str = "default", language: Optional[str] = None) -> None:
        """Load the model for `language` (English when it is not given).

        The two models are separate sets of weights, so asking for another
        language unloads the current one first: holding both would need ~5 GB of
        VRAM for no gain, and this stack runs on a small card.
        """
        english = uses_english_model(language)
        if self.model is not None and self._english == english:
            return
        async with self._model_load_lock:
            if self.model is not None and self._english == english:
                return
            await asyncio.to_thread(self._load_model_sync, english)

    def _load_model_sync(self, english: bool):
        """Synchronous model loading."""
        model_name = "chatterbox-tts"
        is_cached = self._is_model_cached(language="en" if english else None)

        if self.model is not None:
            # Free the other model's weights and device memory before the new
            # ones are read; two of these do not fit on an 8 GB card.
            self.unload_model()

        with model_load_progress(model_name, is_cached):
            device = self._get_device()
            self._device = device
            logger.info(f"Loading {'Chatterbox English' if english else 'Chatterbox Multilingual'} TTS on {device}...")

            import torch
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            from chatterbox.tts import ChatterboxTTS

            model_class = ChatterboxTTS if english else ChatterboxMultilingualTTS
            if device == "cpu":
                _orig_torch_load = torch.load

                def _patched_load(*args, **kwargs):
                    kwargs.setdefault("map_location", "cpu")
                    return _orig_torch_load(*args, **kwargs)

                with ChatterboxTTSBackend._load_lock:
                    torch.load = _patched_load
                    try:
                        model = model_class.from_pretrained(device=device)
                    finally:
                        torch.load = _orig_torch_load
            else:
                model = model_class.from_pretrained(device=device)

            # Fix sdpa attention for output_attentions support
            t3_tfmr = model.t3.tfmr
            if hasattr(t3_tfmr, "config") and hasattr(t3_tfmr.config, "_attn_implementation"):
                t3_tfmr.config._attn_implementation = "eager"
                for layer in getattr(t3_tfmr, "layers", []):
                    if hasattr(layer, "self_attn"):
                        layer.self_attn._attn_implementation = "eager"

            patch_chatterbox_f32(model)
            self.model = model
            self._english = english

        logger.info(f"{'Chatterbox English' if english else 'Chatterbox Multilingual'} TTS loaded successfully")

    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self.model is not None:
            device = self._device
            del self.model
            self.model = None
            self._english = None
            self._device = None
            empty_device_cache(device)
            logger.info("Chatterbox unloaded")

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """
        Create voice prompt from reference audio.

        Chatterbox processes reference audio at generation time, so the
        prompt just stores the file path. The actual audio is loaded by
        model.generate() via audio_prompt_path.
        """
        voice_prompt = {
            "ref_audio": str(audio_path),
            "ref_text": reference_text,
        }
        return voice_prompt, False

    async def combine_voice_prompts(
        self,
        audio_paths: List[str],
        reference_texts: List[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, reference_texts)

    # Per-language generation defaults. Lower temp + higher cfg = clearer speech.
    # Multilingual only: the English model takes cfg_weight/temperature from the
    # global row and has no language_id or repetition_penalty argument at all.
    _LANG_DEFAULTS: ClassVar[dict] = {
        "he": {
            "exaggeration": 0.4,
            "cfg_weight": 0.7,
            "temperature": 0.65,
            "repetition_penalty": 2.5,
        },
    }
    _GLOBAL_DEFAULTS: ClassVar[dict] = {
        "exaggeration": EXAGGERATION_DEFAULT,
        "cfg_weight": 0.5,
        "temperature": 0.8,
        "repetition_penalty": 2.0,
    }

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        exaggeration: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate audio using Chatterbox TTS.

        Args:
            text: Text to synthesize
            voice_prompt: Dict with ref_audio path
            language: BCP-47 language code; `en` uses the English model
            seed: Random seed for reproducibility
            instruct: Unused (protocol compatibility)
            exaggeration: Delivery intensity, clamped to 0.0-1.5. English model
                only -- the multilingual model's exaggeration is not usable, so
                it keeps its per-language default. None means the default (0.5).

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        await self.load_model(language=language)

        ref_audio = voice_prompt.get("ref_audio")
        if ref_audio and not Path(ref_audio).exists():
            logger.warning(f"Reference audio not found: {ref_audio}")
            ref_audio = None

        # Merge language-specific defaults with global defaults
        lang_defaults = self._LANG_DEFAULTS.get(language, self._GLOBAL_DEFAULTS)
        english = self._english is True
        requested = clamp_exaggeration(exaggeration)
        if not english and requested is not None:
            logger.debug(
                "[Chatterbox] exaggeration %s ignored: the multilingual model has no usable intensity control",
                requested,
            )
        exaggeration_value = lang_defaults["exaggeration"] if not english else (
            EXAGGERATION_DEFAULT if requested is None else requested
        )

        def _generate_sync():
            import torch

            if seed is not None:
                manual_seed(seed, self._device)

            logger.info(f"[Chatterbox] Generating: lang={language} exaggeration={exaggeration_value}")

            kwargs = dict(
                audio_prompt_path=ref_audio,
                exaggeration=exaggeration_value,
                cfg_weight=lang_defaults["cfg_weight"],
                temperature=lang_defaults["temperature"],
            )
            if not english:
                # The English model takes neither: its tokenizer is fixed to
                # English and it has no repetition_penalty parameter.
                kwargs["language_id"] = language
                kwargs["repetition_penalty"] = lang_defaults["repetition_penalty"]

            with torch.inference_mode():
                wav = self.model.generate(text, **kwargs)

                # Convert tensor -> numpy
                if isinstance(wav, torch.Tensor):
                    audio = wav.squeeze().cpu().numpy().astype(np.float32)
                else:
                    audio = np.asarray(wav, dtype=np.float32)

            sample_rate = getattr(self.model, "sr", None) or getattr(self.model, "sample_rate", 24000)

            return audio, sample_rate

        return await asyncio.to_thread(_generate_sync)
