"""
Tests for the Chatterbox backend's model split and per-request exaggeration.

chatterbox-tts ships two models over one HF repo: the original English
``ChatterboxTTS`` and ``ChatterboxMultilingualTTS``. Only the English one has a
usable ``exaggeration`` control — the multilingual one invents words and
stretches the take at 0.9 and 1.5 (measured, spike 2026-12). So the backend picks
the class per request language, and the two classes take different arguments.

Nothing here downloads weights or touches a GPU: the loader, the model classes
and torch are stubbed.
"""

import asyncio
import sys
import types

import pytest

import backend.backends.chatterbox_backend as cb


# ── language -> class ─────────────────────────────────────────────────


@pytest.mark.parametrize("language", ["en", "EN", "en-US", "en_US", " en ", None])
def test_english_languages_use_the_english_model(language):
    assert cb.uses_english_model(language) is True


@pytest.mark.parametrize("language", ["he", "de", "zh", "pt-BR", "ja"])
def test_other_languages_use_the_multilingual_model(language):
    assert cb.uses_english_model(language) is False


# ── exaggeration clamp ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "given,expected",
    [
        (None, None),
        (0.0, 0.0),
        (0.3, 0.3),
        (1.5, 1.5),
        (1.9, 1.5),
        (-0.5, 0.0),
        ("0.75", 0.75),
    ],
)
def test_clamp_exaggeration(given, expected):
    assert cb.clamp_exaggeration(given) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_clamp_exaggeration_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        cb.clamp_exaggeration(bad)


# ── cache check: each model has its own file list ─────────────────────


@pytest.mark.parametrize("language,expected", [("en", cb._EN_WEIGHT_FILES), ("he", cb._MTL_WEIGHT_FILES)])
def test_cache_check_uses_the_file_list_of_the_model(language, expected, monkeypatch):
    calls = []

    def fake_is_model_cached(repo, *, required_files):
        calls.append((repo, required_files))
        return True

    monkeypatch.setattr(cb, "is_model_cached", fake_is_model_cached)
    backend = cb.ChatterboxTTSBackend()

    assert backend._is_model_cached(language=language) is True
    assert calls == [(cb.CHATTERBOX_HF_REPO, expected)]


def test_english_weight_list_matches_chatterbox_tts_from_pretrained():
    """The list must be what ``ChatterboxTTS.from_pretrained`` actually asks for.

    A missing name here means the load runs with offline mode forced and then
    fails on a hub download; a stale extra name means the model is never
    reported cached.
    """
    assert cb._EN_WEIGHT_FILES == [
        "ve.safetensors",
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "conds.pt",
    ]


# ── loading: class choice and swapping ───────────────────────────────


class _FakeModel:
    """Stand-in for a loaded Chatterbox model."""

    sr = 24000

    def __init__(self, name, calls):
        self.name = name
        self.calls = calls
        self.t3 = types.SimpleNamespace(tfmr=None)
        self.s3gen = None
        self.ve = None

    def generate(self, text, **kwargs):
        self.calls.append((self.name, text, kwargs))
        return [0.0] * 240


def _install_fake_chatterbox(monkeypatch, calls):
    """Replace the two model classes and the heavyweight helpers."""
    made = []

    class _FakeEnglish:
        @classmethod
        def from_pretrained(cls, device):
            made.append("en")
            return _FakeModel("en", calls)

    class _FakeMultilingual:
        @classmethod
        def from_pretrained(cls, device):
            made.append("mtl")
            return _FakeModel("mtl", calls)

    tts_mod = types.ModuleType("chatterbox.tts")
    tts_mod.ChatterboxTTS = _FakeEnglish
    mtl_mod = types.ModuleType("chatterbox.mtl_tts")
    mtl_mod.ChatterboxMultilingualTTS = _FakeMultilingual
    monkeypatch.setitem(sys.modules, "chatterbox", types.ModuleType("chatterbox"))
    monkeypatch.setitem(sys.modules, "chatterbox.tts", tts_mod)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl_mod)

    monkeypatch.setattr(cb, "get_torch_device", lambda **kwargs: "cpu")
    monkeypatch.setattr(cb, "patch_chatterbox_f32", lambda model: None)
    monkeypatch.setattr(cb, "empty_device_cache", lambda device: None)
    monkeypatch.setattr(cb, "manual_seed", lambda seed, device: None)

    class _NullProgress:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(cb, "model_load_progress", lambda name, cached: _NullProgress())
    return made


def test_load_model_picks_the_class_from_the_language(monkeypatch):
    calls = []
    made = _install_fake_chatterbox(monkeypatch, calls)
    backend = cb.ChatterboxTTSBackend()

    asyncio.run(backend.load_model(language="en"))
    assert made == ["en"]
    assert backend._english is True

    asyncio.run(backend.load_model(language="he"))
    # The English weights are freed before the multilingual ones are read.
    assert made == ["en", "mtl"]
    assert backend._english is False


def test_load_model_keeps_a_model_that_matches_the_language(monkeypatch):
    calls = []
    made = _install_fake_chatterbox(monkeypatch, calls)
    backend = cb.ChatterboxTTSBackend()

    asyncio.run(backend.load_model(language="en"))
    asyncio.run(backend.load_model(language="en-US"))
    assert made == ["en"]

    asyncio.run(backend.load_model(language="he"))
    asyncio.run(backend.load_model(language="he"))
    assert made == ["en", "mtl"]


# ── generate: the two classes take different arguments ───────────────


def _loaded_backend(monkeypatch, language):
    calls = []
    _install_fake_chatterbox(monkeypatch, calls)
    backend = cb.ChatterboxTTSBackend()
    asyncio.run(backend.load_model(language=language))
    return backend, calls


def test_english_generate_omits_multilingual_only_arguments(monkeypatch):
    backend, calls = _loaded_backend(monkeypatch, "en")

    asyncio.run(backend.generate("hello", {"ref_audio": None}, language="en", exaggeration=1.2))

    name, text, kwargs = calls[-1]
    assert (name, text) == ("en", "hello")
    assert kwargs["exaggeration"] == 1.2
    assert kwargs["cfg_weight"] == 0.5
    assert kwargs["temperature"] == 0.8
    # The English model has no language_id and no repetition_penalty parameter.
    assert "language_id" not in kwargs
    assert "repetition_penalty" not in kwargs


def test_english_generate_defaults_exaggeration_to_half(monkeypatch):
    backend, calls = _loaded_backend(monkeypatch, "en")

    asyncio.run(backend.generate("hello", {"ref_audio": None}, language="en"))

    assert calls[-1][2]["exaggeration"] == cb.EXAGGERATION_DEFAULT


def test_exaggeration_is_clamped_before_it_reaches_the_model(monkeypatch):
    backend, calls = _loaded_backend(monkeypatch, "en")

    asyncio.run(backend.generate("hello", {"ref_audio": None}, language="en", exaggeration=4.0))

    assert calls[-1][2]["exaggeration"] == cb.EXAGGERATION_MAX


def test_multilingual_generate_keeps_its_own_defaults_and_arguments(monkeypatch):
    backend, calls = _loaded_backend(monkeypatch, "he")

    asyncio.run(backend.generate("שלום", {"ref_audio": None}, language="he", exaggeration=1.4))

    name, text, kwargs = calls[-1]
    assert (name, text) == ("mtl", "שלום")
    assert kwargs["language_id"] == "he"
    assert kwargs["repetition_penalty"] == 2.5
    assert kwargs["cfg_weight"] == 0.7
    assert kwargs["temperature"] == 0.65
    # Not only ignored by the model: the multilingual exaggeration invents words,
    # so a request value must not reach it at all.
    assert kwargs["exaggeration"] == 0.4


def test_generate_switches_models_when_the_language_changes(monkeypatch):
    backend, calls = _loaded_backend(monkeypatch, "en")

    asyncio.run(backend.generate("hello", {"ref_audio": None}, language="en"))
    asyncio.run(backend.generate("hallo", {"ref_audio": None}, language="de"))

    assert [name for name, _, _ in calls] == ["en", "mtl"]


def test_missing_reference_audio_falls_back_to_the_builtin_voice(monkeypatch, tmp_path):
    backend, calls = _loaded_backend(monkeypatch, "en")

    asyncio.run(backend.generate("hello", {"ref_audio": str(tmp_path / "gone.wav")}, language="en"))

    assert calls[-1][2]["audio_prompt_path"] is None


# ── request plumbing: model field and chunk forwarding ───────────────


def test_generation_request_takes_exaggeration_and_defaults_to_none():
    from pydantic import ValidationError

    from backend import models

    req = models.GenerationRequest(profile_id="p1", text="hi", exaggeration=1.2)
    assert req.exaggeration == 1.2
    assert models.GenerationRequest(profile_id="p1", text="hi").exaggeration is None
    with pytest.raises(ValidationError):
        models.GenerationRequest(profile_id="p1", text="hi", exaggeration=1.9)


class _RecordingChunkedBackend:
    """Minimal backend that records how generate_chunked calls it."""

    def __init__(self):
        self.calls = []

    async def generate(self, text, voice_prompt, language="en", seed=None, instruct=None, **kwargs):
        self.calls.append(dict(language=language, seed=seed, instruct=instruct, **kwargs))
        return [0.0] * 100, 24000


def test_generate_chunked_forwards_exaggeration_when_set():
    from backend.utils.chunked_tts import generate_chunked

    backend = _RecordingChunkedBackend()
    asyncio.run(generate_chunked(backend, "one line", {}, language="en", exaggeration=0.9))
    assert backend.calls[0]["exaggeration"] == 0.9


def test_generate_chunked_does_not_pass_exaggeration_when_unset():
    """Engines without the argument must be called exactly as before."""
    from backend.utils.chunked_tts import generate_chunked

    backend = _RecordingChunkedBackend()
    asyncio.run(generate_chunked(backend, "one line", {}, language="en"))
    assert "exaggeration" not in backend.calls[0]
