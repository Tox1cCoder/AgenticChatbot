"""Automatic function calling must be refused on every direct-SDK path.

``google-genai`` enables AFC by default and will execute any Python callable in
``tools`` itself, bypassing this product's own tool loop -- authorization,
approval, mutation receipts, artifacts and the execution budget all live there.
It also prints a notice on every ``generate_content``/``generate_content_stream``
call while enabled.

These are the live calls this codebase makes into the SDK itself: image
generation, follow-up suggestions, and document image captioning. Each is
driven with a fake client that captures the config it sends, and judged by the
SDK's own predicate (``_extra_utils.should_disable_afc``) rather than by field
shape. The LangChain-mediated path is covered by
``test_gemini_afc_refused_through_langchain``.
"""

from __future__ import annotations

from types import SimpleNamespace

from google.genai import _extra_utils


class _CapturingModels:
    def __init__(self, response) -> None:
        self.configs: list = []
        self._response = response

    def generate_content(self, **kwargs):
        self.configs.append(kwargs.get("config"))
        return self._response


def test_image_generation_refuses_afc():
    from app.ai.image_generation.gemini import GeminiImageProvider
    from app.ai.image_generation.models import ImageGenerationRequest

    provider = GeminiImageProvider(client=SimpleNamespace())
    config = provider._build_config(ImageGenerationRequest(prompt="a fox", model="gemini-image"))

    assert _extra_utils.should_disable_afc(config)


def test_follow_up_suggestions_refuse_afc():
    from app.ai.suggestion_generator import SuggestionGenerator

    models = _CapturingModels(SimpleNamespace(text='["one?"]'))
    generator = SuggestionGenerator.__new__(SuggestionGenerator)
    generator.model_name = "gemini-3-flash-preview"
    generator._suggestion_cache = {}
    generator.client = SimpleNamespace(models=models)

    generator._get_cached_suggestions("key", "prompt")

    assert len(models.configs) == 1
    assert _extra_utils.should_disable_afc(models.configs[0])


def test_document_image_captioning_refuses_afc():
    from app.services.document_processing_service import DocumentProcessingService

    models = _CapturingModels(SimpleNamespace(text="{}", parsed=None))
    service = DocumentProcessingService.__new__(DocumentProcessingService)
    service.recorder = None
    service.gemini_client = SimpleNamespace(models=models)
    service.settings = SimpleNamespace(image_caption_model="gemini-2.5-flash")

    service._request_image_caption(b"\xff\xd8", "image.jpg")

    assert len(models.configs) == 1
    assert _extra_utils.should_disable_afc(models.configs[0])
