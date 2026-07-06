import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from google.genai import types

@pytest.fixture(autouse=True)
def mock_google_auth():
    """Mock google auth globally for integration tests to prevent DefaultCredentialsError"""
    import google.auth
    credentials_mock = MagicMock()
    credentials_mock.quota_project_id = "dummy-project"
    
    with patch("google.auth.default", return_value=(credentials_mock, "dummy-project")):
        yield

@pytest.fixture(autouse=True)
def mock_gemini_client():
    """Mock google.genai.Client to avoid actual API calls to Gemini/Vertex AI"""
    
    async def mock_generate_content_stream(*args, **kwargs):
        async def response_generator():
            config = kwargs.get('config')
            is_classifier = False
            if config and getattr(config, 'response_schema', None) is not None:
                is_classifier = True
                
            if is_classifier:
                text_content = '{"intent": "standard"}'
            else:
                text_content = "This is a mock retention response."
                
            candidate = types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text_content)]
                ),
                finish_reason=types.FinishReason.STOP,
            )
            response = types.GenerateContentResponse(
                candidates=[candidate],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    candidates_token_count=10,
                    prompt_token_count=10,
                    total_token_count=20,
                ),
                model_version="mock-model",
            )
            yield response
            
        return response_generator()

    async def mock_generate_content(*args, **kwargs):
        config = kwargs.get('config')
        is_classifier = False
        if config and getattr(config, 'response_schema', None) is not None:
            is_classifier = True
            
        if is_classifier:
            text_content = '{"intent": "standard"}'
        else:
            text_content = "This is a mock retention response."
            
        candidate = types.Candidate(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=text_content)]
            ),
            finish_reason=types.FinishReason.STOP,
        )
        response = types.GenerateContentResponse(
            candidates=[candidate],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                candidates_token_count=10,
                prompt_token_count=10,
                total_token_count=20,
            ),
            model_version="mock-model",
        )
        return response

    mock_client = MagicMock()
    mock_client.aio.models.generate_content_stream = mock_generate_content_stream
    mock_client.aio.models.generate_content = mock_generate_content

    with patch("google.genai.Client", return_value=mock_client):
        yield
