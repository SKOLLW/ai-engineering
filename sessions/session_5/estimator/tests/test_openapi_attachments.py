"""OpenAPI schema guard for the session estimate endpoint."""

from app.main import app


def test_attachments_is_plain_array_for_swagger_file_picker() -> None:
    """Regression guard for the Swagger file-picker bug.

    `list[UploadFile] | None` publishes `anyOf`, and Swagger UI then sends
    the file as a plain string (422). The field must be a plain array.
    """
    app.openapi_schema = None
    schema = app.openapi()
    body = schema["paths"]["/sessions/{session_id}/estimate"]["post"]["requestBody"]["content"][
        "multipart/form-data"
    ]["schema"]
    name = body["$ref"].rsplit("/", 1)[-1]
    prop = schema["components"]["schemas"][name]["properties"]["attachments"]
    assert prop["type"] == "array"
    assert "anyOf" not in prop
