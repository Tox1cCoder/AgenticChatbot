import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import CustomHTTPException
from app.schemas.responses import ApiResponse
from app.schemas.responses.api_response import ApiErrorResponse
from app.utils.exception_handler import register_exception_handlers


def test_custom_http_error_envelope_retains_domain_code():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/conflict")
    async def conflict():
        raise CustomHTTPException(409, "Already resolved", "INTERRUPT_ALREADY_RESOLVED")

    response = TestClient(app).get("/conflict")

    assert response.json() == {
        "success": False,
        "code": "INTERRUPT_ALREADY_RESOLVED",
        "message": "Already resolved",
    }


def test_custom_http_error_without_domain_code_omits_code():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/no-domain-code")
    async def no_domain_code():
        raise CustomHTTPException(409, "No domain code")

    response = TestClient(app).get("/no-domain-code")

    assert response.json() == {
        "success": False,
        "message": "No domain code",
    }


def test_code_less_response_model_omits_code():
    app = FastAPI()

    @app.get("/success", response_model=ApiResponse)
    async def success():
        return ApiResponse(success=True, message="OK")

    response = TestClient(app).get("/success")

    assert response.json() == {
        "success": True,
        "message": "OK",
        "data": None,
        "error": None,
    }


# --- exceptions of the framework ----------------------------------------------------


def _answer_to(raised: Exception, method: str = "GET"):
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/raises/{number}")
    def raises(number: int):
        raise raised

    # An exception that reaches the server is the 500 some of these tests rule out.
    return TestClient(app, raise_server_exceptions=False).request(method, "/raises/1")


def test_http_headers_survive():
    limited = HTTPException(429, "Slow down", headers={"Retry-After": "60"})

    assert _answer_to(limited).headers["Retry-After"] == "60"


def test_a_wrong_method_says_which_are_allowed():
    response = _answer_to(HTTPException(429), method="POST")

    assert response.status_code == 405
    assert "GET" in response.headers["Allow"]
    assert response.json() == {
        "success": False,
        "code": "http_error",
        "message": "Method Not Allowed",
    }


@pytest.mark.parametrize(
    "refusal",
    [
        HTTPException(401, "Sign in", headers={"WWW-Authenticate": "Bearer"}),
        StarletteHTTPException(401, "Sign in", headers={"WWW-Authenticate": "Bearer"}),
    ],
    ids=["fastapi", "starlette"],
)
def test_an_authentication_challenge_survives(refusal):
    response = _answer_to(refusal)

    assert (response.status_code, response.headers["WWW-Authenticate"]) == (401, "Bearer")
    assert response.json()["message"] == "Sign in"


def test_a_domain_exception_keeps_its_headers():
    refusal = CustomHTTPException(429, "Slow down", "TOO_MANY")
    refusal.headers = {"Retry-After": "60"}

    response = _answer_to(refusal)

    assert response.headers["Retry-After"] == "60"
    assert response.json()["code"] == "TOO_MANY"


@pytest.mark.parametrize("kind", [HTTPException, CustomHTTPException, StarletteHTTPException])
def test_a_structured_detail_is_passed_on_and_not_an_error_of_ours(kind):
    response = _answer_to(kind(409, {"reason": "ambiguous", "servers": ["a", "b"], "hint": None}))

    assert response.status_code == 409
    body = response.json()
    assert body["success"] is False
    assert body["message"] == "Conflict"
    assert body["error"] == {
        "detail": {"reason": "ambiguous", "servers": ["a", "b"], "hint": None}
    }


def test_a_status_without_a_name_still_has_a_message():
    response = _answer_to(HTTPException(499, ["client", "left"]))

    assert response.status_code == 499
    assert response.json()["message"] == "The request failed."
    assert response.json()["error"] == {"detail": ["client", "left"]}


def test_a_missing_route_and_a_missing_thing_keep_their_codes():
    """Clients tell an old server without a route from a record that is gone."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/thing")
    def thing():
        raise HTTPException(404, "No such thing")

    client = TestClient(app)
    assert client.get("/nowhere").json() == {
        "success": False,
        "code": "not_found",
        "message": "Not Found",
    }
    assert client.get("/thing").json() == {
        "success": False,
        "code": "http_error",
        "message": "No such thing",
    }


@pytest.mark.parametrize("status", [204, 304])
def test_a_status_that_has_no_body_gets_none(status):
    response = _answer_to(HTTPException(status, headers={"ETag": '"1"'}))

    assert (response.status_code, response.content) == (status, b"")
    assert response.headers["ETag"] == '"1"'


def test_a_validation_failure_names_each_field():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/number/{number}")
    def number(number: int):
        return number

    response = TestClient(app).get("/number/one")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_input"
    assert list(response.json()["error"]) == ["path.number"]


def test_the_documented_error_holds_what_the_handlers_send():
    for error in ({"path.number": ["not a number"]}, {"detail": {"reason": "ambiguous"}}):
        ApiErrorResponse(success=False, code="x", message="x", error=error)
