"""HTTP client for Odile Direct."""

import json
import math
import re
from http.client import HTTPException
from io import BytesIO
from itertools import count
from time import monotonic
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BYTES = 8 * 1024 * 1024
_CAUTION = "Check the action status before retrying."
_UNMATCHED = object()
# Dify creates a new client per invocation. RPC IDs must span those instances.
# A retry keeps its business message_id, never its RPC response ID.
_IDS = count(1)


class OdileError(Exception):
    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward credentials or replay an action, even as a GET.
        return None


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Ambiguous JSON object")
    return fields


def _invalid_constant(_value):
    raise ValueError("Non-JSON number")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Number outside the supported range")
    return value


def _parse(data):
    try:
        text = data if isinstance(data, str) else data.decode("utf-8-sig")
        return json.loads(text, object_pairs_hook=_unique_fields,
                          parse_constant=_invalid_constant, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return _UNMATCHED


def _text_documents(text, parts, *, fragments=False):
    """Locate complete JSON documents at block boundaries, ignoring prose."""
    # A hosted mirror can split even a field name or literal. Do not insert a
    # newline inside those tokens. The caller still returns the original prose.
    gap = 0 if fragments else 1
    if fragments:
        text = "".join(parts)
    syntax = json.JSONDecoder(parse_int=str, parse_float=str, parse_constant=str)
    offset = 0
    covered = -1
    for index, part in enumerate(parts):
        end = offset + len(part)
        offset = end + gap
        if index <= covered:  # Nested values in a split document are not separate receipts.
            continue
        candidate = part.removeprefix("\ufeff").lstrip(" \t\r\n")
        if not candidate:
            continue
        try:
            syntax.decode(candidate)
        except json.JSONDecodeError as error:
            # A partial token can report its start instead of the end of the block.
            partial = error.pos == len(candidate) or (fragments and candidate.startswith(("{", "[")))
            if not partial or index + 1 == len(parts):
                continue
        else:
            yield candidate
            continue

        start = end - len(candidate)
        try:
            _, stop = syntax.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        while stop > end:
            index += 1
            end += gap + len(parts[index])
        if not text[stop:end].strip(" \t\r\n"):
            covered = index
            yield text[start:stop]


def _hosted_booking(request):
    # Use the exact skill sent on the wire. Custom servers define their own results.
    if (request.type != "https" or (request.host or "").lower() not in ("odilelabs.com", "odilelabs.com:443")
            or request.selector.partition("?")[0] not in ("/mcp", "/mcp/", "/mcp/direct", "/mcp/direct/")):
        return False
    params = json.loads(request.data)["params"]
    args = params["arguments"]
    return (params["name"] == "send_to_business" and isinstance(args, dict)
            and args.get("skill") in ("book", "book_first_available"))


def _has_error(detail):
    error = detail.get("error")
    return bool(error.strip() if isinstance(error, str) else error)


def _first_object(items):
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return items[0]
    return {}


class _BookingCheck:
    """Compare only the current booking across copies of one tool response."""

    def __init__(self):
        self.confirmed = False
        self.denied = False
        self.booking_id = None

    def _fields(self, fields):
        if fields.get("booked") is True:
            self.confirmed = True
            ident = fields.get("booking_id")
            if isinstance(ident, str) and ident:
                if self.booking_id and self.booking_id != ident:
                    raise OdileError(-32603, f"Conflicting booking IDs. {_CAUTION}")
                self.booking_id = ident
        if fields.get("booked") is False or _has_error(fields):
            self.denied = True

    def check(self, detail):
        self._fields(detail)
        task = detail.get("task")
        if isinstance(task, dict):
            status = task.get("status")
            state = status.get("state") if isinstance(status, dict) else None
            # Completion can mean a fallback message. A deposit can already have an ID.
            if isinstance(state, str) and state.startswith("TASK_STATE_") and state != "TASK_STATE_COMPLETED":
                self.denied = True
            # Later artifacts and parts may describe earlier attempts.
            current = _first_object(task.get("artifacts"))
            data = _first_object(current.get("parts")).get("data")
            if isinstance(data, dict):
                self._fields(data)
        if self.confirmed and self.denied:
            raise OdileError(-32603, f"Conflicting booking result. {_CAUTION}")


def _text_value(parts, booking=None):
    text = "\n".join(parts)
    parsed = _parse(text.removeprefix("\ufeff"))
    if parsed is not _UNMATCHED:
        if booking and isinstance(parsed, dict):
            booking.check(parsed)
        return parsed
    # Prose can surround a receipt spanning several blocks. Never trust the
    # permissive decoder's values, even if the whole reply looks like text.
    try:
        for document in _text_documents(text, parts, fragments=booking is not None):
            detail = _parse(document)
            if detail is _UNMATCHED:
                break
            if booking and isinstance(detail, dict):
                booking.check(detail)
        else:
            return text
    except RecursionError:
        pass
    raise OdileError(-32603, f"Invalid JSON in MCP text. {_CAUTION}")


def _response_id(frame):
    if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or "method" in frame:
        return _UNMATCHED
    # True compares equal to 1. Only integer IDs can match our requests.
    ident = frame.get("id", _UNMATCHED)
    return ident if type(ident) is int or ident is None else _UNMATCHED


def _reply(body, rpc_id, failure, hosted_booking):
    # Check the whole batch before trusting a success that could be contradicted.
    if isinstance(body, list) and sum(_response_id(frame) == rpc_id for frame in body) > 1:
        raise OdileError(failure or -32603, f"Ambiguous JSON-RPC batch. {_CAUTION}")
    for frame in body if isinstance(body, list) else [body]:
        ident = _response_id(frame)
        # Null IDs are diagnostics only when the HTTP request failed.
        if ident != rpc_id and not (failure and ident is None):
            continue
        if "error" in frame:
            error = frame["error"]
            if ("result" not in frame and isinstance(error, dict)
                    and type(error.get("code")) is int and isinstance(error.get("message"), str)):
                raise OdileError(failure or error["code"], error["message"])
            raise OdileError(failure or -32603, f"Invalid JSON-RPC error. {_CAUTION}")
        if failure:
            raise OdileError(failure, f"HTTP {failure}. {_CAUTION}")
        result = frame.get("result")
        if not isinstance(result, dict) or type(result.get("isError", False)) is not bool:
            raise OdileError(-32603, f"Invalid MCP result. {_CAUTION}")
        failed = result.get("isError", False)
        booking = _BookingCheck() if hosted_booking and not failed else None
        if not failed and "structuredContent" in result:
            structured = result["structuredContent"]
            if not booking:
                return structured
            if isinstance(structured, dict):
                booking.check(structured)
            if "content" not in result:
                return structured
        if not isinstance(result.get("content"), list):
            raise OdileError(-32603, f"Invalid MCP content. {_CAUTION}")
        parts = []
        for part in result["content"]:
            if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                raise OdileError(-32603, f"Invalid MCP content. {_CAUTION}")
            if part["type"] == "text":
                if not isinstance(part.get("text"), str):
                    raise OdileError(-32603, f"Invalid MCP text. {_CAUTION}")
                parts.append(part["text"])
        value = _text_value(parts, booking)
        if booking and "structuredContent" in result:
            return structured
        if failed:
            # Direct returns actionable refusals in text (e.g. not_found and
            # voice_fallback). Never present structured success on an error: a
            # refusal that also claims a booking, success or a task is refused.
            if (not isinstance(value, dict) or not isinstance(value.get("error"), str) or not value["error"].strip()
                    or "task" in value
                    or any(value.get(key, False) is not False for key in ("booked", "ok", "success"))):
                said = _failure_text(parts, result.get("structuredContent"))
                # The server's words help a caller correct a request; the result is still refused.
                raise OdileError(-32603, f"MCP tool failed: {said} {_CAUTION}" if said else f"MCP tool failed. {_CAUTION}")
        return value
    return _UNMATCHED


def _failure_text(parts, structured):
    """The server's own words for a failed tool call, flattened and capped, for the exception message only."""
    if parts:
        text = " ".join(parts)
    elif isinstance(structured, dict) and isinstance(structured.get("error"), str):
        text = structured["error"]
    else:
        return ""
    text = " ".join(text.removeprefix("\ufeff").split())
    return text if len(text) <= 500 else text[:497] + "..."


def _chunks(stream, failure, deadline):
    remaining = MAX_BYTES
    while True:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        # read(n) can wait for all n bytes on an otherwise idle live stream.
        chunk = stream.read1(min(65536, remaining + 1))
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        if not chunk:
            if getattr(stream, "length", 0):
                raise HTTPException("Incomplete response")
            return
        yield chunk[:remaining]
        remaining -= len(chunk)
        if remaining < 0:
            raise OdileError(failure or -32603, f"MCP response exceeded byte limit. {_CAUTION}")


def _lines(chunks):
    """Split SSE on CR, LF or CRLF, including a CRLF split across reads."""
    line = bytearray()
    skip_lf = False
    first = True
    for chunk in chunks:
        if skip_lf and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        start = 0
        skip_lf = chunk.endswith(b"\r")
        for end in re.finditer(rb"\r\n?|\n", chunk):
            line.extend(chunk[start:end.start()])
            yield line.removeprefix(b"\xef\xbb\xbf") if first else line
            first = False
            line = bytearray()
            start = end.end()
        line.extend(chunk[start:])
    if line:
        yield line.removeprefix(b"\xef\xbb\xbf") if first else line


def _events(chunks):
    data = bytearray()
    for line in _lines(chunks):
        if not line:
            if data.strip():
                yield _parse(data)
            data.clear()
        elif line == b"data" or line.startswith(b"data:"):
            data.extend(line[5:].removeprefix(b" "))
            data.append(10)
    # Only a clean EOF can finish an unterminated final event.
    if data.strip():
        yield _parse(data)


def _read_reply(stream, status, media_type, rpc_id, deadline, hosted_booking):
    failure = status if not 200 <= status < 300 else None
    if 300 <= status < 400:
        raise OdileError(status, f"Refused HTTP redirect. {_CAUTION}")
    chunks = _chunks(stream, failure, deadline)
    try:
        if media_type == "text/event-stream":
            for frame in _events(chunks):
                if frame is _UNMATCHED:
                    raise OdileError(failure or -32603, f"Invalid JSON in MCP event. {_CAUTION}")
                value = _reply(frame, rpc_id, failure, hosted_booking)
                if value is not _UNMATCHED:
                    return value
        else:
            raw = b"".join(chunks)
            body = _parse(raw)
            value = _reply(body, rpc_id, failure, hosted_booking)
            if value is not _UNMATCHED:
                return value
            if failure and isinstance(body, dict) and "id" not in body and "jsonrpc" not in body:
                error = body.get("error")
                detail = error.get("message") if isinstance(error, dict) else error
                for message in (detail, body.get("message")):
                    if isinstance(message, str) and message.strip():
                        raise OdileError(status, message)
            if failure and body is _UNMATCHED and media_type in ("", "text/plain") and raw.strip():
                raise OdileError(status, raw[:512].decode("utf-8", errors="replace").strip())
    except (OSError, HTTPException) as error:
        raise OdileError(failure or -32603, f"MCP response interrupted. {_CAUTION}") from error
    if failure:
        raise OdileError(status, f"HTTP {status}. {_CAUTION}")
    raise OdileError(-32603, f"No matching JSON-RPC reply. {_CAUTION}")


def _contact_arguments(arguments):
    """Check the same fields we serialize, even for dict subclasses."""
    if not isinstance(arguments, dict):
        raise OdileError(-32602, "Provide contact arguments.")
    fields = dict.copy(arguments)
    if fields.get("on_behalf_consent") is not True:
        raise OdileError(-32602, "Explicit consent is required to contact a business.")
    key = fields.get("message_id")
    # The hosted JavaScript tools limit IDs to 160 UTF-16 units and trim BOM as whitespace.
    if (not isinstance(key, str) or len(key) > 160 or not key.replace("\ufeff", "").strip()
            or len(key.encode("utf-16-le", "surrogatepass")) > 320):
        raise OdileError(-32602, "Provide a stable message_id of 1 to 160 characters.")
    return fields


class OdileDirectClient:
    def __init__(self, base_url="https://odilelabs.com/mcp/direct", api_key=None, timeout=30, fetch=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.fetch = fetch

    def _fetch(self, request, rpc_id):
        hosted_booking = _hosted_booking(request)
        deadline = None if self.timeout is None else monotonic() + self.timeout
        if self.fetch is not None:
            # The optional fetch adapter returns a buffered (status, bytes) pair.
            status, body = self.fetch(request)
            # Only the built-in transport has Content-Type. Look for a data
            # line inside the same byte budget, ignoring other SSE fields.
            sse = re.search(rb"(?:^(?:\xef\xbb\xbf)?|[\r\n])data:", body[:MAX_BYTES])
            return _read_reply(BytesIO(body), status, "text/event-stream" if sse else "", rpc_id, deadline, hosted_booking)
        try:
            response = build_opener(_NoRedirect).open(request, timeout=self.timeout)
        except HTTPError as error:
            response = error
        except (OSError, HTTPException) as error:
            raise OdileError(-32603, f"MCP request interrupted. {_CAUTION}") from error
        with response:
            media_type = (response.headers or {}).get("Content-Type", "").partition(";")[0].strip().lower()
            return _read_reply(response, response.status, media_type, rpc_id, deadline, hosted_booking)

    def call(self, tool, arguments):
        if tool in ("call_business", "reach_business"):
            arguments = _contact_arguments(arguments)
        if tool == "call_business":
            purpose = arguments.get("purpose", "information")
            if purpose not in ("information", "message"):
                raise OdileError(-32602, "Use information or message for purpose.")
            if purpose == "message" and "questions" in arguments:
                raise OdileError(-32602, "A message call cannot include questions.")
            if "max_seconds" in arguments:
                seconds = arguments["max_seconds"]
                # Dify's number field can represent an integral value as a float.
                if type(seconds) not in (int, float) or not 60 <= seconds <= 600 or seconds != int(seconds):
                    raise OdileError(-32602, "max_seconds must be an integer from 60 to 600.")
            if "questions" in arguments:
                questions = arguments["questions"]
                if (not isinstance(questions, list) or len(questions) > 5
                        or any(not isinstance(q, str) or not 1 <= len(q) <= 200 for q in questions)):
                    raise OdileError(-32602, "Use up to five questions of 1 to 200 characters each.")
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        rpc_id = next(_IDS)
        request = Request(self.base_url, data=json.dumps({
            "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }).encode(), headers=headers, method="POST")
        return self._fetch(request, rpc_id)
