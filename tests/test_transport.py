"""Offline receipts and real loopback transport. No business traffic."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from itertools import count
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch

from tools._client import OdileDirectClient, OdileError


def reply(rpc_id=1, value="café"):
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"structuredContent": value}}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


def event(obj):
    return b"data: " + encode(obj) + b"\n\n"


def text_reply(*parts, rpc_id=1):
    content = [{"type": "text", "text": part} for part in parts]
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": content}}


def invoke(data, status=200):
    # Raw protocol examples intentionally address request 1. Production
    # ID sequencing is exercised separately with fresh Dify invocations.
    with patch("tools._client._IDS", count(1)):
        return OdileDirectClient(fetch=lambda _: (status, data)).call("test", {})


def task(data, state="COMPLETED"):
    return {"task": {"id": "t1", "status": {"state": "TASK_STATE_" + state},
                     "artifacts": [{"parts": [{"mediaType": "application/json", "data": data}]}]}}


class BookingTaskTests(unittest.TestCase):
    yes = task({"booked": True, "booking_id": "slot-1"})
    no = task({"booked": False, "error": "slot_taken"}, "REJECTED")

    def send(self, structured, *parts, stream=False, skill="book", tool="send_to_business",
             url="https://odilelabs.com/mcp/direct", failed=False, args=None):
        if args is None:
            args = {"skill": skill, "message_id": "stable"}
            if skill == "book":
                args["request_id"] = "handoff-1"
        calls = []

        def fetch(request):
            packet = json.loads(request.data)
            calls.append(packet)
            self.assertEqual(request.method, "POST")
            self.assertEqual(packet["params"], {"name": tool, "arguments": dict(args)})
            frame = text_reply(*parts, rpc_id=packet["id"])
            if structured is not None:
                frame["result"]["structuredContent"] = structured
            if failed:
                frame["result"]["isError"] = True
            other = reply(packet["id"] + 1, self.no)
            if stream:
                return 200, event(other) + event(frame) + event(reply(packet["id"], self.yes))
            return 200, encode([other, frame])

        try:
            return OdileDirectClient(base_url=url, fetch=fetch).call(tool, args)
        finally:
            self.assertEqual(len(calls), 1)

    def conflict(self, *args, **kwargs):
        with self.assertRaisesRegex(OdileError, "before retrying") as caught:
            self.send(*args, **kwargs)
        self.assertEqual(caught.exception.code, -32603)
        self.assertNotRegex(str(caught.exception), "slot_taken|slot-1|handoff-1")

    def test_contradictory_task_copies_in_both_orders(self):
        for skill in ("book", "book_first_available"):
            for stream in (False, True):
                for first, second in ((self.yes, self.no), (self.no, self.yes)):
                    with self.subTest(skill=skill, stream=stream, first=first):
                        self.conflict(first, json.dumps(second), skill=skill, stream=stream)
                        self.assertEqual(self.send(first, json.dumps(first), skill=skill, stream=stream), first)

    def test_split_disagreements_between_notes(self):
        for other in ({"booked": False}, {"error": "slot_taken"}, task({"booked": False}),
                      task({"error": {"code": "slot_taken"}}), task({}, "REJECTED"), task({}, "FAILED"),
                      task({}, "CANCELED"), task({}, "WORKING"), task({}, "INPUT_REQUIRED"),
                      task({"booked": True, "booking_id": "slot-2"}), {"booked": True, "booking_id": "slot-2"}):
            with self.subTest(other=other):
                self.conflict(self.yes, "Note", *json.dumps(other, indent=2).splitlines(), "End",
                              url="https://ODILELABS.COM:443/mcp/?test")

    def test_one_conflicting_receipt_in_structured_or_text_only(self):
        for value in (task({"booked": True, "error": "slot_taken"}), task({"booked": True}, "REJECTED"),
                      dict(self.yes, booked=False), dict(self.no, booked=True)):
            with self.subTest(value=value):
                self.conflict(value)
                self.conflict(None, json.dumps(value))
        self.conflict(None, json.dumps(self.no), "Note", json.dumps(self.yes))
        self.conflict(self.yes, "Note", '{"task":{"artifacts":[{"parts":[{"data":{"booked":false,',
                      '"bo\\u006fked":true}}]}]}}', "End")

    def test_current_outcome_preserves_fallback_deposit_warnings_and_history(self):
        history = task({"booked": True, "booking_id": "slot-1"})
        earlier = self.no["task"]["artifacts"][0]
        history["task"]["artifacts"][0]["parts"].extend(earlier["parts"])
        history["task"]["artifacts"].append(earlier)
        for value in (history, task({"booked": False, "saved": True, "fallback": "take_message"}),
                      task({"booked": False, "booking_id": "slot-1", "deposit_required": {}}, "INPUT_REQUIRED"),
                      task({"booked": True, "appointment_state": "cancelled", "state": "confirmed"}),
                      task({"booked": True, "reconciliation": "owner_notice_unconfirmed"}),
                      task({"booked": True, "tried": [{"booked": False}], "error": {}}), self.no, self.yes):
            with self.subTest(value=value):
                self.assertEqual(self.send(value, "History", '{"previous":', json.dumps(self.no), '}',
                                           'Example {"booked":false}.', json.dumps(value),
                                           stream=True, skill="book_first_available"), value)

    def test_explicit_refusal_other_tools_and_custom_urls_keep_their_meaning(self):
        refusal = {"error": "payment_required", "next": "check balance"}
        self.assertEqual(self.send(self.yes, json.dumps(refusal), failed=True), refusal)
        for options in ({"tool": "get_direct_payment"}, {"skill": "cancel_booking"}, {"skill": "take_message"},
                        {"url": "https://example.test/mcp/direct"}, {"url": "https://odilelabs.com/mcp/custom"},
                        {"url": "https://odilelabs.com:8080/mcp"}, {"url": "http://odilelabs.com/mcp"},
                        {"url": "https:custom"}):
            with self.subTest(options=options):
                self.assertEqual(self.send(self.yes, json.dumps(self.no), **options), self.yes)

    def test_a_block_boundary_can_fall_inside_a_token(self):
        compact = json.dumps(self.no, separators=(",", ":"))
        for i in range(1, len(compact)):
            with self.subTest(cut=i):
                self.conflict(self.yes, compact[:i], compact[i:])
                self.conflict(self.yes, "Note", compact[:i], compact[i:], "End", stream=True)
        self.conflict(self.yes, *compact)
        self.assertEqual(self.send(self.yes, "Note", '{"his', 'tory":', compact, '}', "End"), self.yes)

    def test_builtin_transport_stops_on_a_conflicting_stream(self):
        first = text_reply(json.dumps(self.no))
        first["result"]["structuredContent"] = self.yes
        stream = MagicMock(status=200, headers={"Content-Type": "text/event-stream"})
        stream.read1.side_effect = [event(first), AssertionError("extra read")]
        args = {"biz": "demo", "skill": "book", "message_id": "stable", "request_id": "handoff-1"}
        with patch("tools._client._IDS", count(1)), patch("tools._client.build_opener") as opener:
            opener.return_value.open.return_value = stream
            with self.assertRaisesRegex(OdileError, "before retrying"):
                OdileDirectClient().call("send_to_business", args)
            opener.return_value.open.assert_called_once()
            sent = opener.return_value.open.call_args.args[0]
            self.assertEqual(json.loads(sent.data)["params"]["arguments"], args)
        stream.__exit__.assert_called_once()

    def test_check_uses_the_sent_skill(self):
        class Arguments(dict):
            def get(self, name, default=None):
                return "take_message" if name == "skill" else super().get(name, default)

        args = Arguments(skill="book", message_id="stable")
        self.conflict(self.yes, json.dumps(self.no), args=args)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        # These byte fixtures use IDs 1, 2 ... independently of test order.
        self.enterContext(patch("tools._client._IDS", count(1)))

    def test_matching_malformed_frame_cannot_be_overridden_by_later_success(self):
        for bad in ({"error": {}, "result": {}}, {"result": None}, {"error": None},
                    {"result": {"isError": "false", "structuredContent": {"booked": True}}},
                    {"result": {"content": "bad"}}, {"result": {}}):
            with self.subTest(bad=bad), self.assertRaises(OdileError):
                invoke(event({"jsonrpc": "2.0", "id": 1, **bad}) + event(reply(1, {"booked": True})))

    def test_tool_errors_cannot_look_like_success(self):
        for render in (encode, event):
            for value in (reply(1, {"booked": True}), text_reply('{"booked":true}')):
                value["result"]["isError"] = True
                with self.subTest(value=value), self.assertRaises(OdileError):
                    invoke(render(value))

    def test_direct_error_details_are_available_for_the_next_step(self):
        detail = {"error": "not_found", "claim_url": "https://example.test/claim",
                  "voice_fallback": {"available": True}}
        frame = text_reply(json.dumps(detail))
        frame["result"]["isError"] = True
        for render in (encode, event):
            self.assertEqual(invoke(render(frame)), detail)
        frame["result"]["structuredContent"] = {"booked": True}
        self.assertEqual(invoke(encode(frame)), detail)

    def test_payment_refusal_keeps_top_up_details_and_never_replays(self):
        detail = {"error": "payment_required", "buy_url": "https://example.test/top-up",
                  "message": "Top up and retry with the same message_id."}
        frame = text_reply(json.dumps(detail))
        frame["result"]["isError"] = True
        fetch = MagicMock(return_value=(200, event(frame) + event(reply(1, {"booked": True}))))
        args = {"biz": "demo", "skill": "book", "data": {"slot": "noon"}, "message_id": "stable"}
        self.assertEqual(OdileDirectClient(fetch=fetch).call("send_to_business", args), detail)
        fetch.assert_called_once()
        self.assertEqual(json.loads(fetch.call_args.args[0].data)["params"]["arguments"], args)

    def test_malformed_json_event_does_not_fall_through_to_a_receipt(self):
        bad = b'data: {"id":1,"result":null,"result":{}}\n\n'
        with self.assertRaises(OdileError):
            invoke(bad + event(reply(1, {"booked": True})))

    def test_contact_requires_literal_consent_and_a_nonblank_retry_key_before_fetch(self):
        fetch = MagicMock(return_value=(200, encode(reply())))
        client = OdileDirectClient(fetch=fetch)

        class MisleadingInputs(dict):
            def get(self, key, default=None):
                return True if key == "on_behalf_consent" else super().get(key, default)

        invalid = [None, [], {}, {"message_id": "r"}, {"on_behalf_consent": True},
                   MisleadingInputs(message_id="r", on_behalf_consent=False)]
        invalid += [{"message_id": "r", "on_behalf_consent": value}
                    for value in (None, False, "true", 1, [True])]
        invalid += [{"on_behalf_consent": True, "message_id": key}
                    for key in (None, 1, False, "", " \t\n", " \ufeff", "x" * 161, "🌐" * 81)]
        for name in ("call_business", "reach_business"):
            for arguments in invalid:
                with self.subTest(name=name, arguments=arguments):
                    with self.assertRaises(OdileError) as caught:
                        client.call(name, arguments)
                    self.assertEqual(caught.exception.code, -32602)
        fetch.assert_not_called()

    def test_contact_preserves_the_supplied_key_and_sends_once_per_invocation(self):
        sent = []

        def fetch(request):
            sent.append(json.loads(request.data))
            return 200, encode(reply(len(sent)))

        client = OdileDirectClient(fetch=fetch)
        expected = []
        for name in ("call_business", "reach_business"):
            for key in ("r", "a" * 160, "🌐" * 80):
                arguments = {"number": "+15615550100", "business_name": "Fixture", "need": "Test",
                             "caller_name": "Pat", "callback_number": "+15615550199",
                             "on_behalf_consent": True, "message_id": key}
                expected.append({"name": name, "arguments": dict(arguments)})
                self.assertEqual(client.call(name, arguments), "café")
        self.assertEqual([r["params"] for r in sent], expected)

    def test_stale_reply_cannot_complete_a_retry(self):
        requests = []

        def fetch(request):
            requests.append(json.loads(request.data))
            return 200, encode(reply())

        client = OdileDirectClient(fetch=fetch)
        args = {"message_id": "stable-booking-id", "skill": "book"}
        self.assertEqual(client.call("send_to_business", args), "café")
        with self.assertRaisesRegex(OdileError, "before retrying"):
            client.call("send_to_business", args)
        self.assertEqual([r["id"] for r in requests], [1, 2])
        self.assertEqual([r["params"]["arguments"] for r in requests], [args, args])

    def test_wrong_envelopes_are_never_receipts(self):
        for bad in (reply(2), reply(True), reply("1"), reply(None), {"result": reply()["result"]},
                    {**reply(), "jsonrpc": "1.0"}, {**reply(), "method": "ping"},
                    {**reply(), "error": {}}, {**reply(), "result": {}},
                    {**reply(), "result": {"content": [{"type": "text", "text": 1}]}},
                    1, None, []):
            with self.subTest(bad=bad), self.assertRaises(OdileError) as caught:
                invoke(encode(bad))
            self.assertEqual(caught.exception.code, -32603)

    def test_duplicate_response_ids_are_ambiguous_even_if_success_comes_first(self):
        booked = reply(1, "booked")
        refused = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "refused"}}
        for other in (reply(1, "cancelled"), refused):
            for render in (encode, event):
                with self.subTest(other=other, render=render):
                    with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                        invoke(render([booked, reply(2), other]))
                    self.assertEqual(caught.exception.code, -32603)
        self.assertEqual(invoke(encode([reply(True), reply(2), reply(2), booked])), "booked")

    def test_json_batch_and_sse_skip_unrelated_frames(self):
        frames = [reply(8, "other"), {**reply(), "method": "ping"},
                  {"jsonrpc": "2.0", "method": "notifications/progress"}, reply()]
        self.assertEqual(invoke(encode(frames)), "café")
        self.assertEqual(invoke(b"".join(map(event, frames))), "café")
        self.assertEqual(invoke(event(reply(1, False))), False)

    def test_sse_bom_comments_multiline_utf8_and_line_endings(self):
        for eol in (b"\n", b"\r", b"\r\n"):
            rows = [b"\xef\xbb\xbf: ping", b"", b"event: message", b'data: {"id":1,',
                    b'data:"jsonrpc":"2.0","result":{"content":[{"type":"text","text":"caf\xc3\xa9"}]}}',
                    b"", b""]
            with self.subTest(eol=eol):
                self.assertEqual(invoke(eol.join(rows)), "café")
        self.assertEqual(invoke(event(reply()).rstrip()), "café")

    def test_error_ids_and_http_status(self):
        fault = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "slow down"}}
        for status, rpc_id, code in ((200, 1, -32000), (429, 1, 429), (429, None, 429)):
            for render in (encode, event):
                with self.subTest(status=status, rpc_id=rpc_id), self.assertRaises(OdileError) as caught:
                    invoke(render({**fault, "id": rpc_id}), status)
                self.assertEqual((caught.exception.code, caught.exception.message), (code, "slow down"))
        for body, status in ((encode({**fault, "id": 2}), 429), (event({**fault, "id": None}), 200),
                             (encode(reply()), 403), (b"", 401), (b"bad json", 200)):
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                invoke(body, status)
            self.assertEqual(caught.exception.code, status if status != 200 else -32603)
            self.assertNotIn("slow down", caught.exception.message)

    def test_byte_limit_applies_up_to_the_receipt(self):
        with patch("tools._client.MAX_BYTES", 128):
            self.assertEqual(invoke(event(reply()) + b"x" * 256), "café")
            for data in (encode(reply(1, "x" * 129)), b":" + b"x" * 129 + b"\n\n" + event(reply())):
                with self.assertRaisesRegex(OdileError, "limit"):
                    invoke(data)

    def test_direct_client_rejects_unconfirmed_or_overlimit_call_before_fetch(self):
        client = OdileDirectClient(fetch=lambda _: self.fail("call must not leave client"))
        for args in ({}, {"on_behalf_consent": False}, {"on_behalf_consent": "true"},
                     {"on_behalf_consent": 1}, {"on_behalf_consent": True, "max_seconds": 601},
                     {"on_behalf_consent": True, "max_seconds": "60"}):
            with self.subTest(args=args), self.assertRaises(OdileError) as caught:
                client.call("call_business", {"message_id": "call-1", **args})
            self.assertEqual(caught.exception.code, -32602)

    def test_ambiguous_and_non_json_receipts_do_not_count(self):
        for raw in (b'{"jsonrpc":"2.0","id":9,"id":1,"result":{"structuredContent":true}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":NaN}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":Infinity}}'):
            for body in (raw, b"data: " + raw + b"\n\n"):
                with self.subTest(body=body), self.assertRaises(OdileError):
                    invoke(body)

    def test_exponent_overflow_cannot_confirm_a_receipt(self):
        raw = encode(reply(1, {"amount": "value"}))
        for render in (lambda b: b, lambda b: b"data: " + b + b"\n\n"):
            for exponent in (b"1e400", b"-1e400"):
                with self.subTest(exponent=exponent, render=render), self.assertRaises(OdileError):
                    invoke(render(raw.replace(b'"value"', exponent)))
            self.assertEqual(invoke(render(raw.replace(b'"value"', b"1.25e2"))), {"amount": 125.0})

    def test_gateway_message_survives_an_empty_nested_error(self):
        with self.assertRaises(OdileError) as caught:
            invoke(encode({"error": {"code": -32000}, "message": "wait 60s"}), 429)
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait 60s"))

    def test_unsafe_json_in_text_content_cannot_fall_back_to_a_confirmation(self):
        for render in (encode, event):
            for parts in (('{"booked":true,"amount":1e400}',), ('{"booked":false,"booked":true}',),
                          ('{"slot":{"id":1,', '"id":2}}'), ('[{"total":-1e400}]',),
                          ('{"total":NaN}',), ("Infinity",), ('\ufeff{"total":1e400}',)):
                with self.subTest(parts=parts, render=render):
                    with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                        invoke(render(text_reply(*parts)))
                    self.assertEqual(caught.exception.code, -32603)
                    self.assertNotIn(parts[0], caught.exception.message)

    def test_prose_cannot_hide_an_unsafe_receipt_in_another_block(self):
        for render in (encode, event):
            for parts in (('{"booked":false,"booked":true}', "Thank you"),
                          ("Booking", '{"amount":1e400}')):
                with self.subTest(parts=parts, render=render):
                    with self.assertRaisesRegex(OdileError, "before retrying") as caught:
                        invoke(render(text_reply(*parts)))
                    self.assertEqual(caught.exception.code, -32603)

    def test_split_receipts_between_prose_blocks_are_checked(self):
        for render in (encode, event):
            for parts in (('{"booked":false,', '"booked":true}', "Thank you"),
                          ("Booking", '{"amount":', '1e400}'),
                          ("Receipt", '\ufeff [', '{"id":1,', '"id":2}', ']  ', "Done")):
                with self.subTest(parts=parts, render=render):
                    with self.assertRaisesRegex(OdileError, "Invalid JSON in MCP text"):
                        invoke(render(text_reply(*parts)))
            for parts in (("Booking", '{"amount":', '12.50}', "Done"),
                          ('{"amount":', '1e400} is an example', "Done"),
                          ("Notes", "[priority]", "café")):
                with self.subTest(parts=parts, render=render):
                    self.assertEqual(invoke(render(text_reply(*parts))), "\n".join(parts))

    def test_valid_text_receipts_preserve_values_and_prose(self):
        for render in (encode, event):
            for text in ("1e400 is a reference", "NaN is unavailable", "café", "\ufeffmessage", ""):
                with self.subTest(text=text, render=render):
                    self.assertEqual(invoke(render(text_reply(text))), text)
            self.assertEqual(invoke(render(text_reply("Booking", '{"booked":false}'))),
                             'Booking\n{"booked":false}')
            self.assertEqual(invoke(render(text_reply('{"booked":false,', '"total":1.25e2}'))),
                             {"booked": False, "total": 125.0})
            self.assertEqual(invoke(render(text_reply('\ufeff{"booked":false}'))), {"booked": False})
            self.assertIsNone(invoke(render(text_reply("null"))))
            self.assertEqual(invoke(render(text_reply('"1e400"'))), "1e400")

    def test_buffered_event_ignores_unknown_fields_and_empty_data(self):
        for prefix in (b"data\n\n", b"unknown: value\r", b":\n", b"\n" * 100):
            with self.subTest(prefix=prefix):
                self.assertEqual(invoke(prefix + event(reply())), "café")

    def test_dify_number_field_accepts_only_whole_seconds_in_range(self):
        sent = []

        def fetch(req):
            sent.append(json.loads(req.data))
            return 200, encode(reply(sent[-1]["id"]))

        client = OdileDirectClient(fetch=fetch)
        args = {"message_id": "test", "on_behalf_consent": True}
        for n in (60, 60.0, 600.0):
            client.call("call_business", dict(args, max_seconds=n))
        for n in (59, 60.5, 601, False, "60", float("nan")):
            with self.subTest(n=n), self.assertRaises(OdileError):
                client.call("call_business", dict(args, max_seconds=n))
        self.assertEqual(len(sent), 3)

    def test_direct_client_question_caps(self):
        client = OdileDirectClient(fetch=lambda _: self.fail("call must not leave client"))
        for questions in (["q"] * 6, ["q" * 201], "x", [None], [""]):
            with self.subTest(questions=questions), self.assertRaises(OdileError):
                client.call("call_business", {"on_behalf_consent": True, "message_id": "call-1", "questions": questions})

    def test_receipt_arriving_after_deadline_never_completes_a_request(self):
        for status in (200, 429):
            stream = MagicMock()
            stream.status = status
            stream.headers = {"Content-Type": "text/event-stream"}
            stream.read1.return_value = event(reply()) if status == 200 else event({
                "jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "late"}})
            with self.subTest(status=status), patch("tools._client.build_opener") as opener:
                opener.return_value.open.return_value = stream
                with patch("tools._client.monotonic", side_effect=[0, 0, 2]):
                    with self.assertRaisesRegex(OdileError, "interrupted") as caught:
                        OdileDirectClient(timeout=1).call("test", {})
                self.assertEqual(caught.exception.code, -32603 if status == 200 else status)
                stream.__exit__.assert_called_once()

    def test_http_error_without_headers_preserves_status(self):
        error = HTTPError("https://example.test", 429, "Busy", None, BytesIO(b"wait"))
        with patch("tools._client.build_opener") as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaises(OdileError) as caught:
                OdileDirectClient().call("test", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait"))
        self.assertTrue(error.closed)

    def test_one_byte_read_boundaries_and_no_read_after_receipt(self):
        data = b"\xef\xbb\xbf: ping\r\ndata: " + encode(reply()) + b"\r\n\r\n"
        stream = MagicMock()
        stream.status = 200
        stream.headers = {"Content-Type": "Text/Event-Stream; charset=utf-8"}
        stream.read1.side_effect = [bytes([byte]) for byte in data] + [AssertionError("extra read")]
        with patch("tools._client.build_opener") as opener:
            opener.return_value.open.return_value = stream
            self.assertEqual(OdileDirectClient().call("test", {}), "café")
        stream.__exit__.assert_called_once()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.paths = []
        self.requests = []
        self.release = threading.Event()
        test = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                test.paths.append(("GET", self.path))
                self.send_error(404)

            def do_POST(self):
                test.paths.append(("POST", self.path))
                rpc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append(rpc)
                status, headers, body = test.respond(rpc["id"])
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                if "Content-Length" not in headers:
                    test.release.wait(5)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.client = OdileDirectClient(f"http://127.0.0.1:{server.server_port}/direct", timeout=0.6)

    def test_held_open_booking_retries_keep_one_key_and_distinct_rpc_ids(self):
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream"},
                                  event(reply(i - 1, "stale")) + event(reply(i, {"receipt": i})))
        for i in range(6):
            client = OdileDirectClient(self.client.base_url, timeout=self.client.timeout)
            value = client.call("send_to_business", {"biz": "demo", "skill": "book",
                                                      "data": {"slot": "noon"}, "message_id": "stable"})
            self.assertEqual(value, {"receipt": self.requests[i]["id"]})
        self.assertEqual(self.paths, [("POST", "/direct")] * 6)
        self.assertEqual(len({r["id"] for r in self.requests}), 6)
        keys = {r["params"]["arguments"]["message_id"] for r in self.requests}
        self.assertEqual(len(keys), 1)
        self.assertTrue(next(iter(keys)))
        self.assertFalse(self.release.is_set())

    def test_ambiguous_booking_stops_before_later_success_without_replay(self):
        ambiguous = '{"booked":false,"booked":true}'
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream"},
                                  event(text_reply(ambiguous, "Thank you", rpc_id=i))
                                  + event(reply(i, {"booked": True})))
        with self.assertRaisesRegex(OdileError, "Invalid JSON in MCP text") as caught:
            self.client.call("send_to_business", {"biz": "demo", "skill": "book",
                                                  "data": {"slot": "noon"}, "message_id": "stable"})
        self.assertEqual(caught.exception.code, -32603)
        self.assertEqual(self.paths, [("POST", "/direct")])
        self.assertTrue(self.requests[0]["params"]["arguments"]["message_id"])
        self.assertFalse(self.release.is_set())

    def test_held_open_receipt_does_not_wait_for_disconnect(self):
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream; charset=utf-8"},
                                  event(reply(i + 1, "wrong")) + event(reply(i)))
        self.assertEqual(self.client.call("test", {}), "café")
        self.assertEqual(self.paths, [("POST", "/direct")])

    def test_chunked_stream_returns_before_last_http_chunk(self):
        def respond(i):
            wire = event(reply(i)).replace(b"\n", b"\r\n")
            body = b"".join(b"1\r\n" + bytes([byte]) + b"\r\n" for byte in wire)
            return 200, {"Content-Type": "text/event-stream", "Transfer-Encoding": "chunked"}, body

        self.respond = respond
        self.assertEqual(self.client.call("test", {}), "café")
        self.assertEqual(self.paths, [("POST", "/direct")])

    def test_held_open_rate_limit(self):
        def respond(i):
            return 429, {"Content-Type": "text/event-stream"}, event({
                "jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "wait 10s"}})
        self.respond = respond
        with self.assertRaises(OdileError) as caught:
            self.client.call("test", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (429, "wait 10s"))

    def test_interruption_cannot_complete_partial_receipt(self):
        for status in (200, 429):
            self.respond = lambda i: (status, {"Content-Type": "text/event-stream"}, event(reply(i)).rstrip())
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                self.client.call("test", {})
            self.assertEqual(caught.exception.code, -32603 if status == 200 else status)

    def test_truncated_content_length_is_not_clean_eof(self):
        self.respond = lambda i: (200, {"Content-Type": "text/event-stream", "Content-Length": "600"},
                                  event(reply(i)).rstrip())
        with self.assertRaises(OdileError):
            self.client.call("test", {})

    def test_redirects_never_send_a_second_request(self):
        for status in (301, 302, 303, 307, 308):
            self.respond = lambda i: (status, {"Location": "/other", "Content-Length": "0"}, b"")
            with self.subTest(status=status), self.assertRaises(OdileError) as caught:
                self.client.call("test", {})
            self.assertEqual(caught.exception.code, status)
        self.assertEqual(self.paths, [("POST", "/direct")] * 5)


class RefusalTests(unittest.TestCase):
    """0.1.1: an error result never carries a booking, and a failure keeps the server's words (13 Dec 2026)."""

    def failed(self, *parts):
        return {"jsonrpc": "2.0", "id": 1,
                "result": {"isError": True, "content": [{"type": "text", "text": part} for part in parts]}}

    def test_a_refusal_that_also_claims_success_is_refused(self):
        for claim in ('"booked": true', '"ok": true', '"success": true', '"task": {"state": "completed"}'):
            with self.assertRaises(OdileError) as caught:
                invoke(encode(self.failed('{"error": "slot_taken", %s}' % claim)))
            self.assertEqual(caught.exception.code, -32603)
            self.assertIn("slot_taken", str(caught.exception), claim)

    def test_plain_text_error_is_kept(self):
        text = "MCP error -32602: Input validation error: expected string, received undefined at number"
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed(text)))
        self.assertIn("received undefined at number", str(caught.exception))
        self.assertIn("Check the action status before retrying.", str(caught.exception))

    def test_long_or_empty_text(self):
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed("x" * 2000)))
        self.assertLess(len(str(caught.exception)), 600)
        with self.assertRaises(OdileError) as caught:
            invoke(encode(self.failed()))
        self.assertIn("MCP tool failed.", str(caught.exception))

    def test_direct_refusal_is_still_returned_as_a_value(self):
        detail = invoke(encode(self.failed('{"error": "payment_required", "buy_url": "https://odilelabs.com/developers"}')))
        self.assertEqual(detail["error"], "payment_required")
