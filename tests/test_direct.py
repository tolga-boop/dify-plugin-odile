import hashlib
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tools._client import OdileDirectClient, OdileError


def rpc(req, **fields):
    return json.dumps({"jsonrpc": "2.0", "id": json.loads(req.data)["id"], **fields}).encode()


class ClientTests(unittest.TestCase):
    def test_envelope_and_headers(self):
        for key in (None, "test-key"):
            with self.subTest(key=key):
                requests = []

                def fetch(req):
                    requests.append(req)
                    return 200, rpc(req, result={"content": []})

                client = OdileDirectClient(api_key=key, fetch=fetch)
                client.call("find_business_agent", {"number": "+12345678"})
                req = requests[0]
                self.assertEqual(req.full_url, "https://odilelabs.com/mcp/direct")
                self.assertEqual(req.get_method(), "POST")
                self.assertEqual(req.get_header("Content-type"), "application/json")
                self.assertEqual(req.get_header("Accept"), "application/json, text/event-stream")
                self.assertEqual(req.get_header("Authorization"), "Bearer test-key" if key else None)
                payload = json.loads(req.data)
                self.assertIs(type(payload["id"]), int)
                self.assertEqual(payload, {
                    "jsonrpc": "2.0", "id": payload["id"], "method": "tools/call",
                    "params": {"name": "find_business_agent", "arguments": {"number": "+12345678"}},
                })

    def test_response_content(self):
        cases = [
            ({"result": {"structuredContent": {"status": "ok"}, "content": [{"type": "text", "text": "ignored"}]}}, {"status": "ok"}),
            ({"result": {"content": [{"type": "text", "text": '{"x":1}'}]}}, {"x": 1}),
            ({"result": {"content": [{"type": "text", "text": "plain"}, {"type": "text", "text": "text"}]}}, "plain\ntext"),
        ]
        for response, expected in cases:
            with self.subTest(response=response):
                client = OdileDirectClient(fetch=lambda req: (200, rpc(req, **response)))
                self.assertEqual(client.call("x", {}), expected)

    def test_errors(self):
        cases = [
            (200, lambda req: rpc(req, error={"code": -1, "message": "bad"}), -1, "bad"),
            (403, lambda _: b'{"error":{"message":"denied"}}', 403, "denied"),
            (502, lambda _: b"bad gateway", 502, "bad gateway"),
        ]
        for status, body, code, message in cases:
            with self.subTest(status=status), self.assertRaises(OdileError) as error:
                OdileDirectClient(fetch=lambda req: (status, body(req))).call("x", {})
            self.assertEqual(error.exception.code, code)
            self.assertEqual(error.exception.message, message)


REQUIRED = {
    "find_business_agent": {"number"},
    "send_to_business": {"biz", "skill", "data"},
    "get_replies": {"thread_id"},
    "reply_to_business": {"thread_id", "text"},
    "call_business": {"number", "business_name", "caller_name", "callback_number", "need", "on_behalf_consent", "message_id"},
    "reach_business": {"number", "need", "caller_name", "callback_number", "on_behalf_consent", "message_id"},
    "get_call_result": {"task_id"},
    "answer_call_question": {"task_id", "answer"},
    "get_direct_usage": set(),
    "get_direct_payment": {"biz", "task_id"},
    "get_m2m_network": set(),
}


# Minimal runtime stand-in: tests exercise the real tool modules without Dify.
class Tool:
    def create_json_message(self, value):
        return ("json", value)

    def create_text_message(self, value):
        return ("text", value)

sdk = types.ModuleType("dify_plugin")
sdk.Tool = Tool
sdk.ToolProvider = type("ToolProvider", (), {})
errors = types.ModuleType("dify_plugin.errors")
error_tool = types.ModuleType("dify_plugin.errors.tool")
error_tool.ToolProviderCredentialValidationError = type("ToolProviderCredentialValidationError", (Exception,), {})
sys.modules.setdefault("dify_plugin", sdk)
sys.modules.setdefault("dify_plugin.errors", errors)
sys.modules.setdefault("dify_plugin.errors.tool", error_tool)


class ToolTests(unittest.TestCase):
    def test_tool_modules_have_one_dify_subclass(self):
        for name in REQUIRED:
            with self.subTest(name=name):
                module = importlib.import_module(f"tools.{name}")
                classes = [value for value in vars(module).values() if isinstance(value, type) and value is not Tool and issubclass(value, Tool)]
                self.assertEqual(len(classes), 1)

    def test_definitions_match_required_parameters(self):
        for name, required in REQUIRED.items():
            with self.subTest(name=name):
                definition = json.loads(Path(f"tools/{name}.yaml").read_text())
                self.assertEqual({p["name"] for p in definition["parameters"] if p["required"]}, required)
                self.assertEqual(definition["extra"]["python"]["source"], f"tools/{name}.py")

    def invoke(self, name, parameters):
        module = importlib.import_module(f"tools.{name}")
        cls = getattr(module, ''.join(part.title() for part in name.split('_')) + 'Tool')
        instance = cls()
        instance.runtime = types.SimpleNamespace(credentials={"api_key": "key"})
        with patch("tools._tool.OdileDirectClient") as client:
            client.return_value.call.return_value = {"state": "received"}
            messages = list(instance._invoke(parameters))
            client.assert_called_once_with(api_key="key")
            call = client.return_value.call.call_args.args
        self.assertEqual(messages, [("json", {"state": "received"}), ("text", "Odile Direct response received. Check the result for its status.")])
        return call

    def test_all_tools_invoke_server_name_and_drop_empty_optional(self):
        for name in REQUIRED:
            with self.subTest(name=name):
                params = {"optional_empty": "", "optional_none": None, "keep_false": False, "keep_zero": 0}
                if name == "send_to_business":
                    params.update(biz="x", skill="take_message", data='{"need":"help"}')
                if name in ("call_business", "reach_business"):
                    params.update(on_behalf_consent=True)
                called_name, arguments = self.invoke(name, params)
                self.assertEqual(called_name, name)
                self.assertNotIn("optional_empty", arguments)
                self.assertNotIn("optional_none", arguments)
                self.assertIs(arguments["keep_false"], False)
                self.assertEqual(arguments["keep_zero"], 0)

    def test_message_id_is_stable_and_can_be_supplied(self):
        params = {"biz": "b", "skill": "book", "data": '{"z":2,"a":1}'}
        _, arguments = self.invoke("send_to_business", params)
        expected = hashlib.sha256(('bbook' + json.dumps({"a": 1, "z": 2}, sort_keys=True)).encode()).hexdigest()[:40]
        self.assertEqual(arguments["message_id"], expected)
        _, second = self.invoke("send_to_business", {**params, "data": '{"a":1,"z":2}'})
        self.assertEqual(second["message_id"], expected)
        _, explicit = self.invoke("send_to_business", {**params, "message_id": "new-request"})
        self.assertEqual(explicit["message_id"], "new-request")

    def test_fresh_invocations_keep_the_booking_key_but_ignore_stale_receipts(self):
        requests = []

        def fetch(req):
            requests.append(json.loads(req.data))
            old = b""
            if len(requests) > 1:
                old = b"data: " + json.dumps({"jsonrpc": "2.0", "id": requests[-2]["id"],
                                            "result": {"structuredContent": {"stale": True}}}).encode() + b"\n\n"
            current = rpc(req, result={"structuredContent": {"receipt": len(requests)}})
            return 200, old + b"data: " + current + b"\n\n"

        def fresh_client(**kwargs):
            return OdileDirectClient(fetch=fetch, **kwargs)

        tool = importlib.import_module("tools.send_to_business").SendToBusinessTool()
        tool.runtime = types.SimpleNamespace(credentials={})
        with patch("tools._tool.OdileDirectClient", side_effect=fresh_client):
            for i, data in enumerate(('{"a":1,"b":2}', '{"b":2,"a":1}') * 3, 1):
                messages = list(tool._invoke({"biz": "demo", "skill": "book", "data": data}))
                self.assertEqual(messages[0], ("json", {"receipt": i}))
        self.assertEqual(len(requests), 6)
        self.assertEqual(len({r["id"] for r in requests}), 6)
        self.assertEqual(len({r["params"]["arguments"]["message_id"] for r in requests}), 1)

    def test_json_fields(self):
        _, args = self.invoke("call_business", {"questions": '["Open?"]', "on_behalf_consent": True})
        self.assertEqual(args["questions"], ["Open?"])
        with self.assertRaises(ValueError):
            self.invoke("send_to_business", {"biz": "b", "skill": "book", "data": "[]"})

    def test_provider_uses_anonymous_network_check(self):
        provider = importlib.import_module("provider.odile").OdileProvider()
        with patch("provider.odile.OdileDirectClient") as client:
            provider._validate_credentials({"api_key": ""})
            client.assert_called_once_with()
            client.return_value.call.assert_called_once_with("get_m2m_network", {})

    def test_availability_reads_get_no_derived_key(self):
        _, sent = self.invoke("send_to_business", dict(biz="x", skill="check_availability", data='{"date":"2026-12-20"}'))
        self.assertNotIn("message_id", sent)
        _, kept = self.invoke("send_to_business", dict(biz="x", skill="check_availability", data="{}", message_id="mine"))
        self.assertEqual(kept["message_id"], "mine")
        _, booked = self.invoke("send_to_business", dict(biz="x", skill="book", data='{"b":2,"a":1}'))
        self.assertEqual(booked["message_id"], hashlib.sha256(('xbook' + json.dumps({"a": 1, "b": 2}, sort_keys=True)).encode()).hexdigest()[:40])

    CALL = dict(number="+15615550123", business_name="B", caller_name="A", callback_number="+15615550199",
                need="hours", message_id="c1", on_behalf_consent=True)

    def test_call_needs_consent_and_a_message_call_takes_no_questions(self):
        _, sent = self.invoke("call_business", dict(self.CALL, purpose="message"))
        self.assertEqual(sent, dict(self.CALL, purpose="message"))
        _, sent = self.invoke("call_business", dict(self.CALL, purpose="", questions='["Open?"]'))
        self.assertEqual(sent, dict(self.CALL, questions=["Open?"]))
        for bad in ({"on_behalf_consent": False}, {"on_behalf_consent": "true"}, {"on_behalf_consent": None},
                    {"purpose": "message", "questions": '["Open?"]'}, {"purpose": "sales"}):
            module = importlib.import_module("tools.call_business")
            instance = module.CallBusinessTool()
            instance.runtime = types.SimpleNamespace(credentials={"api_key": "key"})
            with self.subTest(bad=bad), patch("tools._tool.OdileDirectClient") as client:
                with self.assertRaises(ValueError):
                    list(instance._invoke(dict(self.CALL, **bad)))
                client.return_value.call.assert_not_called()

    def test_call_text_states_the_live_rules(self):
        text = json.loads(Path("tools/call_business.yaml").read_text())["description"]["llm"]
        for phrase in ("calls are on by default", "every day, 8:00 to 21:00", "purpose message"):
            self.assertIn(phrase, text)
        for retired in ("human opt-in", "Monday to Friday"):
            self.assertNotIn(retired, text)

    def test_call_text_states_the_free_calls(self):
        definition = json.loads(Path("tools/call_business.yaml").read_text())
        for text in (definition["description"]["llm"], definition["description"]["human"]["en_US"]):
            self.assertIn("first 3 answered calls are free, up to 180 seconds each", text)
        seconds = next(p for p in definition["parameters"] if p["name"] == "max_seconds")
        self.assertIn("A free call ends within 180 seconds.", seconds["llm_description"])

    REACH = dict(number="+15615550123", need="Please call me about a leaking tap.", caller_name="A",
                 callback_number="+15615550199", message_id="r1", on_behalf_consent=True)

    def test_reach_sends_one_message_and_needs_consent(self):
        _, sent = self.invoke("reach_business", dict(self.REACH, business_name=""))
        self.assertEqual(sent, self.REACH)
        _, sent = self.invoke("reach_business", dict(self.REACH, business_name="Harbor Plumbing"))
        self.assertEqual(sent, dict(self.REACH, business_name="Harbor Plumbing"))
        for bad in ({"on_behalf_consent": False}, {"on_behalf_consent": "true"}, {"on_behalf_consent": None}):
            instance = importlib.import_module("tools.reach_business").ReachBusinessTool()
            instance.runtime = types.SimpleNamespace(credentials={"api_key": "key"})
            with self.subTest(bad=bad), patch("tools._tool.OdileDirectClient") as client:
                with self.assertRaises(ValueError):
                    list(instance._invoke(dict(self.REACH, **bad)))
                client.return_value.call.assert_not_called()

    def test_reach_is_offered_and_says_what_it_does(self):
        provider = json.loads(Path("provider/odile.yaml").read_text())
        self.assertIn("tools/reach_business.yaml", provider["tools"])
        definition = json.loads(Path("tools/reach_business.yaml").read_text())
        self.assertEqual([p["name"] for p in definition["parameters"]],
                         ["number", "need", "caller_name", "callback_number", "on_behalf_consent", "message_id", "business_name"])
        for phrase in ("route direct", "route call", "route none", "a call cannot be recalled", "on_behalf_consent true"):
            self.assertIn(phrase, definition["description"]["llm"])

