import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FRONTEND_ORIGIN", "https://sherlockdapoo.github.io")
os.environ.setdefault("GITHUB_OAUTH_CLIENT_ID", "test-client")
os.environ.setdefault("GITHUB_OAUTH_CLIENT_SECRET", "test-secret")
os.environ.setdefault("GITHUB_ACTIONS_TOKEN", "test-actions-token")
os.environ.setdefault("OAUTH_CALLBACK_URL", "https://launcher.example/auth/callback")

from fastapi import HTTPException
from fastapi.testclient import TestClient
import main


class LauncherSecurityTests(unittest.TestCase):
    def setUp(self):
        main.tickets.clear()
        main.last_dispatch_at = 0
        main.dispatch_lock = asyncio.Lock()
        main.metrics_cache_payload = None
        main.metrics_cache_at = 0.0
        self.client = TestClient(main.app)

    def test_dashboard_metrics_proxy_returns_validated_hugging_face_document(self):
        payload = {
            "schema": "sherlock-ai-cloud-metrics",
            "schema_version": 1,
            "status": {"status": "completed", "run_id": 123},
            "history": [{"steps": 10}],
        }
        remote_response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: payload,
        })()
        fake_client = AsyncMock()
        fake_client.get.return_value = remote_response

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            response = self.client.get("/api/training/metrics")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), payload)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertTrue(fake_client.get.call_args.args[0].startswith("https://huggingface.co/"))

    def test_dashboard_metrics_proxy_caches_successful_document(self):
        payload = {
            "schema": "sherlock-ai-cloud-metrics",
            "schema_version": 1,
            "status": {"status": "completed"},
            "history": [],
        }
        remote_response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: payload,
        })()
        fake_client = AsyncMock()
        fake_client.get.return_value = remote_response

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            first = self.client.get("/api/training/metrics")
            second = self.client.get("/api/training/metrics")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(fake_client.get.await_count, 1)

    def test_dashboard_metrics_proxy_rejects_wrong_schema(self):
        remote_response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: {"schema": "unexpected", "history": [], "status": {}},
        })()
        fake_client = AsyncMock()
        fake_client.get.return_value = remote_response

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            response = self.client.get("/api/training/metrics")
        self.assertEqual(response.status_code, 502)

    def test_login_redirect_uses_configured_callback_and_state_cookie(self):
        response = self.client.get("/auth/login", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertIn("scope=read%3Auser", response.headers["location"])
        self.assertNotIn("workflow", response.headers["location"])
        self.assertIn("redirect_uri=https%3A%2F%2Flauncher.example%2Fauth%2Fcallback", response.headers["location"])
        self.assertIn("sherlock_oauth_state", response.headers["set-cookie"])
        self.assertIn("httponly", response.headers["set-cookie"].lower())
        self.assertIn("secure", response.headers["set-cookie"].lower())

    def test_launch_request_rejects_session_duration_count_mismatch(self):
        payload = main.LaunchRequest(sessions="2", session_minutes="220")
        with self.assertRaisesRegex(ValueError, "one value"):
            payload.workflow_inputs()

    def test_launch_request_accepts_exact_duration_plan(self):
        payload = main.LaunchRequest(sessions="2", session_minutes="220,220")
        self.assertEqual(payload.workflow_inputs()["session_minutes"], "220,220")

    def test_launcher_enforces_the_workflow_330_minute_ceiling(self):
        payload = main.LaunchRequest(sessions="3", training_minutes=330, session_minutes="330,330,330")
        self.assertEqual(payload.workflow_inputs()["session_minutes"], "330,330,330")
        with self.assertRaises(ValueError):
            main.LaunchRequest(training_minutes=331)
        with self.assertRaisesRegex(ValueError, "1 to 330"):
            main.LaunchRequest(sessions="1", session_minutes="331").workflow_inputs()

    def test_dispatch_rejects_wrong_origin_without_consuming_ticket(self):
        ticket = "test-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        response = self.client.post(
            "/api/training/dispatch", headers={"Origin": "https://evil.example", "Authorization": "Bearer " + ticket},
            json={"sessions": "1", "session_minutes": "60"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertIn(ticket, main.tickets)

    def test_dispatch_accepts_current_github_200_response_and_returns_run_link(self):
        ticket = "current-api-response-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        workflow_response = type("Response", (), {"status_code": 200, "json": lambda self: {"state": "active"}})()
        runs_response = type("Response", (), {"status_code": 200, "json": lambda self: {"workflow_runs": []}})()
        dispatch_response = type("Response", (), {
            "status_code": 200,
            "json": lambda self: {
                "workflow_run_id": 987654321,
                "run_url": "https://api.github.com/repos/sherlockdapoo/Sherlock-AI/actions/runs/987654321",
                "html_url": "https://github.com/sherlockdapoo/Sherlock-AI/actions/runs/987654321",
            },
        })()
        fake_client = AsyncMock()
        fake_client.get.side_effect = [workflow_response, runs_response, runs_response]
        fake_client.post.return_value = dispatch_response

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            response = self.client.post(
                "/api/training/dispatch",
                headers={"Origin": "https://sherlockdapoo.github.io", "Authorization": "Bearer " + ticket},
                json={"sessions": "1", "session_minutes": "120", "training_minutes": 330},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["accepted"])
        self.assertEqual(response.json()["workflow_run_id"], 987654321)
        self.assertEqual(response.json()["html_url"], "https://github.com/sherlockdapoo/Sherlock-AI/actions/runs/987654321")
        self.assertNotIn(ticket, main.tickets)

    def test_dispatch_consumes_ticket_and_sends_workflow_inputs(self):
        ticket = "single-use-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        fake_response = type("Response", (), {"status_code": 204, "json": lambda self: {}})()
        fake_client = AsyncMock()
        workflow_response = type("Response", (), {"status_code": 200, "json": lambda self: {"state": "active"}})()
        runs_response = type("Response", (), {"status_code": 200, "json": lambda self: {"workflow_runs": []}})()
        fake_client.get.side_effect = [workflow_response, runs_response, runs_response]
        fake_client.post.return_value = fake_response
        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False
        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            response = self.client.post(
                "/api/training/dispatch",
                headers={"Origin": "https://sherlockdapoo.github.io", "Authorization": "Bearer " + ticket},
                json={"sessions": "2", "session_minutes": "220,220", "training_minutes": 330}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["accepted"])
        self.assertNotIn(ticket, main.tickets)
        self.assertEqual(fake_client.post.call_args.kwargs["json"]["inputs"]["session_minutes"], "220,220")
        self.assertEqual(fake_client.post.call_args.kwargs["json"]["ref"], "main")
        self.assertEqual(fake_client.post.call_args.kwargs["headers"]["Authorization"], "Bearer test-actions-token")

    def test_concurrent_dispatch_requests_cannot_enqueue_two_training_runs(self):
        tickets = ["concurrent-ticket-a", "concurrent-ticket-b"]
        for ticket in tickets:
            main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}

        workflow_response = type("Response", (), {"status_code": 200, "json": lambda self: {"state": "active"}})()
        runs_response = type("Response", (), {"status_code": 200, "json": lambda self: {"workflow_runs": []}})()
        dispatch_response = type("Response", (), {"status_code": 204, "json": lambda self: {}})()
        fake_client = AsyncMock()

        async def fake_get(url, **kwargs):
            await asyncio.sleep(0.02)
            if url.endswith("/actions/workflows/" + main.WORKFLOW):
                return workflow_response
            return runs_response

        async def fake_post(*args, **kwargs):
            await asyncio.sleep(0.02)
            return dispatch_response

        fake_client.get.side_effect = fake_get
        fake_client.post.side_effect = fake_post

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        async def dispatch_both():
            with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
                payload = main.LaunchRequest(sessions="1", session_minutes="60")
                return await asyncio.gather(
                    main.dispatch_training(payload, None, authorization="Bearer " + tickets[0], origin="https://sherlockdapoo.github.io"),
                    main.dispatch_training(payload, None, authorization="Bearer " + tickets[1], origin="https://sherlockdapoo.github.io"),
                    return_exceptions=True,
                )

        results = asyncio.run(dispatch_both())
        accepted = [result for result in results if isinstance(result, dict) and result.get("accepted")]
        rejected = [result for result in results if isinstance(result, HTTPException)]
        self.assertEqual(len(accepted), 1, results)
        self.assertEqual(len(rejected), 1, results)
        self.assertEqual(rejected[0].status_code, 429)
        self.assertEqual(fake_client.post.await_count, 1, "only one GitHub workflow dispatch may be sent")
        self.assertTrue(all(ticket not in main.tickets for ticket in tickets))



    def test_stop_cancels_runs_and_waits_until_successor_workflows_are_gone(self):
        ticket = "stop-active-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        queued = {"id": 101, "status": "queued"}
        running = {"id": 202, "status": "in_progress"}
        empty = {"workflow_runs": []}
        def response(runs):
            return type("Response", (), {
                "status_code": 200,
                "json": lambda self: {"workflow_runs": runs},
            })()
        fake_client = AsyncMock()
        fake_client.get.side_effect = [
            response([queued]), response([running]),
            response([]), response([]), response([]), response([]),
        ]
        fake_client.post.return_value = type("Response", (), {"status_code": 202})()

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()), \
             patch.object(main.asyncio, "sleep", new=AsyncMock()):
            response_result = self.client.post(
                "/api/training/stop",
                headers={"Origin": "https://sherlockdapoo.github.io", "Authorization": "Bearer " + ticket},
                json={},
            )
        self.assertEqual(response_result.status_code, 200, response_result.text)
        self.assertTrue(response_result.json()["stopped"])
        self.assertEqual(response_result.json()["cancelled_runs"], 2)
        self.assertEqual(fake_client.post.await_count, 2)
        self.assertEqual(fake_client.get.await_count, 6, "the endpoint must verify two consecutive idle snapshots after cancellation")
        self.assertNotIn(ticket, main.tickets)

    def test_stop_with_no_active_runs_returns_verified_idle_not_a_fake_cancellation(self):
        ticket = "stop-idle-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        empty = type("Response", (), {"status_code": 200, "json": lambda self: {"workflow_runs": []}})()
        fake_client = AsyncMock()
        fake_client.get.return_value = empty

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()), \
             patch.object(main.asyncio, "sleep", new=AsyncMock()):
            response_result = self.client.post(
                "/api/training/stop",
                headers={"Origin": "https://sherlockdapoo.github.io", "Authorization": "Bearer " + ticket},
                json={},
            )
        self.assertEqual(response_result.status_code, 200, response_result.text)
        self.assertTrue(response_result.json()["stopped"])
        self.assertEqual(response_result.json()["cancelled_runs"], 0)
        self.assertEqual(fake_client.post.await_count, 0)
        self.assertEqual(fake_client.get.await_count, 4, "idle must be confirmed in two separate snapshots")

    def test_stop_does_not_claim_success_when_github_cannot_list_active_runs(self):
        ticket = "stop-verification-failure-ticket"
        main.tickets[ticket] = {"login": "sherlockdapoo", "expires_at": 9999999999}
        failed = type("Response", (), {"status_code": 503, "json": lambda self: {}})()
        fake_client = AsyncMock()
        fake_client.get.return_value = failed

        class ClientContext:
            async def __aenter__(self): return fake_client
            async def __aexit__(self, *args): return False

        with patch.object(main.httpx, "AsyncClient", return_value=ClientContext()):
            response_result = self.client.post(
                "/api/training/stop",
                headers={"Origin": "https://sherlockdapoo.github.io", "Authorization": "Bearer " + ticket},
                json={},
            )
        self.assertEqual(response_result.status_code, 503)
        self.assertNotIn("stopped", response_result.json())

if __name__ == "__main__":
    unittest.main()
