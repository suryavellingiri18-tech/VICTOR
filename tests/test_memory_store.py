"""Tests for Stage 5 pure-stdlib SQLite MemoryStore, reflexes, LLM injection, and HUD sync."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.events import EventBus, EventType
from core.llm.brain import HybridLLMBrain, LLMConfig
from core.llm.contracts import LLMMessage, LLMResponse
from core.main import _HudBridgeController, _dispatch_text_turn_to_bus, run_hud_cli
from core.memory import MemoryStore
from core.reflex.dispatcher import ReflexDispatcher
from core.router import IntentRouter, RouteType


class _CapturingProvider:
    model_name = "mock-3b"

    def __init__(self, reply: str = "Noted.") -> None:
        self.calls: list[list[LLMMessage]] = []
        self._reply = reply

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int = 256,
        tools=None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(
            provider="ollama",
            model=self.model_name,
            text=self._reply,
            latency_ms=4.2,
            used_fallback=False,
        )


class _DummySampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit_once(self) -> None:
        pass


class _DummyVision:
    def set_enabled(self, enabled: bool, show_feed: bool | None = None) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_state_payload(self) -> dict[str, object]:
        return {"active": False, "camera_ok": False, "fps": 0, "show_feed": True, "error": None}


class MemoryStoreTests(unittest.TestCase):
    def test_file_wal_mode_and_clean_close_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "victor_memory.db"
            store = MemoryStore(db_path)
            self.assertEqual(store.get_journal_mode(), "wal")
            saved = store.save_fact("editor", "VS Code", category="preference")
            self.assertEqual(saved["key"], "editor")
            self.assertEqual(saved["value"], "VS Code")
            store.close()
            self.assertTrue(store.closed)
            store.close()  # Idempotent close

            reopened = MemoryStore(db_path)
            try:
                facts = reopened.list_facts()
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0]["value"], "VS Code")
            finally:
                reopened.close()

    def test_facts_crud_upsert_search_wildcard_escape_and_forget(self) -> None:
        with MemoryStore(":memory:") as store:
            f1 = store.save_fact("Favorite Color", "blue", category="preference")
            f2 = store.save_fact("  favorite   color ", "cobalt")
            self.assertEqual(f1["id"], f2["id"])
            self.assertEqual(f2["value"], "cobalt")

            store.save_fact("coffee", "black")
            self.assertEqual(len(store.list_facts()), 2)

            # Literal '%' must not match everything when escaped
            self.assertEqual(store.search_facts("%"), [])
            self.assertEqual(store.forget_facts("%"), 0)
            self.assertEqual(store.forget_facts("   "), 0)
            self.assertEqual(len(store.list_facts()), 2)

            self.assertEqual(store.forget_facts("coffee"), 1)
            self.assertEqual(len(store.list_facts()), 1)
            self.assertGreaterEqual(store.clear_facts(), 1)
            self.assertEqual(store.list_facts(), [])

    def test_turns_and_tasks_crud(self) -> None:
        with MemoryStore(":memory:") as store:
            with self.assertRaises(ValueError):
                store.log_turn(" ", " ")

            t1 = store.log_turn("hi", "hello", route="CONVERSATION", latency_ms=12.5, tools=[{"tool": "ping"}])
            t2 = store.log_turn("time", "noon", route="REFLEX", latency_ms=0.5)
            turns = store.list_turns(limit=10)
            self.assertEqual([t["id"] for t in turns], [t2["id"], t1["id"]])
            self.assertEqual(turns[1]["tools"], [{"tool": "ping"}])

            task_a = store.add_task("Buy coffee", due_hint="tomorrow")
            task_b = store.add_task("Review PR")
            self.assertEqual([t["id"] for t in store.list_tasks()], [task_b["id"], task_a["id"]])

            done_b = store.toggle_task(task_b["id"])
            self.assertIsNotNone(done_b)
            assert done_b is not None
            self.assertEqual(done_b["status"], "done")
            self.assertIsNotNone(done_b["completed_at"])

            # Open tasks sort ahead of done tasks
            ordered = store.list_tasks()
            self.assertEqual(ordered[0]["id"], task_a["id"])
            self.assertEqual(ordered[1]["id"], task_b["id"])

            completed_a = store.complete_task("coffee")
            self.assertIsNotNone(completed_a)
            assert completed_a is not None
            self.assertEqual(completed_a["status"], "done")

            self.assertTrue(store.delete_task(task_a["id"]))
            self.assertEqual(len(store.list_tasks()), 1)

    def test_thread_safety_concurrent_writes_and_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MemoryStore(Path(tmpdir) / "concurrent.db")
            try:
                def _worker(idx: int) -> None:
                    store.save_fact(f"k-{idx}", f"v-{idx}")
                    store.add_task(f"task-{idx}")
                    store.log_turn(f"q-{idx}", f"a-{idx}", route="REFLEX", latency_ms=1.0)
                    _ = store.list_facts(limit=10)

                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(_worker, range(24)))

                self.assertEqual(len(store.list_facts(limit=50)), 24)
                self.assertEqual(len(store.list_tasks(limit=50)), 24)
                self.assertEqual(len(store.list_turns(limit=50)), 24)
            finally:
                store.close()

    def test_context_snippet_budget_and_relevance(self) -> None:
        with MemoryStore(":memory:") as store:
            store.save_fact("favorite language", "Python")
            store.save_fact("home city", "Austin")
            for idx in range(15):
                store.save_fact(f"filler-{idx}", "x" * 60)

            snippet = store.build_context_snippet("What programming language do I use?", max_chars=600)
            self.assertLessEqual(len(snippet), 600)
            self.assertIn("favorite language: Python", snippet)

            tiny = store.build_context_snippet("language", max_chars=40)
            self.assertLessEqual(len(tiny), 40)


class MemoryRouterAndBrainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter()
        self.store = MemoryStore(":memory:")
        self.mem_events = 0
        self.task_events = 0
        self.dispatcher = ReflexDispatcher(
            memory_store=self.store,
            on_memory_change=lambda: setattr(self, "mem_events", self.mem_events + 1),
            on_tasks_change=lambda: setattr(self, "task_events", self.task_events + 1),
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_bare_memory_and_task_inputs_are_ambiguous_not_mutating(self) -> None:
        for phrase in ("remember", "remember that", "forget", "forget about", "add task", "complete task"):
            res = self.router.classify(phrase)
            self.assertEqual(res.route, RouteType.AMBIGUOUS, msg=phrase)
        self.assertEqual(self.store.list_facts(), [])
        self.assertEqual(self.store.list_tasks(), [])

    def test_memory_and_task_reflex_roundtrips(self) -> None:
        r_save = self.router.classify("remember that my favorite editor is VS Code")
        self.assertEqual(r_save.route, RouteType.REFLEX)
        self.assertEqual(r_save.intent, "memory.save")
        res_save = self.dispatcher.dispatch(r_save)
        self.assertTrue(res_save.handled)
        self.assertEqual(self.mem_events, 1)

        r_recall = self.router.classify("what do you remember about editor")
        res_recall = self.dispatcher.dispatch(r_recall)
        self.assertTrue(res_recall.handled)
        self.assertIn("VS Code", res_recall.response_text)

        r_forget = self.router.classify("forget editor")
        res_forget = self.dispatcher.dispatch(r_forget)
        self.assertTrue(res_forget.handled)
        self.assertEqual(self.mem_events, 2)
        self.assertEqual(self.store.list_facts(), [])

        r_add = self.router.classify("add task buy coffee tomorrow")
        res_add = self.dispatcher.dispatch(r_add)
        self.assertTrue(res_add.handled)
        self.assertEqual(self.task_events, 1)
        tasks = self.store.list_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["title"], "buy coffee")
        self.assertEqual(tasks[0]["due_hint"], "tomorrow")

        r_list = self.router.classify("list tasks")
        res_list = self.dispatcher.dispatch(r_list)
        self.assertIn("buy coffee", res_list.response_text)

        r_done = self.router.classify("complete task coffee")
        res_done = self.dispatcher.dispatch(r_done)
        self.assertTrue(res_done.handled)
        self.assertEqual(self.task_events, 2)
        self.assertEqual(self.store.list_tasks()[0]["status"], "done")

    def test_llm_brain_injects_bounded_memory_without_polluting_history(self) -> None:
        provider = _CapturingProvider(reply="You prefer VS Code.")
        brain = HybridLLMBrain(
            providers={"ollama": provider},
            config=LLMConfig(provider_order=("ollama",)),
        )
        self.store.save_fact("editor", "VS Code")
        dispatcher = ReflexDispatcher(llm=brain, memory_store=self.store)

        route_res = self.router.classify("Which editor should I open for Python?")
        self.assertEqual(route_res.route, RouteType.CONVERSATION)
        reflex_res = dispatcher.dispatch(route_res)
        self.assertTrue(reflex_res.handled)
        self.assertEqual(len(provider.calls), 1)
        sys_msg = provider.calls[0][0].content
        self.assertIn("[Local Memory]", sys_msg)
        self.assertIn("editor: VS Code", sys_msg)

        # Direct brain call with oversized memory_context caps cleanly to <= 600 chars
        brain.ask("hello", voice_mode=False, memory_context="Z" * 900)
        injected_section = provider.calls[1][0].content.split("[Local Memory]\n", 1)[1]
        self.assertLessEqual(len(injected_section), 600)
        self.assertFalse(any("[Local Memory]" in msg.content for msg in brain.history))


class HudMemoryBridgeTests(unittest.TestCase):
    def test_ws_bridge_archive_commands_and_turn_logging(self) -> None:
        store = MemoryStore(":memory:")
        bus = EventBus()
        router = IntentRouter()
        dispatcher = ReflexDispatcher(memory_store=store)
        lock = threading.Lock()
        received: list[EventType] = []
        confirm_payloads: list[dict[str, Any]] = []

        def _on_ev(ev: Any) -> None:
            received.append(ev.type)
            if ev.type == EventType.CONFIRM_REQUIRED:
                confirm_payloads.append(dict(ev.payload))

        bus.subscribe(_on_ev)

        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=lambda text: _dispatch_text_turn_to_bus(
                text,
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=lock,
                bus=bus,
                source="hud",
                memory_store=store,
            ),
            output_fn=lambda _msg: None,
            telemetry_sampler=_DummySampler(),
            vision_engine=_DummyVision(),
            memory_store=store,
        )
        try:
            ctrl.start()
            self.assertIn(EventType.MEMORY_UPDATED, received)
            self.assertIn(EventType.TASKS_UPDATED, received)
            self.assertIn(EventType.HISTORY_UPDATED, received)

            store.save_fact("city", "Austin")
            fact_id = store.list_facts()[0]["id"]

            ctrl.handle_command({"cmd": "task_add", "title": "Ship Stage 5"})
            ctrl.handle_command({"cmd": "ask", "text": "what time is it"})

            # Wait briefly for single-worker executor
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if store.list_tasks() and store.list_turns():
                    break
                time.sleep(0.02)

            tasks = store.list_tasks()
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["title"], "Ship Stage 5")
            turns = store.list_turns()
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["route"], "REFLEX")

            ctrl.handle_command({"cmd": "task_toggle", "id": tasks[0]["id"]})
            ctrl.handle_command({"cmd": "memory_delete", "id": fact_id})
            ctrl.handle_command({"cmd": "task_delete", "id": tasks[0]["id"]})

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if len(confirm_payloads) >= 2:
                    break
                time.sleep(0.02)

            self.assertEqual(len(confirm_payloads), 2)
            # Still intact before server-issued action_id confirmation!
            self.assertEqual(len(store.list_facts()), 1)
            self.assertEqual(len(store.list_tasks()), 1)

            for cp in confirm_payloads:
                ctrl.handle_command({"cmd": "confirm_action", "action_id": cp["action_id"]})

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if not store.list_facts() and not store.list_tasks():
                    break
                time.sleep(0.02)

            self.assertEqual(store.list_facts(), [])
            self.assertEqual(store.list_tasks(), [])
        finally:
            ctrl.stop()
            store.close()

    def test_run_hud_cli_closes_owned_memory_store_on_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "hud_owned.db"
            created_stores: list[MemoryStore] = []
            orig_memory_store = MemoryStore

            def _make_store() -> MemoryStore:
                inst = orig_memory_store(db_path)
                created_stores.append(inst)
                return inst

            bus = EventBus()
            with patch("core.memory.MemoryStore", side_effect=_make_store):
                rc = run_hud_cli(
                    output_fn=lambda _m: None,
                    ws_port=0,
                    event_bus=bus,
                    telemetry_sampler=_DummySampler(),
                    vision_engine=_DummyVision(),
                    sleep_fn=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()),
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(created_stores), 1)
            self.assertTrue(created_stores[0].closed)

    def test_relevance_filtering_prevents_unrelated_memory_leakage(self) -> None:
        with MemoryStore(":memory:") as store:
            store.save_fact("laptop_gpu", "my laptop has an RTX 3050")
            store.save_fact("favorite_drink", "espresso")

            # Unrelated turn + unrelated immediate previous turn -> empty memory snippet
            self.assertEqual(
                store.build_context_snippet(
                    "where is it playing from?",
                    previous_query="whats playing",
                ),
                "",
            )
            self.assertEqual(store.build_context_snippet("explain recursion cleanly"), "")

            # Direct keyword match -> injects only matching fact
            gpu_snippet = store.build_context_snippet("whats my laptop gpu")
            self.assertIn("RTX 3050", gpu_snippet)
            self.assertNotIn("espresso", gpu_snippet)

            # Broad self-memory recall -> returns saved facts cleanly
            bio_snippet = store.build_context_snippet("what do you know about me?")
            self.assertIn("RTX 3050", bio_snippet)


if __name__ == "__main__":
    unittest.main()
