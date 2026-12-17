"""Stage 8E unit tests: SQLite calendar meetings, WS bridge sync, and calendar reflexes."""

from __future__ import annotations

from datetime import datetime
import time
import unittest

from core.events import EventBus, EventType
from core.events.contracts import validate_inbound_ws_command
from core.main import _HudBridgeController, _wire_memory_callbacks
from core.memory import MemoryStore
from core.reflex import MockSystemActionBackend, ReflexDispatcher, SystemReflexHandler
from core.router import IntentRouter, RouteType


class _NoCallLLM:
    def ask(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("Calendar reflex must never invoke LLM!")


class _StaticSampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit_once(self) -> None:
        pass


class Stage8ECalendarMeetingsTests(unittest.TestCase):
    def test_memory_store_v3_calendar_meetings_crud(self) -> None:
        with MemoryStore(":memory:") as store:
            self.assertEqual(store.list_meetings(), [])
            m1 = store.add_meeting("2026-12-20", "Design Review", time_str="10:30 AM", created_by="voice")
            m2 = store.add_meeting("2026-12-22", "Release Sync", time_str="3:00 PM", created_by="hud")
            self.assertEqual(m1["date_iso"], "2026-12-20")
            self.assertEqual(m1["time_str"], "10:30 AM")
            self.assertEqual(m1["title"], "Design Review")
            self.assertEqual(m1["created_by"], "voice")

            by_date = store.list_meetings(date_iso="2026-12-20")
            self.assertEqual([m["id"] for m in by_date], [m1["id"]])

            range_rows = store.list_meetings(start_date_iso="2026-12-19", end_date_iso="2026-12-21")
            self.assertEqual([m["id"] for m in range_rows], [m1["id"]])

            deleted = store.delete_meeting("design review")
            self.assertIsNotNone(deleted)
            self.assertEqual(deleted["id"], m1["id"])  # type: ignore[index]

            remaining = store.list_meetings()
            self.assertEqual([m["id"] for m in remaining], [m2["id"]])

            self.assertIsNotNone(store.delete_meeting(m2["id"]))
            self.assertEqual(store.list_meetings(), [])

            with self.assertRaises(ValueError):
                store.add_meeting("2026-02-31", "Invalid Date")

    def test_ws_command_validation_and_calendar_updated_broadcast(self) -> None:
        ok, parsed, err = validate_inbound_ws_command({"cmd": "list_meetings"})
        self.assertTrue(ok, err)
        self.assertEqual(parsed, {"cmd": "list_meetings"})

        ok, parsed, err = validate_inbound_ws_command(
            {"cmd": "add_meeting", "date_iso": "2026-12-20", "title": "Standup", "time_str": "9:30 AM"}
        )
        self.assertTrue(ok, err)
        self.assertEqual(parsed["title"], "Standup")  # type: ignore[index]

        bad_ok, _, _ = validate_inbound_ws_command({"cmd": "add_meeting", "date_iso": "2026-02-30", "title": "Bad"})
        self.assertFalse(bad_ok)

        ok_del, parsed_del, _ = validate_inbound_ws_command({"cmd": "delete_meeting", "id": 1})
        self.assertTrue(ok_del)
        self.assertEqual(parsed_del, {"cmd": "delete_meeting", "id": 1})

        bus = EventBus()
        events = []
        bus.subscribe(events.append)
        with MemoryStore(":memory:") as store:
            ctrl = _HudBridgeController(
                bus=bus,
                ws_port=0,
                on_ask=None,
                memory_store=store,
                telemetry_sampler=_StaticSampler(),
            )
            try:
                ctrl.handle_command(
                    {"cmd": "add_meeting", "date_iso": "2026-12-20", "title": "HUD Meeting", "time_str": "11:00 AM"}
                )
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    e.type == EventType.CALENDAR_UPDATED for e in events
                ):
                    time.sleep(0.02)
                cal_events = [e for e in events if e.type == EventType.CALENDAR_UPDATED]
                self.assertGreaterEqual(len(cal_events), 1)
                self.assertEqual(cal_events[-1].payload["meetings"][0]["title"], "HUD Meeting")

                meeting_id = cal_events[-1].payload["meetings"][0]["id"]
                events.clear()
                ctrl.handle_command({"cmd": "delete_meeting", "id": meeting_id})
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    e.type == EventType.CALENDAR_UPDATED for e in events
                ):
                    time.sleep(0.02)
                cal_events = [e for e in events if e.type == EventType.CALENDAR_UPDATED]
                self.assertEqual(len(cal_events), 1)
                self.assertEqual(cal_events[0].payload["meetings"], [])
            finally:
                ctrl.stop()

    def test_calendar_router_and_dispatcher_fast_reflexes_and_negative_guards(self) -> None:
        fixed_now = lambda: datetime(2026, 12, 15, 10, 0, 0)
        router = IntentRouter(now_fn=fixed_now)
        bus = EventBus()
        events = []
        bus.subscribe(events.append)

        with MemoryStore(":memory:") as store:
            dispatcher = ReflexDispatcher(
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                llm=_NoCallLLM(),
                memory_store=store,
            )
            _wire_memory_callbacks(dispatcher, bus, store)

            # 1. Explicit date + time
            r1 = router.classify("mark a meeting on 2026-12-20 at 10:30am Design Review")
            self.assertEqual(r1.route, RouteType.REFLEX)
            self.assertEqual(r1.intent, "calendar.add")
            self.assertEqual(r1.args["date_iso"], "2026-12-20")
            self.assertEqual(r1.args["time_str"], "10:30 AM")
            self.assertEqual(r1.args["title"], "Design Review")
            res1 = dispatcher.dispatch(r1)
            self.assertTrue(res1.handled)
            self.assertIn("Design Review", res1.response_text)

            # 2. Relative tomorrow + 3pm
            r2 = router.classify("schedule a meeting tomorrow at 3pm Product Sync")
            self.assertEqual(r2.route, RouteType.REFLEX)
            self.assertEqual(r2.intent, "calendar.add")
            self.assertEqual(r2.args["date_iso"], "2026-12-16")
            self.assertEqual(r2.args["time_str"], "3:00 PM")
            res2 = dispatcher.dispatch(r2)
            self.assertTrue(res2.handled)

            # 3. Weekday ("Friday" -> 2026-12-18 from Tue 2026-12-15)
            r3 = router.classify("add meeting Friday Retro")
            self.assertEqual(r3.route, RouteType.REFLEX)
            self.assertEqual(r3.intent, "calendar.add")
            self.assertEqual(r3.args["date_iso"], "2026-12-18")
            self.assertTrue(dispatcher.dispatch(r3).handled)

            # 4. List meetings
            rl = router.classify("what meetings do i have on 2026-12-20")
            self.assertEqual(rl.route, RouteType.REFLEX)
            self.assertEqual(rl.intent, "calendar.list")
            res_list = dispatcher.dispatch(rl)
            self.assertTrue(res_list.handled)
            self.assertIn("Design Review", res_list.response_text)

            # 5. Delete meeting
            rd = router.classify("cancel meeting Design Review")
            self.assertEqual(rd.route, RouteType.REFLEX)
            self.assertEqual(rd.intent, "calendar.delete")
            res_del = dispatcher.dispatch(rd)
            self.assertTrue(res_del.handled)
            self.assertIn("Cancelled meeting 'Design Review'", res_del.response_text)

            cal_events = [e for e in events if e.type == EventType.CALENDAR_UPDATED]
            self.assertGreaterEqual(len(cal_events), 4)

            # 6. Negative & RAG disambiguation invariants
            neg_phrases = (
                "we ran out of time at the end of the meeting",
                "calendar date conventions",
                "don't schedule a meeting",
            )
            for phrase in neg_phrases:
                rr = router.classify(phrase)
                self.assertEqual(rr.route, RouteType.CONVERSATION, f"Should not hijack '{phrase}'")

            rag_r = router.classify("search my documents for meeting notes")
            self.assertEqual(rag_r.intent, "rag.search")


if __name__ == "__main__":
    unittest.main()
