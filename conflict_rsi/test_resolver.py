import copy
import unittest

from conflict_rsi.resolver import resolve, resolve_with_audit


def lesson(
    action_class, text, check="Inspect the current observation.", assessment="success"
):
    return dict(
        action_class=action_class, assessment=assessment, lesson=text, next_check=check
    )


class ResolverTests(unittest.TestCase):
    def test_empty_and_single_lesson_have_no_manufactured_alternatives(self):
        for scope in ("task", "action"):
            self.assertEqual(resolve(scope, []), [])
        entry = lesson(
            "localize", "When segmentation fails immediately switch to back-projection."
        )
        active = resolve("action", [entry])
        self.assertIn(entry["lesson"], active[0]["lesson"])
        self.assertEqual(entry["next_check"], active[0]["next_check"])
        self.assertNotIn("retry segmentation", active[0]["lesson"])

    def test_conflict_after_failed_release_uses_held_free_and_unknown_cases(self):
        events = [
            lesson(
                "episode",
                "When a release attempt fails, immediately re-approach and re-grasp.",
            ),
            lesson(
                "episode",
                "When a grasp is secured but the release fails, prioritize re-evaluating the release mechanism over immediately re-grasping.",
            ),
            lesson(
                "episode",
                "Repeatedly cycling between repositioning and release attempts without a distinct diagnostic step should trigger broader replanning.",
            ),
            lesson(
                "episode",
                "When initial placement attempts fail, persisting with repositioning and repeated release attempts can eventually achieve the goal.",
            ),
        ]
        original = copy.deepcopy(events)
        active, audit = resolve_with_audit("task", events)
        self.assertEqual(events, original)
        self.assertEqual(len(active), 1)
        self.assertIn("still visibly held", active[0]["lesson"])
        self.assertIn("separated outside", active[0]["lesson"])
        self.assertIn("Otherwise", active[0]["lesson"])
        self.assertEqual(
            audit["groups"][0]["branch_sources"],
            {
                "regrasp": [1],
                "check_alignment": [2],
                "replan": [3],
                "retry_placement": [4],
            },
        )
        self.assertEqual(resolve("task", events), active)

    def test_failed_mask_and_failed_grasp_have_separate_ordered_decisions(self):
        events = [
            lesson(
                "grasp",
                "A grasp reporting failure despite significant ascent may still have secured the target.",
            ),
            lesson(
                "grasp",
                "A grasp reporting failure despite significant end-effector ascent and closed fingers indicates the object was not securely held, requiring a re-grasp attempt.",
            ),
            lesson(
                "localize",
                "When segmentation fails to provide a target mask, immediately switch to back-projection.",
            ),
            lesson(
                "localize",
                "When segmentation fails to produce a valid mask, do not proceed to back-projection without first re-acquiring a clear visual observation.",
            ),
            lesson(
                "localize",
                "Retrying segmentation after an initial failure can yield a usable mask.",
            ),
            lesson(
                "localize",
                "When segmentation fails to detect the target, immediately switch to an alternative localization method.",
            ),
        ]
        active, audit = resolve_with_audit("action", events)
        self.assertEqual(len(active), 2)
        self.assertTrue(
            all("first matching memory item" in e["lesson"] for e in active)
        )
        self.assertEqual(audit["groups"][0]["context"], "mask")
        self.assertEqual(
            audit["groups"][0]["branch_sources"],
            {"project": [3], "reobserve": [4], "retry_mask": [5], "fallback": [6]},
        )
        self.assertEqual(
            audit["groups"][1]["branch_sources"], {"check_hold": [1], "regrasp": [2]}
        )

    def test_unseen_disagreement_or_prohibition_cannot_publish_opposing_directives(
        self,
    ):
        events = [
            lesson("rotate", "Always rotate left at this point."),
            lesson("rotate", "Rotate right at this point."),
        ]
        active, audit = resolve_with_audit("action", events)
        self.assertEqual(audit["withheld_ids"], [1, 2])
        self.assertEqual(audit["groups"][0]["disposition"], "verify")
        self.assertEqual(len(active), 1)
        self.assertNotIn("rotate left", active[0]["lesson"].lower())
        events = [
            lesson("localize", "Retrying segmentation after a failure may help."),
            lesson("localize", "Never retry segmentation after failure."),
        ]
        active, audit = resolve_with_audit("action", events)
        self.assertEqual(audit["groups"][0]["disposition"], "verify")
        self.assertNotIn("retry segmentation", active[0]["lesson"])

    def test_context_order_and_scope_validation(self):
        entries = [
            lesson("episode", "Acknowledge the situation."),
            lesson("move", "An approach can exhaust its tolerance."),
        ]
        result, audit = resolve_with_audit("action", entries)
        self.assertEqual([x["context"] for x in audit["groups"]], ["move", "episode"])
        self.assertEqual(result, resolve("action", entries[::-1]))
        with self.assertRaises(ValueError):
            resolve("task", [lesson("grasp", "Unknown task scope")])
        with self.assertRaises(ValueError):
            resolve("action", [lesson("not_a_robot_action", "Unexpected operation")])
        with self.assertRaises(ValueError):
            resolve(
                "action", [lesson("grasp", "Check the object", assessment="unknown")]
            )
