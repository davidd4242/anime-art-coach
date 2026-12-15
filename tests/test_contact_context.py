import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_context import combine


def V(front, confidence):
    return {"front": front, "confidence": confidence}


def run(extent=None, peers=None, profile=None, vision=None, local=None, parts=(1, 2)):
    return combine(list(parts), extent, peers, profile, vision, local)


class CombineTest(unittest.TestCase):
    def test_local_basis_plus_independent_support_is_adopted(self):
        out = run(extent=V(1, 0.8), peers=V(1, 0.6))
        self.assertEqual(
            (out["front"], out["reason"], out["sources"], out["conflict"]),
            (1, "adopted", ["shape", "peers"], False),
        )
        self.assertAlmostEqual(out["confidence"], 0.872)

    def test_image_level_items_never_decide_alone(self):
        out = run(peers=V(1, 0.9), profile=V(1, 0.9))
        self.assertEqual((out["front"], out["reason"]), (None, "no_local_basis"))

    def test_profile_and_vision_are_one_model_vote(self):
        self.assertEqual(run(profile=V(1, 0.9), vision=V(1, 0.9))["reason"], "single_source")
        out = run(profile=V(1, 0.9), vision=V(1, 0.9), peers=V(1, 0.6))
        self.assertEqual((out["front"], out["sources"]), (1, ["vision", "peers"]))
        out = run(extent=V(1, 0.8), profile=V(2, 0.9), vision=V(1, 0.9))
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (None, "single_source", True))
        self.assertEqual(run(profile=V(2, 0.9), vision=V(1, 0.9))["reason"], "model_self_conflict")

    def test_weak_votes_neither_decide_nor_veto(self):
        self.assertEqual(run(extent=V(1, 0.3), local=V(1, 0.3), peers=V(1, 0.3))["reason"], "no_evidence")
        clean = run(extent=V(1, 0.8), local=V(1, 0.7))
        contested = run(extent=V(1, 0.8), local=V(1, 0.7), vision=V(2, 0.4))
        self.assertEqual((contested["front"], contested["conflict"]), (1, True))
        self.assertLess(contested["confidence"], clean["confidence"])

    def test_strong_contradiction_rejects(self):
        out = run(extent=V(1, 0.8), peers=V(1, 0.7), local=V(2, 0.8))
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (None, "strong_conflict", True))
        self.assertEqual(run(extent=V(1, 0.8), local=V(2, 0.8))["reason"], "tied")

    def test_swapping_parts_is_symmetric(self):
        cases = [
            {"extent": V(1, 0.8), "peers": V(1, 0.6)},
            {"local": V(2, 0.9), "vision": V(2, 0.7), "extent": V(1, 0.4)},
            {"extent": V(1, 0.8), "peers": V(1, 0.7), "local": V(2, 0.8)},
        ]
        for kw in cases:
            self.assertEqual(run(**kw), run(parts=(2, 1), **kw), kw)

    def test_invalid_inputs_and_no_mutation(self):
        for kw in (
            {"extent": V(3, 0.8)},
            {"extent": V(1, 1.5)},
            {"extent": V(1, True)},
            {"extent": "x"},
            {"parts": (1, 1)},
        ):
            with self.assertRaises(ValueError):
                run(**kw)
        kw = {"extent": V(1, 0.8), "profile": V(1, 0.5), "vision": V(2, 0.4)}
        before = copy.deepcopy(kw)
        run(**kw)
        self.assertEqual(kw, before)


if __name__ == "__main__":
    unittest.main()
