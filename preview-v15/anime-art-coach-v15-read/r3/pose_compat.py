"""R3 schema adapter for v14 runs without the optional upper-body recovery pass.

If the pass ran, v14 saves initial_joints before replacing any keys. If it did
not, joints itself still holds the original peak scores. Never fabricate them.
"""
import hashlib
import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve()
ORIGINAL = SOURCE.with_name("gate.py")
EXPECTED = "f82b172848dc165c7df6f941ca6fcda96c37f79db0029698ad6711b522667647"


def main():
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Requires the original frozen R3 gate")
    spec = importlib.util.spec_from_file_location("region_review", ORIGINAL)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    original_pose_banks = gate.pose_banks

    def pose_banks(pose, shape, width):
        if "initial_joints" not in pose:
            if "upper_body" in pose:
                raise ValueError("Recovery ran without original scores; abstain from this analysis")
            if not all("score" in pose.get("joints", {}).get(k,{}) for k in pose["joint_order"]):
                raise ValueError("Missing original pose scores; abstain from this analysis")
            pose = {**pose, "initial_joints":pose["joints"]}
        return original_pose_banks(pose, shape, width)

    gate.pose_banks = pose_banks
    gate.POLICY = {**gate.POLICY, "adapter_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   "adapter": "pose-compat-1: if no upper_body pass, take original scores from joints; no replacement or threshold change"}
    gate.main()


if __name__=="__main__":
    main()
