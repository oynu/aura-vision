"""
test_posture_alert.py
Self-contained verification test for Step 4:
Verifies that posture flags alone NEVER raise the Alert Level.
Verifies High alert strictly requires confirmed weapon candidate.
Verifies Low alert requires confirmed aggressive action.
Verifies Explainable Why breakdown and disclaimers.
"""

from posture_attention import PostureAttentionEngine


class DummyLandmark:
    def __init__(self, x=0.5, y=0.5, z=0.0, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def create_dummy_pose(hand_in_pocket=False, hand_behind_back=False, low_vis=False):
    lm = [DummyLandmark() for _ in range(33)]
    # Shoulders
    lm[11] = DummyLandmark(0.4, 0.3, 0.0, 1.0)
    lm[12] = DummyLandmark(0.6, 0.3, 0.0, 1.0)
    # Hips
    lm[23] = DummyLandmark(0.4, 0.7, 0.0, 1.0)
    lm[24] = DummyLandmark(0.6, 0.7, 0.0, 1.0)

    if hand_in_pocket:
        # Wrist at hip with low visibility
        lm[15] = DummyLandmark(0.41, 0.71, 0.0, 0.2)
        lm[16] = DummyLandmark(0.59, 0.71, 0.0, 0.2)
    elif hand_behind_back:
        # Wrist behind hip
        lm[15] = DummyLandmark(0.5, 0.7, 0.35, 0.2)
        lm[16] = DummyLandmark(0.5, 0.7, 0.35, 0.2)
    elif low_vis:
        lm[15] = DummyLandmark(0.4, 0.9, 0.0, 0.1)
        lm[16] = DummyLandmark(0.6, 0.9, 0.0, 0.1)
    return lm


def run_test():
    print("=" * 64)
    print("      TESTING EXPLAINABLE ALERT LEVEL RULES (STEP 4)")
    print("=" * 64)

    engine = PostureAttentionEngine()
    engine.enabled = True

    # TEST 1: Posture signals alone MUST NOT raise alert level
    print("\n[TEST 1] Posture signals alone (hand in pocket)...")
    pose = create_dummy_pose(hand_in_pocket=True)
    res = None
    for _ in range(10):  # Run multiple frames to trigger temporal state machine
        res = engine.evaluate_person("p1", pose, hands_info=[])

    print(f"  Active flags: {res['active_flags']}")
    print(f"  Attention Level: {res['attention_level']}")
    assert res["attention_level"] == "None", (
        f"VIOLATION: Posture signals raised attention level to '{res['attention_level']}'! "
        "Posture signals MUST remain informational only and NEVER raise alert level."
    )
    assert "Notice:" in res["disclaimer"]
    print("  [PASS] Posture signals remained neutral with Attention Level = None.")

    # TEST 2: Confirmed weapon candidate strictly sets High alert
    print("\n[TEST 2] Confirmed weapon candidate presence...")
    res_weap = engine.evaluate_person("p1", pose, hands_info=[], has_confirmed_weapon=True)
    print(f"  Attention Level: {res_weap['attention_level']}")
    print(f"  Why Breakdown: {res_weap['why_breakdown'][0]['signal']}")
    assert res_weap["attention_level"] == "High", f"Expected 'High', got '{res_weap['attention_level']}'"
    print("  [PASS] Confirmed weapon correctly triggered 'High' alert.")

    # TEST 3: Confirmed aggressive action sets Low alert
    print("\n[TEST 3] Confirmed aggressive action (fighting)...")
    actions = [("fighting", 0.92, "Aggressive martial posture")]
    res_action = engine.evaluate_person("p1", pose, hands_info=[], confirmed_actions=actions, face_expression="Angry")
    print(f"  Attention Level: {res_action['attention_level']}")
    print(f"  Score: {res_action['total_score']:.2f}")
    assert res_action["attention_level"] == "Low", f"Expected 'Low', got '{res_action['attention_level']}'"
    assert res_action["total_score"] >= 0.70
    print("  [PASS] Aggressive action + angry expression correctly triggered 'Low' alert with boost.")

    print("\n[PASS] All Step 4 Alert Level & Explainability tests passed successfully!")


if __name__ == "__main__":
    run_test()
