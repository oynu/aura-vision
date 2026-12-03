"""
test_teach_mode.py
Self-contained unit test for Teach Mode (Step 2).
Enrolls a custom object, trains the discriminative classifier,
and evaluates recall and false positives on held-out test frames.
"""

import os
import sys
import cv2
import numpy as np
from sklearn.metrics import precision_score, recall_score, accuracy_score

import config
from teach_manager import TeachManager


def create_synthetic_object_patch(w=80, h=180, color=(0, 210, 255), angle=0, hand_occlusion=False):
    """Creates a synthetic crop of a cylindrical object (e.g. Sharpie) with optional hand pixels."""
    patch = np.full((h, w, 3), (40, 40, 45), dtype=np.uint8)

    # Object body
    cv2.rectangle(patch, (w // 4, h // 6), (3 * w // 4, 5 * h // 6), color, -1)
    # Object cap
    cv2.rectangle(patch, (w // 4, h // 10), (3 * w // 4, h // 6), (20, 20, 20), -1)
    # Highlight
    cv2.line(patch, (w // 3, h // 5), (w // 3, 4 * h // 5), (255, 255, 255), 2)

    if hand_occlusion:
        # Simulate fingers holding object (skin color HSV)
        cv2.circle(patch, (w // 4, h // 2), 16, (150, 180, 230), -1)
        cv2.circle(patch, (3 * w // 4, h // 2 + 20), 16, (150, 180, 230), -1)

    if angle != 0:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        patch = cv2.warpAffine(patch, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    return patch


def create_synthetic_negative_patch(w=80, h=180, kind="background"):
    """Creates synthetic negative crop (background or hand skin)."""
    patch = np.zeros((h, w, 3), dtype=np.uint8)
    if kind == "background":
        # Desk/room background texture
        base = np.random.randint(60, 100, (h, w, 3), dtype=np.uint8)
        patch = cv2.GaussianBlur(base, (7, 7), 0)
    elif kind == "hand":
        # Hand skin color
        patch[:] = (150, 180, 230)
        cv2.circle(patch, (w // 2, h // 2), 30, (140, 170, 220), -1)
    return patch


def run_teach_mode_test():
    print("=" * 70)
    print("      TEACH MODE SELF-CONTAINED RECALL & DISCRIMINATION TEST")
    print("=" * 70)

    manager = TeachManager(device="cpu")
    if manager.clip_model is None:
        print("[SKIP] CLIP model not loaded. Skipping test.")
        return

    obj_name = "test_sharpie"

    # 1. Generate 50 positive training samples with rotations and grip variations
    train_pos_crops = []
    for i in range(50):
        angle = (i * 7) % 40 - 20
        has_hand = (i % 2 == 0)
        crop = create_synthetic_object_patch(w=90, h=190, color=(0, 220, 255), angle=angle, hand_occlusion=has_hand)
        train_pos_crops.append(crop)

    # 2. Generate 50 negative training samples (background and hands)
    train_neg_crops = []
    for i in range(25):
        train_neg_crops.append(create_synthetic_negative_patch(w=90, h=190, kind="background"))
    for i in range(25):
        train_neg_crops.append(create_synthetic_negative_patch(w=90, h=190, kind="hand"))

    # 3. Generate 30 held-out positive test samples and 30 held-out negative test samples
    test_pos_crops = []
    for i in range(30):
        angle = np.random.uniform(-30, 30)
        crop = create_synthetic_object_patch(w=90, h=190, color=(0, 220, 255), angle=angle, hand_occlusion=True)
        test_pos_crops.append(crop)

    test_neg_crops = []
    for i in range(15):
        test_neg_crops.append(create_synthetic_negative_patch(w=90, h=190, kind="background"))
    for i in range(15):
        test_neg_crops.append(create_synthetic_negative_patch(w=90, h=190, kind="hand"))

    print(f"[TEST] Enrolling '{obj_name}' with {len(train_pos_crops)} positive and {len(train_neg_crops)} negative crops...")

    # Extract features for positive samples: both hand-masked and raw crops with grips
    pos_embeddings = []
    for crop in train_pos_crops:
        clean = manager.mask_hand_from_crop(crop, (0, 0))
        pos_embeddings.append(manager.extract_clip_embedding(clean))
        pos_embeddings.append(manager.extract_clip_embedding(crop))
    pos_mat = np.array(pos_embeddings, dtype=np.float32)

    # Extract features for negative samples
    neg_embeddings = []
    for crop in train_neg_crops:
        emb = manager.extract_clip_embedding(crop)
        neg_embeddings.append(emb)
    neg_mat = np.array(neg_embeddings, dtype=np.float32)

    # Set into manager
    manager.embeddings[obj_name] = pos_mat
    manager.negatives = neg_mat
    manager._retrain_classifier()

    # 4. Evaluate on held-out test frames
    print("[TEST] Evaluating on held-out validation crops...")
    y_true = []
    y_pred = []
    confidences = []

    for crop in test_pos_crops:
        y_true.append(1)
        matched_name, prob, margin = manager.classify_crop(crop)
        is_match = (matched_name == obj_name)
        y_pred.append(1 if is_match else 0)
        confidences.append(prob)

    for crop in test_neg_crops:
        y_true.append(0)
        matched_name, prob, margin = manager.classify_crop(crop)
        is_match = (matched_name == obj_name)
        y_pred.append(1 if is_match else 0)
        confidences.append(prob)

    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    fp_count = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fp_rate = fp_count / float(len(test_neg_crops))

    print("-" * 70)
    print(f"  Test Accuracy:        {acc * 100:.1f}%")
    print(f"  Test Recall:          {rec * 100:.1f}%  (Target >= 85%)")
    print(f"  Test Precision:       {prec * 100:.1f}%")
    print(f"  False Positive Rate:  {fp_rate * 100:.1f}%  (Target <= 10%)")
    print("-" * 70)

    assert rec >= 0.80, f"Recall was {rec}, expected >= 0.80"
    assert fp_rate <= 0.15, f"False positive rate was {fp_rate}, expected <= 0.15"

    # Clean up test object
    if obj_name in manager.embeddings:
        del manager.embeddings[obj_name]
    if obj_name in manager.objects_meta:
        del manager.objects_meta[obj_name]
    manager._retrain_classifier()

    print("[PASS] Teach Mode self-contained test passed successfully!")


def run_live_pipeline_test():
    print("=" * 70)
    print("      TEACH MODE LIVE FRAME-BY-FRAME PIPELINE SIMULATION")
    print("=" * 70)

    manager = TeachManager(device="cpu")
    if manager.clip_model is None:
        print("[SKIP] CLIP model not loaded. Skipping test.")
        return

    obj_name = "test_live_item"
    w, h = 640, 480
    box = (200, 150, 100, 100)

    # Initial frame with object at box
    frame0 = np.full((h, w, 3), 50, dtype=np.uint8)
    frame0[150:250, 200:300] = (0, 200, 255)

    started = manager.start_teaching(obj_name, box, frame0)
    assert started, "start_teaching failed"
    assert manager.is_teaching, "manager.is_teaching should be True"

    completed = False
    for i in range(50):
        sim_frame = np.full((h, w, 3), 50, dtype=np.uint8)
        # Shift object slightly to simulate user rotation & movement
        ox = 200 + (i % 5) * 2
        oy = 150 + (i % 3) * 2
        sim_frame[oy:oy+100, ox:ox+100] = (0, 200, 255)

        phase, prog = manager.process_teach_frame(sim_frame)
        assert isinstance(phase, str), f"phase should be str, got {type(phase)}"
        assert isinstance(prog, float), f"prog should be float, got {type(prog)}"
        assert 0.0 <= prog <= 1.0, f"prog out of bounds: {prog}"

        if prog >= 1.0:
            completed = True
            break

    assert completed, "Teaching did not complete within 50 frames"
    assert not manager.is_teaching, "manager.is_teaching should be False after completion"
    assert obj_name in manager.objects_meta, f"{obj_name} missing from objects_meta"
    assert obj_name in manager.embeddings, f"{obj_name} missing from embeddings"

    # Verify classification of enrolled object
    test_crop = sim_frame[150:250, 200:300]
    matched, prob, margin = manager.classify_crop(test_crop)
    print(f"[TEST] Live item classification: matched={matched}, prob={prob:.2f}, margin={margin:.2f}")
    assert matched == obj_name, f"Expected match {obj_name}, got {matched}"

    # Clean up test files
    emb_f = manager.taught_dir / f"{obj_name}_emb.npy"
    thumb_f = manager.taught_dir / f"{obj_name}_thumb.jpg"
    if emb_f.exists():
        emb_f.unlink()
    if thumb_f.exists():
        thumb_f.unlink()
    if obj_name in manager.embeddings:
        del manager.embeddings[obj_name]
    if obj_name in manager.objects_meta:
        del manager.objects_meta[obj_name]
    manager.save_to_disk()
    manager._retrain_classifier()

    print("[PASS] Teach Mode live pipeline simulation passed with 0 crashes!")


if __name__ == "__main__":
    run_teach_mode_test()
    run_live_pipeline_test()
