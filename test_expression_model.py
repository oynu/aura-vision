"""
test_expression_model.py
Self-contained verification test for Step 3:
Tests 60-d feature extraction, 5-expression guided calibration,
LogisticRegression training, 5x5 confusion matrix, and live prediction.
"""

import os
import sys
import numpy as np
import cv2

from expression_model import FacialExpressionRecognizer


def run_test():
    print("=" * 64)
    print("      TESTING 5-EXPRESSION GUIDED CALIBRATION (STEP 3)")
    print("=" * 64)

    expr = FacialExpressionRecognizer()
    print(f"[OK] FacialExpressionRecognizer initialized. Available: {expr.is_available}")

    # Generate synthetic face images for each expression
    dummy_faces = {}
    for emo in expr.CALIBRATION_CLASSES:
        canvas = np.full((128, 128, 3), 180, dtype=np.uint8)
        # Add simple simulated mouth/eye features
        if emo == "Happy":
            cv2.ellipse(canvas, (64, 85), (25, 15), 0, 0, 180, (40, 40, 180), 2)
        elif emo == "Sad":
            cv2.ellipse(canvas, (64, 95), (25, 15), 0, 180, 360, (40, 40, 180), 2)
        elif emo == "Angry":
            cv2.line(canvas, (40, 50), (60, 60), (40, 40, 180), 2)
            cv2.line(canvas, (88, 50), (68, 60), (40, 40, 180), 2)
        elif emo == "Surprised":
            cv2.circle(canvas, (64, 88), 16, (40, 40, 180), 2)
        dummy_faces[emo] = canvas

    # Test 60-d feature extraction
    feat = expr.extract_60d_feature(dummy_faces["Neutral"])
    print(f"[TEST] Extracted feature vector shape: {feat.shape} (Expected: (60,))")
    assert feat.shape == (60,), f"Expected shape (60,), got {feat.shape}"

    # Simulate 5-expression calibration
    expr.start_calibration(duration_per_expr=0.1)
    for stage_idx, emo_name in enumerate(expr.CALIBRATION_CLASSES):
        expr.calib_stage_idx = stage_idx
        face_img = dummy_faces[emo_name]
        for _ in range(8):
            # Add synthetic noise to feature vectors to test discrimination
            f_vec = expr.extract_60d_feature(face_img) + np.random.normal(0, 0.05, 60).astype(np.float32)
            # Inject distinct synthetic pattern per class into blendshapes
            f_vec[stage_idx * 5:(stage_idx + 1) * 5] += 0.8
            expr.calib_features_per_stage[stage_idx].append(f_vec)

    print("[TEST] Finalizing 5-class calibration...")
    expr._finalize_5class_calibration()

    assert expr.has_user_model, "User model was not trained or saved!"
    assert expr.user_model_acc >= 0.80, f"Expected accuracy >= 80%, got {expr.user_model_acc * 100:.1f}%"
    assert expr.user_model_cm.shape == (5, 5), f"Expected 5x5 confusion matrix, got {expr.user_model_cm.shape}"

    print(f"[PASS] Guided calibration verified! Accuracy: {expr.user_model_acc * 100:.1f}%")

    # Test live prediction with calibrated model
    test_face = dummy_faces["Happy"]
    top_emo, top_conf, sec_emo, sec_conf, disp_str = expr.predict(test_face, track_id=1)
    print(f"[TEST] Prediction output: {disp_str}")
    assert isinstance(top_emo, str)
    assert 0.0 <= top_conf <= 1.0

    print("\n[PASS] Step 3 Facial Expression Guided Calibration verified successfully!")


if __name__ == "__main__":
    run_test()
