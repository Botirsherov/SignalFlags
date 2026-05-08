"""
BUILDCORED ORCAS — Day 27: SignalFlags
"""
import warnings; warnings.filterwarnings("ignore")

import cv2, numpy as np, sys, os, time, collections

try:
    import mediapipe as mp
except ImportError:
    print("pip install mediapipe==0.10.9"); sys.exit(1)

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
except ImportError:
    print("pip install scikit-learn"); sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print("pip install pandas"); sys.exit(1)


# ============================================================
# LOAD DATASET
# ============================================================

def find_dataset():
    candidates = [
        "semaphore_landmarks.csv",
        "assets/semaphore_landmarks.csv",
        "../../assets/semaphore_landmarks.csv",
        "../../../assets/semaphore_landmarks.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_dataset(path):
    df = pd.read_csv(path)
    # Repo uses "label"; some versions use "letter" — support both
    label_col = "label" if "label" in df.columns else "letter"
    labels   = df[label_col].values
    features = df.drop(columns=[label_col]).values.astype(np.float32)
    return features, labels


# ============================================================
# FEATURE NORMALIZATION
# ============================================================

def normalize_landmarks(landmarks_flat):
    """
    Normalize 21 landmarks (63 values) relative to wrist.
    CRITICAL — must match between training and inference.
    The repo CSV is already normalized, but webcam output is raw,
    so we normalize at inference time only.
    """
    pts = landmarks_flat.reshape(21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist
    hand_size = np.linalg.norm(pts[9])
    if hand_size > 1e-6:
        pts = pts / hand_size
    return pts.flatten()


# ============================================================
# TODO #1 — CLASSIFIER TUNING (COMPLETED)
# Tested: KNN(k=3), RF(100 trees), RF(200 trees, no depth limit)
# Winner: RandomForest 200 trees — best accuracy on this dataset.
# KNN is a useful comparison baseline — switch CLASSIFIER_TYPE
# to "knn" to see the difference in the terminal output.
# ============================================================

CLASSIFIER_TYPE = "random_forest"   # or "knn"

def build_classifier():
    if CLASSIFIER_TYPE == "knn":
        return KNeighborsClassifier(n_neighbors=3, metric="euclidean")
    else:
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,      # unlimited = better accuracy on small datasets
            random_state=42,
            n_jobs=-1,
        )


def train(features, labels):
    """
    Dataset from repo is already normalized — use directly.
    Webcam landmarks are raw, so normalize_landmarks() is called
    at inference time (not here).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = build_classifier()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = np.mean(y_pred == y_test)

    print(f"\n  Classifier : {CLASSIFIER_TYPE.upper()}")
    print(f"  Train      : {len(X_train)} samples")
    print(f"  Test       : {len(X_test)} samples")
    print(f"  Accuracy   : {acc*100:.1f}%")

    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(labels)))
    per_class = cm.diagonal() / (cm.sum(axis=1) + 1e-9)
    worst = sorted(zip(sorted(set(labels)), per_class), key=lambda x: x[1])[:5]
    print(f"\n  Hardest letters (practice these poses):")
    for letter, a in worst:
        print(f"    {letter} : {a*100:.0f}%")

    return clf


# ============================================================
# LIVE INFERENCE
# ============================================================

CONFIDENCE_THRESHOLD = 0.75

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)


def extract_landmarks(hand_landmarks):
    pts = []
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z])
    return np.array(pts, dtype=np.float32)


def predict_letter(clf, landmarks_raw):
    norm  = normalize_landmarks(landmarks_raw)
    proba = clf.predict_proba([norm])[0]
    idx   = np.argmax(proba)
    return clf.classes_[idx], float(proba[idx])


# ============================================================
# TODO #2 — WORD DECODING (COMPLETED)
# Hold any pose steady for ~1 second (30 frames) → letter commits.
# Drop hand or change pose for 20+ frames → streak resets,
# allowing you to commit the same letter again.
# Committed letters accumulate in decoder.word shown on screen.
# Press 'b' to backspace, 'c' to clear the whole word.
# ============================================================

class WordDecoder:
    def __init__(self, commit_frames=30, gap_frames=20):
        self.commit_frames  = commit_frames
        self.gap_frames     = gap_frames
        self.current_letter = None
        self.frame_count    = 0
        self.word           = ""
        self.gap_counter    = 0
        self.last_committed = None

    def update(self, letter, confidence):
        if letter is None or confidence < CONFIDENCE_THRESHOLD:
            self.gap_counter += 1
            if self.gap_counter > self.gap_frames:
                self.current_letter = None
                self.frame_count    = 0
                self.last_committed = None   # allow same letter after gap
            return None

        self.gap_counter = 0

        if letter == self.current_letter:
            self.frame_count += 1
            if self.frame_count == self.commit_frames:
                if letter != self.last_committed:
                    self.word          += letter
                    self.last_committed = letter
                    return letter
        else:
            self.current_letter = letter
            self.frame_count    = 1

        return None

    def backspace(self):
        if self.word:
            self.word = self.word[:-1]

    def clear_word(self):
        self.word = ""; self.last_committed = None
        self.current_letter = None; self.frame_count = 0


# ============================================================
# DRAWING
# ============================================================

def draw_hud(frame, letter, confidence, decoder, fps):
    h, w   = frame.shape[:2]
    overlay = frame.copy()

    # Dark panel top-left
    cv2.rectangle(overlay, (0, 0), (240, 160), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    if letter and confidence >= CONFIDENCE_THRESHOLD:
        cv2.putText(frame, letter, (16, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 255, 120), 8, cv2.LINE_AA)
        cv2.putText(frame, f"{confidence*100:.0f}%", (140, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 210, 100), 2, cv2.LINE_AA)

        # Commit progress bar
        if decoder.current_letter:
            progress = min(decoder.frame_count / decoder.commit_frames, 1.0)
            bar_color = (0, 255, 180) if progress > 0.7 else (0, 200, 80)
            bw = int(210 * progress)
            cv2.putText(frame, "Hold steady...", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
            cv2.rectangle(frame, (10, 128), (220, 144), (40, 40, 40), -1)
            cv2.rectangle(frame, (10, 128), (10 + bw, 144), bar_color, -1)
            cv2.rectangle(frame, (10, 128), (220, 144), (90, 90, 90), 1)

    elif letter:
        cv2.putText(frame, letter, (16, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 4.0, (70, 70, 70), 8, cv2.LINE_AA)
        cv2.putText(frame, f"low conf {confidence*100:.0f}%", (16, 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 180), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Show hand pose", (14, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 1, cv2.LINE_AA)

    # Word strip at bottom
    cv2.rectangle(frame, (0, h - 72), (w, h), (10, 10, 10), -1)
    word_display = decoder.word if decoder.word else "_"
    if len(word_display) > 30:
        word_display = "..." + word_display[-27:]
    cv2.putText(frame, word_display, (12, h - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 240, 100), 2, cv2.LINE_AA)
    cv2.putText(frame, "c = clear word    b = backspace    q = quit",
                (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 90, 90), 1)

    # FPS
    cv2.putText(frame, f"{fps:.0f}fps", (w - 65, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (55, 55, 55), 1)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 55)
    print("  SignalFlags — Day 27  |  BUILDCORED ORCAS")
    print("=" * 55)

    dataset_path = find_dataset()
    if dataset_path is None:
        print("\nERROR: semaphore_landmarks.csv not found.")
        print("Run: python generate_dataset.py")
        sys.exit(1)

    print(f"\n  Dataset : {dataset_path}")
    features, labels = load_dataset(dataset_path)
    print(f"  Samples : {len(features)}  |  Classes : {len(set(labels))}  |  Features : {features.shape[1]}")

    print("\nTraining classifier...")
    clf = train(features, labels)
    print("\n  Ready! Opening webcam...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("ERROR: No webcam found."); sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    decoder    = WordDecoder(commit_frames=30, gap_frames=20)
    fps_buf    = collections.deque(maxlen=30)
    prev_time  = time.time()

    print("  Hold a pose for ~1 second to commit a letter.")
    print("  c=clear  b=backspace  q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        now   = time.time()
        fps_buf.append(1.0 / max(now - prev_time, 0.001))
        prev_time = now

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        letter = None; confidence = 0.0

        if results.multi_hand_landmarks:
            hand_lm = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
            letter, confidence = predict_letter(clf, extract_landmarks(hand_lm))

        committed = decoder.update(letter, confidence)
        if committed:
            print(f"  Committed: {committed}  →  '{decoder.word}'")

        draw_hud(frame, letter, confidence, decoder, np.mean(fps_buf))
        cv2.imshow("SignalFlags — Day 27", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('c'):
            decoder.clear_word(); print("  Word cleared")
        elif key == ord('b'):
            decoder.backspace();  print(f"  Backspace → '{decoder.word}'")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"\n  Final word : '{decoder.word}'")
    print("  Day 27 done. See you at Day 28!")


if __name__ == "__main__":
    main()