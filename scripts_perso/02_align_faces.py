import cv2
import numpy as np
import os
import face_alignment


def align_face(img_path, output_path, fa, target_size=512):

    img = cv2.imread(img_path)

    if img is None:
        return False

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    preds = fa.get_landmarks(img_rgb)

    if preds is None:
        return False

    lm = preds[0]

    # yeux
    left_eye = np.mean(lm[36:42], axis=0)
    right_eye = np.mean(lm[42:48], axis=0)

    # bouche
    mouth_left = lm[48]
    mouth_right = lm[54]

    # centres
    eye_center = (left_eye + right_eye) / 2
    mouth_center = (mouth_left + mouth_right) / 2

    # centre du visage
    face_center = (eye_center + mouth_center) / 2

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]

    angle = np.degrees(np.arctan2(dy, dx))

    # matrice rotation
    M = cv2.getRotationMatrix2D(tuple(face_center), angle, 1.0)

    aligned = cv2.warpAffine(
        img,
        M,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_CUBIC
    )

    size = min(img.shape[0], img.shape[1])

    x = int(face_center[0] - size / 2)
    y = int(face_center[1] - size / 2)

    x = max(0, x)
    y = max(0, y)

    crop = aligned[y:y + size, x:x + size]

    if crop.size == 0:
        return False

    crop = cv2.resize(crop, (target_size, target_size))

    cv2.imwrite(output_path, crop)

    return True


def main():

    input_folder = "testdata_externe/lfw_just_face"
    output_folder = "testdata_externe/lfw_aligned"

    os.makedirs(output_folder, exist_ok=True)

    print("🔍 Alignement des visages")
    print("📁 Source :", input_folder)
    print("📁 Destination :", output_folder)
    print("-" * 40)

    print("🧠 Chargement du modèle FaceAlignment...")

    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        flip_input=False,
        device="cpu"
    )

    success = 0
    failed = 0

    for root, dirs, files in os.walk(input_folder):

        for file in files:

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                input_path = os.path.join(root, file)
                output_path = os.path.join(output_folder, file)

                if align_face(input_path, output_path, fa):

                    success += 1
                    print("✅", file)

                else:

                    failed += 1
                    print("❌", file)

    print("\n==============================")
    print("Images alignées :", success)
    print("Échecs :", failed)
    print("Résultats :", output_folder)


if __name__ == "__main__":
    main()