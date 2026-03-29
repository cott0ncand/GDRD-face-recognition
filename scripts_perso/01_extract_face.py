import cv2
import os
import face_alignment


def extract_face(img_path, output_path, fa):
    """
    Extraire le visage depuis une image
    """
    img = cv2.imread(img_path)

    if img is None:
        print(f"❌ Impossible de lire l'image: {img_path}")
        return False

    # Convertir en RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Détecter les landmarks
    preds = fa.get_landmarks(img_rgb)

    if preds is None:
        print(f"⚠️ Aucun visage détecté dans: {os.path.basename(img_path)}")
        return False

    landmarks = preds[0]

    # limites du visage
    min_x = int(min(landmarks[:, 0]))
    max_x = int(max(landmarks[:, 0]))
    min_y = int(min(landmarks[:, 1]))
    max_y = int(max(landmarks[:, 1]))

    width = max_x - min_x
    height = max_y - min_y

    margin_x = int(width * 0.2)
    margin_y = int(height * 0.2)

    min_x = max(0, min_x - margin_x)
    max_x = min(img.shape[1], max_x + margin_x)

    min_y = max(0, min_y - margin_y)
    max_y = min(img.shape[0], max_y + margin_y)

    face = img_rgb[min_y:max_y, min_x:max_x]

    face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)

    cv2.imwrite(output_path, face_bgr)

    return True


def main():

    input_folder = "C:/Users/Lenovo/OneDrive/Bureau/PGDIFF/PGDiff/testdata_externe/lfw-deepfunneled-V1"
    output_folder = "testdata_externe/lfw_just_face"

    os.makedirs(output_folder, exist_ok=True)

    print("🔍 Début de l'extraction des visages...")
    print(f"📁 Source: {input_folder}")
    print(f"📁 Destination: {output_folder}")
    print("-" * 50)

    if not os.path.exists(input_folder):
        print("❌ Le dossier source n'existe pas")
        return

    print("🧠 Chargement du modèle FaceAlignment (CPU)...")

    # التعديل المهم هنا
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        flip_input=False,
        device='cpu'
    )

    success = 0
    failed = 0
    total = 0

    # parcourir les dossiers
    for person in os.listdir(input_folder):

        person_path = os.path.join(input_folder, person)

        if not os.path.isdir(person_path):
            continue

        for img_file in os.listdir(person_path):

            if not img_file.lower().endswith(".jpg"):
                continue

            total += 1

            input_path = os.path.join(person_path, img_file)

            # éviter conflit de noms
            output_name = f"{person}_{img_file}"
            output_path = os.path.join(output_folder, output_name)

            if extract_face(input_path, output_path, fa):
                success += 1
            else:
                failed += 1

            if total % 100 == 0:
                print(f"📊 {total} images traitées...")

    print("\n" + "=" * 50)
    print("✅ RÉSULTATS")
    print(f"Images traitées : {total}")
    print(f"Visages extraits : {success}")
    print(f"Images sans visage : {failed}")
    print(f"📁 Résultat dans : {output_folder}")


if __name__ == "__main__":
    main()