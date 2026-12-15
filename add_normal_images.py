"""
Copy a well-spread sample of "normal" images (e.g. Wildtrack) into your
fall dataset, shrunk to small JPGs so the zip stays small.

Usage:
    python add_normal_images.py SOURCE_FOLDER DEST_FOLDER HOW_MANY

Example (Wildtrack -> your dataset, 300 images spread over all cameras):
    python add_normal_images.py ~/Downloads/Wildtrack/Image_subsets laying_dataset/normal 300

It picks images evenly from every subfolder (C1, C2, ... C7), skipping
neighbouring frames that look almost identical, resizes them to 960 px wide
and saves them as JPG.

Needs only:  pip install opencv-python
"""
import os
import sys

import cv2

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
MAX_WIDTH = 960


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    src, dest, total = os.path.expanduser(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    os.makedirs(dest, exist_ok=True)

    # group images by the folder they're in (one group per camera)
    groups = {}
    for root, _, files in os.walk(src):
        imgs = sorted(f for f in files if f.lower().endswith(IMG_EXT))
        if imgs:
            groups[root] = [os.path.join(root, f) for f in imgs]
    if not groups:
        print("No images found in", src)
        sys.exit(1)

    per_group = max(1, total // len(groups))
    saved = 0
    for folder, imgs in sorted(groups.items()):
        step = max(1, len(imgs) // per_group)
        chosen = imgs[::step][:per_group]          # evenly spread -> less near-duplicates
        tag = os.path.basename(folder)
        for p in chosen:
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            if w > MAX_WIDTH:
                img = cv2.resize(img, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
            name = f"normal_{tag}_{os.path.splitext(os.path.basename(p))[0]}.jpg"
            cv2.imwrite(os.path.join(dest, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
        print(f"{folder}: {len(chosen)} of {len(imgs)} images")
    print(f"Done: {saved} images saved to {dest}")


if __name__ == "__main__":
    main()
