import os
import json
import numpy as np
import cv2
from tqdm import tqdm
from PIL import Image

coco_json = "data/annotations/instances_default.json"
images_dir = "data/images"
masks_dir = "data/masks"
os.makedirs(masks_dir, exist_ok=True)

with open(coco_json, "r", encoding="utf-8") as f:
    coco = json.load(f)

images = {img["id"]: img for img in coco["images"]}
categories = {person["id"]: person["name"] for person in coco["categories"]}

class_mapping_path = os.path.join(masks_dir, "class_mapping.json")
with open(class_mapping_path, "w", encoding="utf-8") as f:
    json.dump(categories, f, indent=4, ensure_ascii=False)

print(f"class mapping table saved: {class_mapping_path}")

for img_id, img_info in tqdm(images.items(), desc="Generating masks"):
    h, w = img_info["height"], img_info["width"]
    mask = np.zeros((h, w), dtype=np.uint8)

    anns = [ann for ann in coco["annotations"] if ann["image_id"] == img_id]

    for ann in anns:
        person_id = ann["category_id"]
        segmentation = ann["segmentation"]

        for seg in segmentation:
            poly = np.array(seg).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [poly], color=person_id)


    mask_path = os.path.join(masks_dir, os.path.splitext(img_info["file_name"])[0] + ".png")
    Image.fromarray(mask).save(mask_path)

print(f"Generating completed. {len(images)} masks in {masks_dir}")





# import os
# import json
# import numpy as np
# import cv2
# from tqdm import tqdm
# from PIL import Image

# coco_json = "data/annotations/instances_default.json"
# images_dir = "data/images"
# masks_dir = "data/masks"


# os.makedirs(masks_dir, exist_ok=True)

# with open(coco_json, "r", encoding="utf-8") as f:
#     coco = json.load(f)

# images = {img["id"]: img for img in coco["images"]}
# categories = {person["name"]: person for person in coco["categories"]}

# class_mapping_path = os.path.join(masks_dir, "class_mapping.json")
# with open(class_mapping_path, "w", encoding="utf-8") as f:
#     json.dump(categories, f, indent=4, ensure_ascii=False)

# print(f"class mapping table saved: {class_mapping_path}")

# for img_id, img_info in tqdm(images.items(), desc="Generating masks"):
#     h, w = img_info["height"], img_info["width"]
#     mask = np.zeros((h, w), dtype=np.uint8)

#     anns = [ann for ann in coco["annotations"] if ann["image_id"] == img_id]

#     for ann in anns:
#         person_id = ann["category_id"]
#         segmentation = ann["segmentation"]

#         for seg in segmentation:
#             poly = np.array(seg).reshape(-1, 2).astype(np.int32)
#             cv2.fillPoly(mask, [poly], color=person_id)

#     mask_path = os.path.join(masks_dir, os.path.splitext(img_info["file_name"])[0] + ".png")
#     Image.fromarray(mask).save(mask_path)

# print(f"Generating completed. {len(images)} masks in {masks_dir}")




# # HOW TO USE OS
# # items = os.listdir("data")
# # print(items)


# # HOW TO USE PILLOW
# # with Image.open("data/images/0.jpg") as im:
# #     im.rotate(180).show()