
from huggingface_hub import hf_hub_download
import zipfile
import os

print("Locating PlantVillage ZIP...")

zip_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="data.zip",
    repo_type="dataset"
)

output_dir = "PlantVillage"

os.makedirs(output_dir, exist_ok=True)

print("Extracting color images...")

count = 0

with zipfile.ZipFile(zip_path, "r") as z:
    for name in z.namelist():
        # Extract only original color images
        if not name.startswith("raw/color/"):
            continue

        if name.endswith("/"):
            continue

        # Remove raw/color/ prefix
        relative_path = name[len("raw/color/"):]

        destination = os.path.join(output_dir, relative_path)
        os.makedirs(os.path.dirname(destination), exist_ok=True)

        with z.open(name) as source, open(destination, "wb") as target:
            target.write(source.read())

        count += 1

        if count % 1000 == 0:
            print(f"Extracted {count} images...")

print(f"\nExtraction complete! Total images: {count}")
print(f"Location: {os.path.abspath(output_dir)}")

