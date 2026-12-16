import argparse
from pathlib import Path
import requests
import base64

def save_debug(fname, prefix):
    url = 'http://127.0.0.1:5051/api/analyze/debug'
    file_path = Path(fname)
    if not file_path.is_file():
        file_path = Path('data set') / fname
    
    with open(file_path, 'rb') as f:
        response = requests.post(url, files={'image': f}, timeout=60)
        response.raise_for_status()
        res = response.json()
        
    imgs = res['images']
    
    with open(f'{prefix}_annotated.png', 'wb') as f:
        f.write(base64.b64decode(imgs['annotated_result']))
    with open(f'{prefix}_forehead.png', 'wb') as f:
        f.write(base64.b64decode(imgs['forehead_mask']))
    print(f"Successfully saved debug images for {fname}:")
    print(f"  - {prefix}_annotated.png")
    print(f"  - {prefix}_forehead.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save forehead debug images from the running dashboard.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--prefix", default="roi_debug_forehead")
    args = parser.parse_args()
    save_debug(args.image, args.prefix)
