import os
import glob
import cv2
import numpy as np
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- Performance Utilities ---

def fast_shannon_entropy(img):
    hist = np.bincount(img.ravel(), minlength=256)
    p = hist[hist > 0] / img.size
    return -np.sum(p * np.log2(p))

def fast_stats(img):
    flat = img.ravel().astype(np.float32)
    mean = np.mean(flat)
    std = np.std(flat)
    if std == 0:
        return mean, 0.0, 0.0, 0.0
    diff = flat - mean
    s3 = std**3
    s4 = std**4
    skew_val = np.mean(diff**3) / s3
    kurt_val = np.mean(diff**4) / s4
    return mean, std, skew_val, kurt_val

# --- Chaotic Map Generators & Encryption ---

_cache = {
    "Arnold": {},
    "Logistic": {"seq": np.array([], dtype=np.uint8), "last_x": 0.5},
    "Lorenz": {"seq": np.array([], dtype=np.uint8), "last_state": (0.1, 0.1, 0.1)},
    "Chebyshev": {"seq": np.array([], dtype=np.uint8), "last_x": 0.7},
    "Henon": {"seq": np.array([], dtype=np.uint8), "last_state": (0.1, 0.1)},
    "Gauss": {"seq": np.array([], dtype=np.uint8), "last_x": 0.5}
}

def arnold_encrypt(img, iterations=1):
    h, w = img.shape
    if h != w:
        min_dim = min(h, w)
        img = img[:min_dim, :min_dim]
    n = img.shape[0]
    if (n, iterations) not in _cache["Arnold"]:
        x, y = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        for _ in range(iterations):
            x, y = (x + y) % n, (x + 2*y) % n
        _cache["Arnold"][(n, iterations)] = (x, y)
    mapping_x, mapping_y = _cache["Arnold"][(n, iterations)]
    return img[mapping_x, mapping_y]

def _extend_seq(name, n, func):
    c = _cache[name]
    curr_len = len(c["seq"])
    if curr_len < n:
        needed = n - curr_len
        new_vals, last_state = func(needed, c.get("last_state") or c.get("last_x"))
        c["seq"] = np.concatenate([c["seq"], new_vals])
        if "last_state" in c: c["last_state"] = last_state
        else: c["last_x"] = last_state
    return c["seq"][:n]

def _gen_logistic(n, x, r=3.99):
    seq = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        x = r * x * (1 - x)
        seq[i] = int(x * 255)
    return seq, x

def _gen_chebyshev(n, x, degree=3):
    seq = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        x = 4 * x**3 - 3 * x
        seq[i] = int(((x + 1) / 2) * 255)
    return seq, x

def _gen_henon(n, state, a=1.4, b=0.3):
    x, y = state
    seq = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        x_new = 1 - a * x * x + y
        y = b * x
        x = x_new
        val = int(((x + 1.5) / 3.0) * 255)
        seq[i] = max(0, min(255, val))
    return seq, (x, y)

def _gen_lorenz(n, state, sigma=10.0, rho=28.0, beta=8/3, dt=0.01):
    x, y, z = state
    seq = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        dx = sigma * (y - x); dy = x * (rho - z) - y; dz = x * y - beta * z
        x += dx * dt; y += dy * dt; z += dz * dt
        val = int(((x + 20) / 40) * 255)
        seq[i] = max(0, min(255, val))
    return seq, (x, y, z)

def _gen_gauss(n, x):
    seq = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        x = (1.0 / x) % 1.0 if x != 0 else 0.5
        seq[i] = int(x * 255)
    return seq, x

def encrypt_with_map(name, img, gen_func):
    key = _extend_seq(name, img.size, gen_func)
    return np.bitwise_xor(img.flatten(), key).reshape(img.shape)

# --- Scoring ---

def compute_score(features):
    entropy, _, std, skew_val, _ = features
    return entropy + 0.5 * std - 0.2 * abs(skew_val)

# --- Main Processing Logic ---

def process_image(path):
    try:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        if img.shape[0] != img.shape[1]:
            min_dim = min(img.shape)
            img = img[:min_dim, :min_dim]

        results = {}
        arnold_img = arnold_encrypt(img)
        arn_features = (fast_shannon_entropy(arnold_img), *fast_stats(arnold_img))
        results["Arnold"] = (arn_features, compute_score(arn_features))

        maps = [
            ("Logistic", _gen_logistic), ("Lorenz", _gen_lorenz),
            ("Chebyshev", _gen_chebyshev), ("Henon", _gen_henon), ("Gauss", _gen_gauss)
        ]

        for name, gen_func in maps:
            enc_img = encrypt_with_map(name, img, gen_func)
            enc_features = (fast_shannon_entropy(enc_img), *fast_stats(enc_img))
            results[name] = (enc_features, compute_score(enc_features))

        best_name = max(results, key=lambda k: results[k][1])
        best_features, best_score = results[best_name]
        
        return [os.path.basename(path), *best_features, best_name, best_score]
    except Exception as e:
        print(f"Error processing {path}: {e}")
        return None

def main():
    csv_path = "dataset.csv"
    existing_images = set()
    if os.path.exists(csv_path):
        with open(csv_path, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if row: existing_images.add(row[0])

    image_dirs = ["uploads"]
    image_paths = []
    for d in image_dirs:
        if not os.path.exists(d): os.makedirs(d, exist_ok=True)
        for ext in ('**/*.png', '**/*.jpg', '**/*.jpeg', '**/*.bmp', '**/*.JPG', '**/*.pgm', '**/*.ppm'):
            image_paths.extend(glob.glob(os.path.join(d, ext), recursive=True))
    
    # Filter for new images only
    newly_added = [p for p in image_paths if os.path.basename(p) not in existing_images]
    
    print(f"Found {len(newly_added)} new images in 'uploads'.")
    if not newly_added:
        print("No new images to process.")
        return

    print("Logic: Only adding images where best map is Chebyshev or Logistic.")

    with open(csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        count = 0
        added_count = 0
        cpus = 4
        with ProcessPoolExecutor(max_workers=cpus) as executor:
            future_to_path = {executor.submit(process_image, p): p for p in newly_added}
            for future in as_completed(future_to_path):
                res = future.result()
                count += 1
                if res:
                    # Filter for Chebyshev and Logistic
                    if res[6] in ["Chebyshev", "Logistic"]:
                        writer.writerow(res)
                        added_count += 1
                        print(f"[{count}/{len(newly_added)}] ADDED: {res[0]} (Map: {res[6]})")
                    else:
                        print(f"[{count}/{len(newly_added)}] SKIPPED: {res[0]} (Map: {res[6]})")
                
                if count % 10 == 0:
                    f.flush()

    print(f"\nProcessing complete. Added {added_count} images to {csv_path}.")

if __name__ == '__main__':
    main()
