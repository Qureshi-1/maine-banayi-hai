import argparse
import io
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image


def bench_api(url, image_bytes, total, concurrency, quality, width):
    latencies = []
    params = {"quality": str(quality)}
    if width > 0:
        params["width"] = str(width)

    def task():
        start = time.perf_counter()
        files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
        r = requests.post(url, params=params, files=files, timeout=30)
        r.raise_for_status()
        return time.perf_counter() - start

    start_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(task) for _ in range(total)]
        for f in as_completed(futures):
            latencies.append(f.result())
    elapsed = time.perf_counter() - start_all

    return summarize("api", latencies, total, elapsed)


def bench_pillow(image_bytes, total, concurrency, quality, width):
    latencies = []

    def task():
        start = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as im:
            if width > 0:
                ratio = width / im.width
                height = max(1, int(im.height * ratio))
                im = im.resize((width, height), Image.Resampling.BILINEAR)
            out = io.BytesIO()
            im.save(out, format="JPEG", quality=quality, optimize=True)
        return time.perf_counter() - start

    start_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(task) for _ in range(total)]
        for f in as_completed(futures):
            latencies.append(f.result())
    elapsed = time.perf_counter() - start_all

    return summarize("pillow", latencies, total, elapsed)


def summarize(label, latencies, total, elapsed):
    rps = total / elapsed if elapsed > 0 else 0
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)
    mean = statistics.mean(latencies) if latencies else 0
    return {
        "label": label,
        "total": total,
        "elapsed_sec": elapsed,
        "rps": rps,
        "p50_ms": p50 * 1000,
        "p95_ms": p95 * 1000,
        "p99_ms": p99 * 1000,
        "mean_ms": mean * 1000,
    }


def percentile(values, pct):
    if not values:
        return 0
    values = sorted(values)
    k = (len(values) - 1) * (pct / 100)
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/optimize")
    parser.add_argument("--image", required=True)
    parser.add_argument("--total", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--width", type=int, default=0)
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        image_bytes = f.read()

    api = bench_api(args.url, image_bytes, args.total, args.concurrency, args.quality, args.width)
    pillow = bench_pillow(image_bytes, args.total, args.concurrency, args.quality, args.width)

    print("Benchmark Results")
    for result in (api, pillow):
        print(
            f"{result['label']}: "
            f"rps={result['rps']:.2f}, "
            f"p50={result['p50_ms']:.2f}ms, "
            f"p95={result['p95_ms']:.2f}ms, "
            f"p99={result['p99_ms']:.2f}ms, "
            f"mean={result['mean_ms']:.2f}ms, "
            f"elapsed={result['elapsed_sec']:.2f}s"
        )


if __name__ == "__main__":
    main()