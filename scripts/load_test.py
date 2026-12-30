"""Load test the scoring API in-process with httpx ASGI transport."""
import asyncio, json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("ONLINE_STORE", "memory")
import httpx
from fraud.api import app

async def main(n=600, concurrency=20):
    payload = {"transaction_id": "t1", "user_id": "user_0001",
               "timestamp": "2026-03-01T03:00:00", "amount": 999.0,
               "merchant_category": "crypto"}
    lat, sem = [], asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        await c.post("/score", json=payload)
        async def one(i):
            async with sem:
                p = dict(payload, transaction_id=f"t{i}", user_id=f"user_{i%500:04d}")
                t0 = time.perf_counter()
                r = await c.post("/score", json=p)
                lat.append((time.perf_counter() - t0) * 1000)
                assert r.status_code == 200, r.text
        t0 = time.perf_counter()
        await asyncio.gather(*[one(i) for i in range(n)])
        dt = time.perf_counter() - t0
    lat.sort()
    out = {"requests": n, "concurrency": concurrency, "seconds": round(dt, 3),
           "requests_per_second": round(n / dt, 1),
           "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 2),
           "median_ms": round(statistics.median(lat), 2),
           "setup": "in-process ASGI, local CPU, in-memory online store, no network"}
    print(json.dumps(out, indent=2))
    with open("artifacts/load_test.json", "w") as f:
        json.dump(out, f, indent=2)
    return out

if __name__ == "__main__":
    asyncio.run(main())
