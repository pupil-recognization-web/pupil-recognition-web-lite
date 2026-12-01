#!/usr/bin/env python3
"""拍摄前/拍摄后的视频合格性检查。

用途：医院把录像交过来之前，先用这个工具过一遍——不合格的直接重拍，
避免采一堆不能用的数据。也可以给拍摄者当"自检器"。

用法：
    python tools/check_video.py 录像1.mp4 [录像2.mp4 ...]
    python tools/check_video.py 录像.mp4 --infer     # 额外跑分割，得到检出率（慢）

输出：每个视频一行指标 + 结论（可用 / 建议改进 / 不可用）+ 具体改进建议。
退出码：0 = 全部可用（warn 也算可用），1 = 存在不可用。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-check")

import quality  # noqa: E402


def check_one(video: Path, infer: bool) -> tuple[str, dict]:
    m = quality._pixel_metrics(video)
    if not m:
        return "fail", {"reason": "无法读取视频（编码/损坏）"}

    csv_name = None
    if infer:
        import inference
        last = None
        for item in inference.predict_video_iter(str(video), max_frames=150,
                                                 flow_fill=False, plr=True):
            last = item
        csv_name = Path(last["csv_path"]).name
        m.update(quality._csv_metrics(csv_name))

    q = quality.assess(csv_name or "", video) if csv_name else quality.assess("", video)
    return q.level, dict(m, score=q.score, reasons=q.reasons,
                         tips=quality.suggest(q))


def main() -> int:
    ap = argparse.ArgumentParser(description="视频合格性检查")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--infer", action="store_true", help="同时跑分割，检查检出率（慢）")
    args = ap.parse_args()

    print(f"{'视频':<26}{'分辨率':>10}{'fps':>5}{'饱和':>7}{'反光':>7}{'清晰':>6}{'跳变':>6}{'检出':>6}  结论")
    print("-" * 92)
    bad = 0
    for v in args.videos:
        p = Path(v)
        if not p.exists():
            print(f"{p.name:<26} 文件不存在"); bad += 1; continue
        level, m = check_one(p, args.infer)
        if level == "fail":
            bad += 1
        res = m.get("resolution") or f"{m.get('width','?')}x{m.get('height','?')}"
        det = m.get("detect_rate")
        print(f"{p.name[:24]:<26}{res:>10}{m.get('fps',0):>5.0f}"
              f"{m.get('sat_max',0)*100:>6.1f}%{m.get('spec_max',0)*100:>6.1f}%"
              f"{m.get('sharp_median',0):>6.0f}{m.get('ae_jump',0):>6.0f}"
              f"{(f'{det*100:.0f}%' if det is not None else '—'):>6}  "
              f"{'✅ 可用' if level == 'good' else ('⚠️ 建议改进' if level == 'warn' else '❌ 不可用')}")
        for r in m.get("reasons", []):
            print(f"{'':<26}  · {r}")
        for t in m.get("tips", []):
            print(f"{'':<26}  → {t}")

    print()
    if bad:
        print(f"共 {len(args.videos)} 个视频，{bad} 个不可用——请按上面的建议重拍。")
        return 1
    print(f"共 {len(args.videos)} 个视频，均可用（⚠️ 标记的建议改进后更稳）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
