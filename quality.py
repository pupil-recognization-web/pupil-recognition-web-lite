"""成像质量评估：决定这次测量能不能用来判读对光反射。

为什么需要它：在过曝/反光/曝光跳变的画面上，算法会算出"收缩 0%"，从而把
"灵敏"误判成"未引出"——临床上这是漏诊。所以这里先把画面质量量化，
质量不足时**拒绝给出反射结论**，改报"无法评估（图像质量不足）"。

三个来源：
  1. 像素级：饱和率、反光面积、亮度跳变（相机自动曝光）
  2. 分割级：瞳孔检出率
  3. 标定级：有毫米标定的帧占比（PLR 依赖它）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---- 阈值（可在 config 里覆盖）----
SAT_MAX_FAIL = 0.10      # 单帧饱和像素 >10% → 不可用
SAT_MAX_WARN = 0.03
SAT_MEAN_FAIL = 0.02     # 全片平均饱和 >2% → 不可用
AE_JUMP_WARN = 20.0      # 相邻帧平均亮度跳变（0–255）
AE_JUMP_FAIL = 40.0
DETECT_FAIL = 0.50       # 瞳孔检出率 <60% → 不可用
DETECT_WARN = 0.85
MM_FAIL = 0.15           # 有毫米标定的帧占比 <30% → 不可用
MM_WARN = 0.60
SPEC_WARN = 0.015        # 中央区域（瞳孔所在）近饱和像素占比：角膜反光
SPEC_FAIL = 0.06
SHARP_FAIL = 15.0        # Laplacian 方差中位数：越低越模糊
SHARP_WARN = 60.0


@dataclass
class Quality:
    level: str                       # good / warn / fail
    score: float                     # 0–100，越高越好
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.level != "fail"

    @property
    def label(self) -> str:
        return {"good": "良好", "warn": "一般", "fail": "不足"}[self.level]


def _pixel_metrics(video_path) -> dict:
    """逐帧亮度与饱和占比；同时找最大亮度跳变（自动曝光跳变的特征）。"""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    sat, bright, spec, sharp = [], [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sat.append(float((g >= 250).mean()))
        bright.append(float(g.mean()))
        hh, ww = g.shape
        centre = g[int(hh * 0.3):int(hh * 0.7), int(ww * 0.35):int(ww * 0.65)]
        spec.append(float((centre >= 250).mean()))          # 角膜反光
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))  # 清晰度
    cap.release()

    if not sat:
        return {}
    s = np.array(sat)
    b = np.array(bright)
    jump_mag, jump_t = 0.0, None
    if len(b) > 1:
        diff = np.abs(np.diff(b))
        i = int(np.argmax(diff))
        jump_mag, jump_t = float(diff[i]), round(float(i / fps), 2)
    return dict(fps=round(fps, 1), frames=len(sat), width=w, height=h,
                sat_mean=float(s.mean()), sat_max=float(s.max()),
                bright_mean=float(b.mean()), bright_std=float(b.std()),
                ae_jump=jump_mag, ae_jump_at=jump_t,
                spec_max=float(np.max(spec)) if spec else 0.0,
                sharp_median=float(np.median(sharp)) if sharp else 0.0)


def _csv_metrics(csv_name: str) -> dict:
    """分割与标定质量：检出率、有 pupil_mm 的帧占比。"""
    try:
        import analysis_backend as ab
        rows = ab._read_rows(csv_name) or []
    except Exception:  # noqa: BLE001
        return {}
    if not rows:
        return {}
    n = len(rows)
    det = sum(1 for r in rows if r.get("detected") == 1)
    mm = sum(1 for r in rows if r.get("pupil_mm") not in (None, "", "nan"))
    return dict(csv_frames=n, detect_rate=det / n, mm_ratio=mm / n)


def assess(csv_name: str, video_path=None) -> Quality:
    """综合评估一次测量能否用于 PLR 判读。"""
    m = _csv_metrics(csv_name)
    if video_path and Path(video_path).exists():
        m.update(_pixel_metrics(video_path))

    reasons, score = [], 100.0
    level = "good"

    def worse(lv):
        nonlocal level
        order = {"good": 0, "warn": 1, "fail": 2}
        if order[lv] > order[level]:
            level = lv

    det = m.get("detect_rate")
    if det is not None:
        if det < DETECT_FAIL:
            reasons.append(f"瞳孔检出率仅 {det * 100:.0f}%（<{DETECT_FAIL * 100:.0f}%），"
                           "画面过暗/过曝或遮挡严重")
            worse("fail"); score -= 40
        elif det < DETECT_WARN:
            reasons.append(f"瞳孔检出率 {det * 100:.0f}%，部分帧未能识别")
            worse("warn"); score -= 12

    mm = m.get("mm_ratio")
    if mm is not None:
        if mm < MM_FAIL:
            reasons.append(f"可用毫米标定的帧仅 {mm * 100:.0f}%（<{MM_FAIL * 100:.0f}%），"
                           "虹膜检出不足，直径换算不可靠")
            worse("fail"); score -= 35
        elif mm < MM_WARN:
            reasons.append(f"毫米标定帧占比 {mm * 100:.0f}%，建议改善虹膜可见度")
            worse("warn"); score -= 10

    sat_max = m.get("sat_max")
    if sat_max is not None:
        if sat_max > SAT_MAX_FAIL:
            reasons.append(f"最亮帧有 {sat_max * 100:.0f}% 像素饱和（过曝），瞳孔边界丢失")
            worse("fail"); score -= 30
        elif sat_max > SAT_MAX_WARN:
            reasons.append(f"存在局部过曝（最高 {sat_max * 100:.0f}% 饱和像素）")
            worse("warn"); score -= 8

    spec = m.get("spec_max")
    if spec is not None:
        if spec > SPEC_FAIL:
            reasons.append(f"瞳孔区角膜反光覆盖 {spec * 100:.1f}%，边界被反光切断")
            worse("warn"); score -= 18
        elif spec > SPEC_WARN:
            reasons.append(f"瞳孔区存在明显反光（{spec * 100:.1f}%）")
            worse("warn"); score -= 8

    sharp = m.get("sharp_median")
    if sharp is not None:
        if sharp < SHARP_FAIL:
            reasons.append(f"画面清晰度过低（{sharp:.0f}），疑似失焦/运动模糊")
            worse("fail"); score -= 30
        elif sharp < SHARP_WARN:
            reasons.append(f"清晰度偏低（{sharp:.0f}），边界提取可能不稳")
            worse("warn"); score -= 10

    jump = m.get("ae_jump")
    if jump is not None:
        if jump > AE_JUMP_FAIL:
            reasons.append(f"{m.get('ae_jump_at')} s 处亮度跳变 {jump:.0f}/255（自动曝光调整），"
                           "易被误判为收缩")
            worse("fail"); score -= 25
        elif jump > AE_JUMP_WARN:
            reasons.append(f"{m.get('ae_jump_at')} s 处亮度跳变 {jump:.0f}/255，建议锁定曝光")
            worse("warn"); score -= 8

    score = max(0.0, min(100.0, score))
    if level == "good" and not reasons:
        reasons.append("画面质量良好，可用于 PLR 判读")
    return Quality(level=level, score=round(score, 1), reasons=reasons, metrics=m)


def suggest(q: Quality) -> list:
    """根据质量问题给出可执行的拍摄建议（给医生/技师看）。"""
    tips = []
    m = q.metrics
    if m.get("sat_max", 0) > SAT_MAX_WARN:
        tips.append("画面过曝：拉远一点或调低手电亮度，避免光斑直射瞳孔")
    if m.get("ae_jump", 0) > AE_JUMP_WARN:
        tips.append("出现自动曝光跳变：在相机里锁定曝光/白平衡后重拍")
    if m.get("mm_ratio", 1) < MM_WARN:
        tips.append("虹膜看不清：让眼睛睁大、正对镜头，避免眼睑遮挡虹膜")
    if m.get("spec_max", 0) > SPEC_WARN:
        tips.append("瞳孔上有反光斑：调整光源角度（侧上方 30–45°），避免正对镜面反射")
    if m.get("sharp_median", 999) < SHARP_WARN:
        tips.append("画面偏模糊：固定手机、缩短曝光时间或增加环境光后重拍")
    if m.get("detect_rate", 1) < DETECT_WARN:
        tips.append("瞳孔识别不稳定：固定手机、保持 20–30 cm 距离、避免抖动")
    if m.get("fps", 30) < 15:
        tips.append(f"帧率仅 {m.get('fps')} fps，潜伏期分辨率不足，建议 ≥30 fps")
    return tips
