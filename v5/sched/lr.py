"""V5 learning-rate schedule: WSD (warmup, stable, decay), one stable trunk.  [v5prod/v5/sched/lr.py]

SOURCE: lab week2/optim.py `lr_scale` (the lead recipe 21 Nov), kept as is: linear warmup from 0 over round(warmup_frac * total) steps, flat 1.0, then linear decay over the last
round(decay_frac * total) steps ending at final_lr_frac on the last step. A pure function of the step (no schedule state in checkpoints). V4 staged_lr.py is NOT used: V5 growth is one WSD trunk;
the growth rules (X26: when to grow, what the LR does at a growth step) are added later behind `growth_events`, empty by default, which a test pins.
The multiplier scales every optimizer group's own peak rate through LRPeaks.apply.

LRPeaks (the resume-bug fix of the architecture doc section 6, REWRITTEN by KE2 from that section: the original class and its 14 tests were not found on the Mac or jobhost, so the test list in
tests/gates/test_lr_peaks.py is KE2's own, not the original 14). The bug: the peak rate lived in a custom `base_lr` key of param_groups, set with setdefault("base_lr", group["lr"]) on
the first set_lr_scale call. A restore builds a fresh optimizer (no base_lr yet) and DCP only loads keys the target already has, so base_lr was never read back, `lr` was restored
as the already-scaled live value, and the next setdefault re-anchored the 'peak' to that scaled value. LRPeaks instead holds the peaks explicitly, captured ONCE from a pristine optimizer
(or given explicitly), keeps them in its own state_dict (saved through the checkpoint's loader/extra channel, outside DCP), and apply() only ever writes lr = peak * scale.
"""
from __future__ import annotations


def lr_scale(step: int, total: int, warmup_frac: float = 0.01, decay_frac: float = 0.2, final_lr_frac: float = 0.0, growth_events=()) -> float:
    if growth_events:
        raise NotImplementedError("growth rules arrive with X26")
    if not 1 <= step <= total:
        raise ValueError(f"step {step} outside 1..{total}")
    warm, decay = round(warmup_frac * total), round(decay_frac * total)
    if warm and step <= warm:
        return step / warm
    start = total - decay
    if decay and step > start:
        return 1.0 - (1.0 - final_lr_frac) * (step - start) / decay
    return 1.0


class LRPeaks:
    """Peak learning rate per optimizer param group (by group name), captured once and never re-derived from a live lr."""

    VERSION = 1

    def __init__(self, peaks: dict):
        if not peaks:
            raise ValueError("no peaks")
        for k, v in peaks.items():
            if not isinstance(k, str) or not k or not (v > 0):
                raise ValueError(f"bad peak {k!r}: {v!r}")
        self._peaks = {k: float(v) for k, v in peaks.items()}

    @classmethod
    def from_optimizer(cls, opt) -> "LRPeaks":
        """Capture from a PRISTINE optimizer (lr = peak). Refuses an optimizer that apply() already scaled, or groups without a unique name."""
        if getattr(opt, "_v5_lr_scaled", False):
            raise ValueError("this optimizer was already scaled by apply(): a peak must not be captured from a live value")
        # Team 5 review A3-1: the flag above lives on the optimizer OBJECT, so a fresh optimizer that loaded a checkpoint (the old bug's order) passed it with the
        # scaled lr. A pristine optimizer has no state; one that stepped or loaded a checkpoint has. tests/review/test_lr_restore.py.
        inner = [o for _, o in opt.named] if hasattr(opt, "named") else [opt]
        if any(len(o.state) for o in inner):
            raise ValueError("this optimizer already has state (it stepped or loaded a checkpoint): capture the peaks from a fresh optimizer, "
                             "then restore them with LRPeaks.load_state_dict")
        peaks = {}
        for pg in opt.param_groups:
            name = pg.get("name")
            if not name or name in peaks:
                raise ValueError(f"param group needs a unique 'name', got {name!r}")
            peaks[name] = float(pg["lr"])
        return cls(peaks)

    @property
    def peaks(self) -> dict:
        return dict(self._peaks)

    def apply(self, opt, scale: float) -> None:
        if scale < 0:
            raise ValueError("scale must be >= 0")
        names = [pg.get("name") for pg in opt.param_groups]          # Team 5 review A3-2: check every group first, so a refused apply changes nothing
        for name in names:
            if name not in self._peaks:
                raise KeyError(f"param group {name!r} has no recorded peak")
        if set(names) != set(self._peaks):
            raise KeyError(f"groups without a param group: {sorted(set(self._peaks) - set(names))}")
        for pg in opt.param_groups:
            pg["lr"] = self._peaks[pg["name"]] * scale
        opt._v5_lr_scaled = True        # guard on the optimizer OBJECT (not in a param group: a custom group key is not restored by DCP and the library's scalar check flags it)

    def state_dict(self) -> dict:
        return {"version": self.VERSION, "peaks": dict(self._peaks)}

    def load_state_dict(self, sd: dict, config_peaks: dict = None) -> None:
        """Restore. If config_peaks (the peaks the current config asks for) is given and differs from the saved ones, raises: a resumed run must not silently change its peak."""
        if sd.get("version") != self.VERSION:
            raise ValueError(f"LRPeaks version {sd.get('version')} != {self.VERSION}")
        saved = {k: float(v) for k, v in sd["peaks"].items()}
        if set(saved) != set(self._peaks):
            raise ValueError(f"peak groups differ: saved {sorted(saved)} vs current {sorted(self._peaks)}")
        if config_peaks is not None:
            bad = {k: (saved[k], config_peaks.get(k)) for k in saved if config_peaks.get(k) is None or abs(config_peaks[k] - saved[k]) > 1e-12 * saved[k]}
            if bad:
                raise ValueError(f"config peaks differ from the checkpoint (saved, config): {bad}")
        self._peaks = saved


def mtp_weight(step: int, total: int, decay_frac: float = 0.2, main: float = 0.3, final: float = 0.1) -> float:
    """MTP loss weight schedule (DeepSeek-V3, arXiv 2412.19437 section 4.2): 0.3 for most of training, 0.1 for the final decay phase. The decay phase is the SAME last decay_frac of the run as the
    WSD learning-rate decay (pass the same decay_frac), so the switch happens exactly where the LR starts to fall. Pure function of the step: the trainer calls model.set_mtp_weight(mtp_weight(step, total))
    once per step; nothing to checkpoint."""
    if not 1 <= step <= total:
        raise ValueError(f"step {step} outside 1..{total}")
    start = total - round(decay_frac * total)
    return main if step <= start else final
