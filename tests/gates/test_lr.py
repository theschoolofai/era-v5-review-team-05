import os, sys; sys.path.insert(0, os.path.expandvars("$V5_ROOT")); sys.path.insert(0, os.path.expandvars("$V5_ROOT/tests/ref"))
from v5.sched.lr import lr_scale; import lab_optim
o = dict(schedule="wsd", warmup_frac=0.01, decay_frac=0.2, final_lr_frac=0.05); T = 1000
d = max(abs(lr_scale(s, T, 0.01, 0.2, 0.05) - lab_optim.lr_scale(s, T, o)) for s in range(1, T + 1))
ok = d == 0.0 and abs(lr_scale(T, T, 0.01, 0.2, 0.05) - 0.05) < 1e-12 and lr_scale(10, T, 0.01, 0.2, 0.05) == 1.0 and lr_scale(5, T, 0.01, 0.2, 0.05) == 0.5 and lr_scale(500, T) == 1.0
from v5.sched.lr import mtp_weight
m_ok = mtp_weight(1, 1000) == 0.3 and mtp_weight(800, 1000) == 0.3 and mtp_weight(801, 1000) == 0.1 and mtp_weight(1000, 1000) == 0.1 and all((mtp_weight(s, 1000) == 0.1) == (lab_optim.lr_scale(s, 1000, dict(o, warmup_frac=0.01, decay_frac=0.2)) < 1.0 and s > 800) for s in range(1, 1001))
ok = ok and m_ok
print({"max_diff_vs_lab": d, "mtp_schedule_ok": m_ok}); print("LR_GATE_PASS" if ok else "LR_GATE_FAIL")
