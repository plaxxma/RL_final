"""Summarize palm-flip / regrasp diagnostics from analyze_play npz."""
import numpy as np
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "logs/analysis/play_seq2_ep5000_flip.npz"
d = np.load(path)
T, N = d["obj_pos_err"].shape

# Use frame index (env-synchronous in play, ET disabled) -> average over envs per frame.
def fmean(k):
    return d[k].mean(axis=1)  # (T,)

frames = np.arange(T)
obj_pos = fmean("obj_pos_err")
obj_rot = fmean("obj_rot_err_deg")
obj_h = fmean("obj_height")
obj_h_ref = fmean("obj_height_ref")
hand_err = fmean("hand_kpt_err")
palm_n = fmean("palm_normal_deg")
palm_f = fmean("palm_forward_deg")
contact_force = d["contact_force"].mean(axis=1)  # (T,5)
contact_ref = d["contact_ref"].mean(axis=1)      # (T,5)
per_kpt = d["per_kpt_err"].mean(axis=1)           # (T,21)

# Identify lift window via ref height above its frame-0 baseline.
base = obj_h_ref[0]
lifted = obj_h_ref > base + 0.03
lift_frames = np.where(lifted)[0]
print(f"=== {path}  T={T} N={N} ===")
if len(lift_frames):
    print(f"ref-lift window: f{lift_frames[0]}..f{lift_frames[-1]}  (max ref lift {obj_h_ref.max()-base:.3f} m)")

# Bucketed phase report (deciles of timeline)
nb = 10
edges = np.linspace(0, T, nb + 1).astype(int)
print("\nphase | frames      | objPos | objRotDeg | handErr | palmN_deg | palmF_deg | obj_h gap")
for i in range(nb):
    a, b = edges[i], edges[i + 1]
    sl = slice(a, b)
    gap = (obj_h_ref[sl] - obj_h[sl]).mean()
    print(f"  {i:>2}  | f{a:>3}-{b:>3}   | {obj_pos[sl].mean():.3f}  | {obj_rot[sl].mean():7.1f}   | "
          f"{hand_err[sl].mean():.3f}   | {palm_n[sl].mean():7.1f}   | {palm_f[sl].mean():7.1f}   | {gap:+.3f}")

# Flip statistics: fraction of frames/envs with palm-normal angle > 90 deg (i.e. inverted)
flip_mask = d["palm_normal_deg"] > 90.0  # (T,N)
print(f"\npalm-normal > 90deg (flipped) fraction overall: {flip_mask.mean()*100:.1f}%")
# Per-phase flip fraction
print("per-phase flipped %:")
for i in range(nb):
    a, b = edges[i], edges[i + 1]
    print(f"  f{a:>3}-{b:>3}: {flip_mask[a:b].mean()*100:5.1f}%")

# Per-keypoint mean error overall and in last 30% (placement phase)
last = slice(int(T * 0.7), T)
print("\nper-keypoint err (m)  [0=wrist,1-4 thumb,5-8 index,9-12 mid,13-16 ring,17-20 pinky]")
print("  overall:", np.array2string(per_kpt.mean(axis=0), precision=3, floatmode="fixed"))
print("  last30%:", np.array2string(per_kpt[last].mean(axis=0), precision=3, floatmode="fixed"))

# Contact: ref vs actual active fingers in lift window
if len(lift_frames):
    lw = slice(lift_frames[0], lift_frames[-1] + 1)
    print("\nlift-window mean contact force per finger:", np.array2string(contact_force[lw].mean(axis=0), precision=3, floatmode="fixed"))
    print("lift-window mean contact ref   per finger:", np.array2string(contact_ref[lw].mean(axis=0), precision=3, floatmode="fixed"))

# Object placement quality at the very end (last 5% frames)
end = slice(int(T * 0.95), T)
print(f"\nfinal (last5%) obj_pos_err={obj_pos[end].mean():.3f} m  obj_rot_err={obj_rot[end].mean():.1f} deg  obj_h_gap={ (obj_h_ref[end]-obj_h[end]).mean():+.3f} m")

extra_keys = [
    "rel_anchor_err",
    "rel_palm_err",
    "rel_tip_err",
    "contact_loc_quality",
    "contact_precision",
    "contact_recall",
    "palm_normal_obj_deg",
    "flip_hinge",
    "flip_gate",
]
if all(k in d for k in extra_keys):
    has_palm_frame = "palm_forward_obj_deg" in d and "palm_normal_quality" in d
    has_rel_hand = "rel_hand_obj_quality" in d and "rel_hand_obj_mse" in d
    has_role = "active_tip_role_quality" in d and "nonref_contact_frac" in d
    print("\nobject-frame/contact diagnostics:")
    if has_palm_frame:
        print("phase | relAnchor | palmNq | palmFq | palmN_obj | palmF_obj | relPalm | relTip | contactLoc | precision | recall | nonRef | phaseW")
    elif has_rel_hand and has_role:
        print("phase | relAnchor | relHandQ | activeTip | activeTouch | nonRef | relPalm | relTip | contactLoc | precision | recall | palmN_obj | flipH | flipGate")
    elif has_rel_hand:
        print("phase | relAnchor | relHandQ | relHandMSE | relPalm | relTip | contactLoc | precision | recall | palmN_obj | flipH | flipGate")
    else:
        print("phase | relAnchor | relPalm | relTip | contactLoc | precision | recall | palmN_obj | flipH | flipGate")
    for i in range(nb):
        a, b = edges[i], edges[i + 1]
        sl = slice(a, b)
        if has_palm_frame:
            nonref = d["nonref_contact_frac"][sl].mean() if "nonref_contact_frac" in d else 0.0
            phase_w = d["palm_reward_phase_weight"][sl].mean() if "palm_reward_phase_weight" in d else 1.0
            print(
                f"  {i:>2}  | {d['rel_anchor_err'][sl].mean():.3f}     | "
                f"{d['palm_normal_quality'][sl].mean():.3f}  | "
                f"{d['palm_forward_quality'][sl].mean():.3f}  | "
                f"{d['palm_normal_obj_deg'][sl].mean():6.1f}   | "
                f"{d['palm_forward_obj_deg'][sl].mean():6.1f}   | "
                f"{d['rel_palm_err'][sl].mean():.3f}   | {d['rel_tip_err'][sl].mean():.3f} | "
                f"{d['contact_loc_quality'][sl].mean():.3f}      | "
                f"{d['contact_precision'][sl].mean():.3f}     | "
                f"{d['contact_recall'][sl].mean():.3f} | "
                f"{nonref:.3f}  | {phase_w:.3f}"
            )
        elif has_rel_hand and has_role:
            print(
                f"  {i:>2}  | {d['rel_anchor_err'][sl].mean():.3f}     | "
                f"{d['rel_hand_obj_quality'][sl].mean():.3f}    | "
                f"{d['active_tip_role_quality'][sl].mean():.3f}     | "
                f"{d['active_contact_role_quality'][sl].mean():.3f}      | "
                f"{d['nonref_contact_frac'][sl].mean():.3f}  | "
                f"{d['rel_palm_err'][sl].mean():.3f}   | {d['rel_tip_err'][sl].mean():.3f} | "
                f"{d['contact_loc_quality'][sl].mean():.3f}      | "
                f"{d['contact_precision'][sl].mean():.3f}     | "
                f"{d['contact_recall'][sl].mean():.3f} | "
                f"{d['palm_normal_obj_deg'][sl].mean():6.1f}   | "
                f"{d['flip_hinge'][sl].mean():.3f} | "
                f"{d['flip_gate'][sl].mean():.3f}"
            )
        elif has_rel_hand:
            print(
                f"  {i:>2}  | {d['rel_anchor_err'][sl].mean():.3f}     | "
                f"{d['rel_hand_obj_quality'][sl].mean():.3f}    | "
                f"{d['rel_hand_obj_mse'][sl].mean():.4f}     | "
                f"{d['rel_palm_err'][sl].mean():.3f}   | {d['rel_tip_err'][sl].mean():.3f} | "
                f"{d['contact_loc_quality'][sl].mean():.3f}      | "
                f"{d['contact_precision'][sl].mean():.3f}     | "
                f"{d['contact_recall'][sl].mean():.3f} | "
                f"{d['palm_normal_obj_deg'][sl].mean():6.1f}   | "
                f"{d['flip_hinge'][sl].mean():.3f} | "
                f"{d['flip_gate'][sl].mean():.3f}"
            )
        else:
            print(
                f"  {i:>2}  | {d['rel_anchor_err'][sl].mean():.3f}     | "
                f"{d['rel_palm_err'][sl].mean():.3f}   | {d['rel_tip_err'][sl].mean():.3f} | "
                f"{d['contact_loc_quality'][sl].mean():.3f}      | "
                f"{d['contact_precision'][sl].mean():.3f}     | "
                f"{d['contact_recall'][sl].mean():.3f} | "
                f"{d['palm_normal_obj_deg'][sl].mean():6.1f}   | "
                f"{d['flip_hinge'][sl].mean():.3f} | "
                f"{d['flip_gate'][sl].mean():.3f}"
            )
