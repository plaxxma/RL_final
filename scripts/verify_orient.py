"""Offline verification of a CONTACT-GATED palm-orientation reward (Stage-2 design).

Read-only analysis of analyze_play .npz rollouts. Does NOT touch env/reward code.
Tests whether an orientation term built from MANO-keypoint-derived palm frame
(palm_normal + palm_forward), gated multiplicatively by actual fingertip contact,
would (1) separate flip from aligned, (2) be ACTIVE (gate on) during the flip,
(3) give ZERO free bonus to air-mime (aligned but no contact), and (4) have a
magnitude that helps without dominating the object reward (~3.0).

Usage:
    python scripts/verify_orient.py logs/analysis/weighted0021_verify.npz \
                                     logs/analysis/base0255_verify.npz
"""
import sys
import numpy as np

FORCE_EPS = 0.01  # cfg.force_eps (contact detection threshold, identical all seqs)


def analyze(path):
    d = np.load(path)
    pn = d["palm_normal_deg"]        # (T,N) robot-vs-MANO-ref palm-normal angle
    pf = d["palm_forward_deg"]       # (T,N) wrist->middle_mcp direction angle
    cf = d["contact_force"]          # (T,N,5)
    cref = d["contact_ref"]          # (T,N,5)
    T, N = pn.shape

    # ---- contact gate definitions (data-derived, identical procedure all seqs) ----
    n_contact = (cf > FORCE_EPS).sum(axis=-1)          # (T,N) #fingers touching
    gate_any = n_contact >= 1
    gate_2 = n_contact >= 2
    # ref-active fingers (grasp expected); fraction actually touching
    ref_active = cref > 0.5                              # (T,N,5)
    ref_active_cnt = ref_active.sum(axis=-1)
    touching_ref = ((cf > FORCE_EPS) & ref_active).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        gate_frac = np.where(ref_active_cnt > 0, touching_ref / np.maximum(ref_active_cnt, 1), 0.0)

    # ---- masks ----
    flip = pn > 90.0
    aligned = pn < 30.0

    # restrict to frames where a grasp is REFERENCED (lift/manip window)
    lift = ref_active_cnt > 0
    print(f"\n=== {path}  T={T} N={N} ===")
    print(f"ref-grasp frames (lift window): {lift.mean()*100:5.1f}% of all frames")

    # ---- Q2 gate coverage during flip ----
    flip_lift = flip & lift
    print("\n[Q2] GATE COVERAGE during flip (in lift window):")
    print(f"  flip&lift frames: {flip_lift.mean()*100:5.1f}% of all")
    if flip_lift.sum() > 0:
        print(f"  of flip&lift: gate_any on = {gate_any[flip_lift].mean()*100:5.1f}%  "
              f"gate_2 on = {gate_2[flip_lift].mean()*100:5.1f}%  "
              f"mean gate_frac = {gate_frac[flip_lift].mean():.3f}")
        print(f"  -> gate ACTIVE during flip means the low orient-reward DOES apply to the flip grasp")

    # ---- Q3 air-mime: aligned but NOT touching ----
    print("\n[Q3] AIR-MIME check (palm aligned <30deg):")
    if aligned.sum() > 0:
        no_contact = ~gate_any
        air = aligned & no_contact
        print(f"  aligned frames: {aligned.mean()*100:5.1f}%  of those NO contact (air) = "
              f"{(air.sum()/max(aligned.sum(),1))*100:5.1f}%")
        print(f"  -> these air-aligned frames get orient-bonus=0 under the gate (no free carrot)")

    # ---- Q1 + Q4 separation & magnitude of gated orient reward ----
    # align_err = (1-cos(normal)) + 0.5*(1-cos(forward))   normal dominates, forward in-plane refine
    def align_err(pn_deg, pf_deg):
        cn = np.cos(np.deg2rad(pn_deg))
        cfwd = np.cos(np.deg2rad(pf_deg))
        return (1.0 - cn) + 0.5 * (1.0 - cfwd)

    ae = align_err(pn, pf)
    print("\n[Q1/Q4] GATED orient reward separation (flip vs aligned), among CONTACT frames:")
    print(f"  align_err: flip&contact mean={ae[flip & gate_any].mean():.3f}  "
          f"aligned&contact mean={ae[aligned & gate_any].mean():.3f}")
    for k in (1.0, 2.0, 4.0, 8.0):
        r = np.exp(-k * ae)
        rf = r[flip & gate_any]
        ra = r[aligned & gate_any]
        gap = (ra.mean() if ra.size else np.nan) - (rf.mean() if rf.size else np.nan)
        print(f"  k_orient={k:4.1f}:  r_flip={rf.mean() if rf.size else float('nan'):.3f}  "
              f"r_aligned={ra.mean() if ra.size else float('nan'):.3f}  "
              f"GAP={gap:.3f}   (x w_orient=0.5 -> contribution gap {0.5*gap:.3f})")

    # ---- per-phase gated orient (sanity: term tracks the flip trajectory) ----
    print("\n[phase] gated orient reward (k=2,w=0.5) per decile (gate_any):")
    k = 2.0
    r = np.exp(-k * ae)
    contrib = 0.5 * gate_any.astype(np.float32) * r
    edges = np.linspace(0, T, 11).astype(int)
    for i in range(10):
        sl = slice(edges[i], edges[i + 1])
        print(f"  f{edges[i]:4d}-{edges[i+1]:4d}: palmN={pn[sl].mean():6.1f}deg  "
              f"gate_any={gate_any[sl].mean()*100:5.1f}%  orient_contrib={contrib[sl].mean():.3f}")


def main():
    paths = sys.argv[1:]
    if not paths:
        paths = ["logs/analysis/weighted0021_verify.npz", "logs/analysis/base0255_verify.npz"]
    for p in paths:
        try:
            analyze(p)
        except FileNotFoundError:
            print(f"[skip] not found: {p}")


if __name__ == "__main__":
    main()
