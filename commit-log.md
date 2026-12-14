# v1 - First commit
21 Aug 2026
Working lab 3 code

# v2 - Streamed mode fixes and robot serial number recording
- Streamed mode fixes added to reduce jolting at start and end
- All robot-interfacing programs now record the serial number for hardware uniqueness

# v2.1 - Skeleton updates
- Skeletons changed. 
- new skeletons live in 
-- vision.py
-- handeye_gripper.py
-- key_control.py

# v3 - Streamed fix re-sync, NotImplementedError stubs, loader guards
## 12 Nov 2026
- key_control.py re-synced to Lab_3/src: priming tick, drain, settle poll and live q_rad refresh restored after the 11 Nov revert; streamed executors code-identical 
- <TO_FILL> in planners._profile_quintic replaced with a NotImplementedError stub; key_control imports again
- Camera/calibration loads guarded with a "copy your Lab 2 files into data/" message (ui_display, pnp_probe)

# v3.1 - Planners stub removed
## 12 Nov 2026
- Removed quintic stub from planners.py

# v4 - Wrist flip guard, cup tip protection and STRUCTURE.md update
## 12 Nov 2026
- Wrist-flip guard: _fine_plan rejects the whole move when any joint jumps more than IK_JUMP_DEG (10 deg) between consecutive fine steps
- Descent/seating z-floor now protects the cup tip, not the flange
- Seating readout measures against the destination block (dest_block), not the carried block
- PathRecorder buffers vias prompted before their segment opens, so they reach the saved plot
- CAMERA_INDEX default 4 to 0 (JOINT_LIMITS_DEG already defaults to the bench limits 80..270)
- docs/STRUCTURE.md synced with the reference copy's updated guide

# v4.1 - Minor fixes
## 13 Nov 2026
- PathRecorder: vias always held until the next transit starts, so later flights label their own vias (not "lift"/"retreat")
- Wrist-flip guard: first fine step compared against the arm's current joints; jump measured modulo 2pi so the +/-180 deg wrap is not read as a flip
- handeye_gripper: touch spread uses sample std (ddof=1), matching the reference copy

# v4.2 - Ferdis fix list from Nicolos Lab 3 run
## 19 Nov 2026
- gated_path: a held-[g] frame after the last step no longer indexes past the plan (crashed the gripper phases, whose loop stays open for [SPACE])
- Streamed executor streams joint targets (set_servo_angle_j) instead of Cartesian poses; priming sends the controller's own joint readout, which removes the start-of-run jolt (bench run still to confirm)
- Artefact frame renamed A -> W to match the handout: T_0_A/T_G_A are now T_0_W/T_G_W in handeye_gripper.py, its console output and gripper_calibration.npy keys
- one_shot_gate: warns which joints sit outside JOINT_LIMITS_DEG and what to do, instead of a cryptic "IK failed at transit step 1"
- Wrist-flip guard: jump now measured as the raw joint difference, NOT modulo 360 (reverses the v4.1 reading); a near-full turn such as J6 +179 -> -179 is no longer waved through as a 2-degree step


# v4.3 - Ferdis follow-ups
## 20 Nov 2026
- one_shot_gate: the joint-box warning now says to press Initial Position in UFactory Studio and try again, as the handout does (it was Manual Mode)
- handeye_gripper: the remaining A names renamed to W (corners_W, p_face_W, n_W, p_top_W, p_contact_W, p_W), plus the "Frame W" comment in aruco_artifact_detector.py


# v4.4 - self-checks for the student functions
## 11 Dec 2026
- handeye_gripper, key_control, vision: each student function now has a self-check that runs with no robot

# v4.5 - Docstring hints for stubs
## 14 Dec 2026
- All student stubs have hints explaining function roles and arguments. No functional changes.

# v4.6 - Ferdis patch applied
## 14 Dec 2026
- Added adversarial patch to vision.py
    - Checks against rectangular block to ensure correct silhouette
- Check tolerance changed

