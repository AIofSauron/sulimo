CURRENT_USE_THESE -- the ONLY models you need (updated 2026-12-08: GSC weights replaced by g04, the venue head edit; main net unchanged since 2026-11-23)
==================================================================

There are exactly TWO models, one per role. Use these and nothing else.
The same table is in the root README.md (section "Models").

  1. ML main net (ml_gsc) -- recommended since 2026-11-23
       ml_main_net/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx
         sha256 80f0ac0cf9182721be57a47cf2854752933f7f20c0e3393ff0969c1be821f35a
       ml_main_net/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx.json   (sidecar)
       ml_main_net/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx.dcc    (the DCC stage, run on the CPU)
     The previous main net's weights exactly, top-64, with its DCC stage moved to the CPU (decode rtmo_dcc_cpu):
     same accuracy, main net ~33 % faster. Engine: onboard/net_engine.py build <onnx> --decode rtmo_dcc_cpu

  2. GSC (ml_gsc -- the drone default -- v3_gsc and v1pv2_gsc) -- these weights recommended since 2026-12-08 (g04)
       gsc/gsc_e2l_640x384.qb_int8.onnx
         sha256 0768637d87a16a0ff74a1cc3192aba6c1266560fcadd533d86fcd82d40de92ad
       gsc/gsc_e2l_640x384.qb_int8.onnx.json   (sidecar)
       gsc/SHA256SUMS
     E2 L, qb INT8 QAT -- the default in every mode. Same file name and graph as before; 24 values of the float head
     (net.head.weight, face/side rows) changed for the dark, grainy venue (g04, branch venue-wsp README_g04.md).
     The previous weights (sha256 c1117ab4e256...) are in ../OBSOLETE_DO_NOT_USE/2026-12-08_gsc/.
     IMPORTANT: a machine that already has models/learned/gsc_e2l_640x384.qb_int8.int8.engine built from the old ONNX
     keeps running the OLD weights (gsc_node does not re-check an existing engine): delete that engine (and its .json)
     and rebuild it after fetching (docs/runbooks/get-the-models.md step 4).

support_not_models/ is NOT a model: the self-check clip (probe_clip.mkv + .pose.csv), the day-one preflight's
30 s replay excerpt (day_one_0200.*, from frodo 0200), and (2026-12-06) the timing clips of tools/time_detector.py
(timing_0185_stack / timing_0185_dense / timing_0200_dense .mkv + .pose.csv): real 0185 and 0200 footage, TIMING ONLY
(never fit, tune or score on them; Neel 2026-12-06).

Everything under ../OBSOLETE_DO_NOT_USE/ is NOT for use (the previous main net moved there on 2026-11-23, the previous GSC weights on 2026-12-08).

How to get them (from the repo root):
  tools/fetch_models.sh                 # copies this folder and checks every sha256 (manifest models-2026-12-08)
  tools/fetch_models.sh --verify-only   # re-check what is installed
The copy of this folder IN THE GIT REPOSITORY (ml_detector_models/) has no *.mkv, so that command skips the five clips of
support_not_models/. Fetch those from the release assets: tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1
They install at models/learned/<file>. Runbook: docs/runbooks/get-the-models.md

TensorRT engines are NOT here and are never copied between machines: an engine only loads on the TensorRT build and
GPU that made it. Build them on each machine (laptop or Jetson) from these ONNX files -- docs/runbooks/get-the-models.md
and docs/runbooks/deploy-and-fly.md (section 1b) give the commands; tools/preflight_day_one.py prints the exact command
if an engine is missing or does not load.
