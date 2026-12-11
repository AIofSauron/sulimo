# The detectors, in one page

Neel's explainer (2026-12-06), kept verbatim. Detail: [Use GSC](runbooks/use-gsc.md), [Run file](runbooks/run-file.md), the 0185 numbers in `diagnostics/2026-12-06_ml_only_mode/README.md`.

---

v1pv2: The classical detector that flew 0185, pretty good still.
 
V3: New classical detector that is more accurate and robust than v1pv2
 
ML: ML detector that should be the fastest (hasn't been measured on Orin yet) and is the most accurate
 
GSC: This is a fallback ML detector that works on partial gate sightings, mainly when you get close to a gate and can only see part of it. You can use it in combination with any of the main detectors above. If the main detector doesn't see any gates in a frame GSC's output is used. You can slap this onto any of the main detectors.
 
Recommended configs:
 
ML + GSC should be the most performant and work at 30 fps @ 25 W, needs to be benchmarked for speed
 
V3 + GSC finds fewer gates, should also work at 30 fps
 
ML or V3 by itself is also an option if GSC doesn't end up working, both should work at 30 fps but need to be benchmarked for speed
If GSC doesn't work ML by itself is the best choice.
 
v1pv2 is the as flown safe fallback
