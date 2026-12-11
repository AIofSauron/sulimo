"""DET_V3_NF_PAD_SUPPRESS: the near-field rows on the start pad are withheld, and nothing else is.

`gate_detector.nf_pad_withheld(obs, img_h)` is the rule (docs/V3_CANDIDATE.md "Near-field pad
suppression"). Checked here at the 960 tap (540 px tall), with the shapes measured on the label
sweep: the pad rows are ~850 x 50 px boxes whose bottom is the frame's last row.

  1. The pad row is withheld: hsv+centroid / hsv+nf-pair, bottom edge, aspect 17, height 9 %.
  2. Each condition alone keeps the row: not touching the bottom; touching the top too;
     aspect 5.9 < 6; height 16 % > 15 %; a fit (hsv+edges+solvepnp) or a v2 row of the same box.
  3. A seed keeps every row: any other sighting ranged at 2.9 m on the frame (a real gate that
     close is what the near-field modes exist for); 3.0 m does not.
  4. Off is off: with the flag at its default the list observe_all returns is not filtered
     (the flag is read at import; the gollum_0185 SAME check is the whole-run proof).
"""
import types

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_nf_pad_suppress")

import gate_detector as gd                            # noqa: E402

H = 540


def ob(method, box, range_m=1.3):
    return types.SimpleNamespace(method=method, bbox_used=box, range_m=range_m)


PAD = (40.0, 490.0, 890.0, 539.0)          # 850 x 49: aspect 17.3, height 9.1 %, bottom row


def test_pad_row_withheld():
    obs = [ob("hsv+centroid", PAD), ob("hsv+nf-pair", PAD), ob("hsv+nf-strip-beam", PAD)]
    assert gd.nf_pad_withheld(obs, H) == [0, 1, 2]


def test_each_condition_keeps_the_row():
    keep = {
        "above the bottom edge": ob("hsv+centroid", (40.0, 480.0, 890.0, 530.0)),
        "touches the top too": ob("hsv+centroid", (40.0, 0.0, 890.0, 539.0)),
        "aspect 5.9": ob("hsv+centroid", (40.0, 489.0, 40.0 + 5.9 * 50.0, 539.0)),
        "height 16 %": ob("hsv+centroid", (0.0, 539.0 - 0.16 * H, 959.0, 539.0)),
        "a fit": ob("hsv+edges+solvepnp", PAD, 8.0),
        "a v2 row": ob("v2+pnp+trusted+outer", PAD, 8.0),
    }
    for why, o in keep.items():
        assert gd.nf_pad_withheld([o], H) == [], f"{why}: withheld, expected kept"


def test_seed_keeps_everything():
    pad = ob("hsv+centroid", PAD)
    assert gd.nf_pad_withheld([pad, ob("hsv+edges+solvepnp", (300.0, 100.0, 600.0, 400.0), 2.9)], H) == []
    assert gd.nf_pad_withheld([pad, ob("hsv+edges+solvepnp", (300.0, 100.0, 600.0, 400.0), 3.0)], H) == [0]
    # a near-field row's own range (1.3 m) is not a seed
    assert gd.nf_pad_withheld([pad, ob("hsv+nf-pair", (300.0, 100.0, 600.0, 400.0), 1.3)], H) == [0]


def test_off_by_default():
    assert params.default("DET_V3_NF_PAD_SUPPRESS") is False
    assert gd.DET_V3_NF_PAD_SUPPRESS is False
