# One detection in the body frame (FRD) at its capture time: map_fusion.Sighting.
float64 t_cap
int32 frame
int32 det
float64[3] pos_body         # FRD, m
bool has_normal
float64[3] normal_body
bool range_trusted          # false: bearing only
float64 range_sigma_m       # NaN: the fraction-of-range model
float64 reproj_px
float64 area_px
string method
bool opening_center
bool has_cov                # a measured pose covariance (pose_uncertainty.py); false: the fixed model
float64[9] pos_cov          # the gate centre's body-frame 3 x 3, row-major
float64 normal_sigma        # the normal's 1-sigma tilt, rad (NaN: none)
# A rank-k partial row (map_fusion.Partial; GSC, the out-of-frame net): only the k directions part_u measures are
# fused, with their own k x k covariance. part_k 0 (the default): an ordinary sighting, the part_* fields unread.
int32 part_k                # 0, or 1..3: how many directions are measured (3: a full fix with its own covariance)
bool part_alias             # the measured subspace is a 9t/9b alias (the same for either stack member)
float64[9] part_u           # the measured unit directions, body frame (FRD), 3 x k column-major: column j at 3j..3j+2
float64[9] part_r           # their k x k covariance, m^2, row-major (the first k*k entries)
string part_member          # the stack member GSC named from the image: "9t" / "9b"; "" none
bool frees_frame            # the judge freed this row from printed_on_red (verdict_reason ext_bg_behind): under gsc_policy frame it does not own the frame (bd_arms.py); false: ordinary
string corner_flags        # the main net's rows: each corner's refinement outcome, 8 chars in slot order (inner TL TR BR BL, outer TL TR BR BL):
                          # '-' absent, 'r' the net's value, 'R' refined, 'n' no edge, 's' past the shift bar, 'f' foreign-edge abstain; "" other rows
