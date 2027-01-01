# A12 · Local Spin(3) geometry, 64D without Clifford(64)

16 signed unit quaternions (16×4=64D, possible role split6/6/4),
local support masks, Hamilton product q_B q_A, inverse conjugate,
SO(3) sandwich action. q and -q differ as signed Spin but not as vector
action. Independent supported blocks stay exact, disjoint supports
commute, overlapping nonparallel axes generally do not. Identity and
path topology are separate. No runtime or classifier.

FIT learns rotations from paired 3D vectors by determinant-corrected
Kabsch, strict full rank. 12 independent synthetic worlds (8101..8112),
each 64 FIT vectors per operator, 32 CAL,128 independent HELD; supports
0..7 and4..11. Gaussian observation noise .01. Correct ordered AB RMSE
.002116, BA .002198; reverse AB .433690, identity 1.138078, shuffled
FIT pairs 2.067770. True order separation .433563; mean inverse max
1.61e-15, 18,432 protected coordinates exact. Equal effective DoF Euler
/Givens control .002116, max parity per panel ~1e-15; 48 float vs 64
for block rotation (without support metadata). Therefore quaternion
does not intrinsically beat equivalent SO(3) representations. Benefit
is explicit signed composition and local transport, not more expressive
than full rotation matrix. 2/2 focused unit tests.
