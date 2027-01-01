# A16 · Signed smallest-three packing with verified endpoint error bound

7B per quaternion (largest index and preserved sign + 3 int16),
16 blocks112B +32B counts +4B magic +32B checksum =180B wire.
Float32 equivalent324B, Euler int16 equivalent164B (same framing,
orientation-only). Signed Spin lift preserved; raw waveform/path
identity not restored. Verify exact format/checksum and proper unit
rotors. SO(3) distance using min(norm(q-p),norm(q+p)), angle
4asin(distance/2); sum of segment angles bounds path endpoint error
for unit vector, independent of readout.

All 174 actual HAPT observed trajectories, same A15 source:
reference endpoint error .08089825, packed .08089802, Euler .08089516
(no meaningful difference to source error). Mean quantization endpoint
delta .00006344 packed vs .00013574 Euler, max .00017135 vs .00037399.
174/174 strict triangle bound verified for both; mean bound .00033302
vs .00073226. Packed slightly larger than Euler but preserves signed
quaternion lift and has lower quantization error in this experiment.
No native speed/energy claim. 1/1 packing test including sign and tamper.
