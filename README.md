# XPv4 D=128 on the XENO-SPLAT-RAY (Veronese-Plücker) lifting

**Volumetric splat ray-tracing score over 2^20 splats at D = 128**, with the
XPv4 dual AABB/ball page hierarchy and a brute-force FP32 oracle.

3D splats are lifted with the 10-d Veronese-Plücker features, embedded in 128
dims (dims 10..127 are zero):

```
K(p) = [ x,y,z, x^2,y^2,z^2, xy,xz,yz, |p|^2 ]
Q    = [ 2b o_perp - g d, b d_x^2, b d_y^2, b d_z^2, 2b d_x d_y, 2b d_x d_z, 2b d_y d_z, -b ]
<Q,K(p)> = b|o_perp|^2 - b dist^2(p, ray) - g depth(p)
```

for a ray `(o,d)`, `|d|=1`, `o_perp = o - <o,d>d`. Keys are indexed into pages
of 256 and chunks of 16; each block stores the float box `[L,U]`, the centroid
`mu` and the exact radius `R = max_t ||K_t-mu||`. Pruning uses

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

Both terms are provably `>= max_t <Q,K_t>` (Hölder for the box, Cauchy-Schwarz
for the ball). Pages below `m_best-DP` contribute through their mean, chunks
below `m_best-DC` through theirs, the rest are evaluated exactly.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

```
Build+index: 997.7 ms (D=128, active=10, N=1048576, sigma=0.200)
Brute force FP32: 98.5 ms  max=1.40276 arg=117729 (needle=123456)
XPv4: 52.0 ms | hits=1/1 (arg=117729) | cos=1.000000 | dlogZ=0.00529 | chunks 26927/65536 (41.087%)
Bound check (UB >= true max): 0 violations over 69632 blocks
Note: dims 10..127 are zero-padded; they contribute 0 to every dot and bound.
exit 0
```

- **argmax exact**: XPv4 returns the same token as the exhaustive scan (the
  planted needle is not the argmax; a splat with a better ray score wins, and
  both paths agree on `117729`).
- **Softmax**: `cos = 1.0`, `dlogZ = 0.00529`.
- **Bound safety**: 0 violations over 4,096 pages + 65,536 chunks.
- **Pruning**: 41.087% of chunks opened -- weak, see below.

## Honest limits

- Only 10 of the 128 dimensions carry signal: the rest are zero-padded. They
  add nothing to any dot product or bound, so this is a D=128 *embedding* of a
  10-d lifting, not a genuinely 128-d feature map.
- Because the effective dimension is 10, the ball radius over a page is large
  relative to the score range and the bound prunes poorly (41% opened). This is
  a measured negative result, not a tuned demonstration.
- The bounds are evaluated in exact FP32 real arithmetic (the XPv4 algebra,
  not the int8 quantized production kernel).
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee.
- One synthetic dataset (page-clustered 3D splats). It is not a claim about a
  real renderer.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_splatray_d128.c -o xp_splatray_d128 -lm
./xp_splatray_d128                 # DP=1 DC=0.5 SIGMA=0.2
SIGMA=0.05 DP=2 DC=1 ./xp_splatray_d128
```

or `./run.sh` / `make run`.

## License

MIT.
