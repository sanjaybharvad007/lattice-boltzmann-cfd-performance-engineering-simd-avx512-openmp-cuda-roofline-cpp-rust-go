# The method

What every solver in this repository computes: the plain C baseline (`legacy/`), the C++ kernels
(`solver/`), the NumPy reference (`pylbm/reference.py`) and the unrun CUDA port (`cuda/`).

## The lattice Boltzmann method in one page

Instead of density and velocity, each node of a square grid holds nine numbers f_0 ... f_8: how much
fluid is at rest (0), moving to one of the four axis neighbours (1 to 4: east, north, west, south), or
to one of the four diagonal neighbours (5 to 8: north-east, north-west, south-west, south-east). The
direction vectors are c_i and each direction has a weight w_i: 4/9 for rest, 1/9 for the axes, 1/36 for
the diagonals.

Density and velocity are sums over the nine:

    rho = sum_i f_i            rho u = sum_i c_i f_i

One time step does two things at every node:

* **Streaming.** Each f_i moves one node along c_i.
* **Collision (BGK).** Each f_i relaxes towards an equilibrium that has the node's density and velocity:

      f_i <- f_i + (f_i_eq - f_i) / tau
      f_i_eq = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u.u)

This behaves like a fluid with kinematic viscosity `nu = (tau - 1/2) / 3` in units of grid spacing and
time step, as long as speeds are small compared with the lattice's speed of sound, 1/sqrt(3) (all cases
here stay below 0.1). `tau` must be above 1/2.

A body force g (used to drive channel flow) is added after collision: `f_i += 3 w_i c_i.g`. This is the
simplest forcing scheme and it is first-order; the validation shows what that costs.

## Walls

A solid node reflects: a population that would stream into a wall comes back along the opposite
direction ("halfway bounce-back": the wall is effectively halfway between the last fluid node and the
first solid node). If the wall moves with velocity u_w, the reflected population gains
`6 w_i c_i.u_w`. That is how the lid of the cavity drives the flow.

## One time step, as implemented

The stored state is the populations after collision. A step for the node at x:

1. **Pull.** For each direction i, take f_i from the node at x - c_i. If that node is solid, take
   instead the node's own f of the opposite direction, plus the moving-wall term.
2. **Collide** the nine pulled values and add the force.

All implementations do exactly this, with the arithmetic in the same order, which is why their results
can be compared bit for bit. Solid nodes hold fluid at rest (f_i = w_i) and take no part.

The reported velocity is that of the stored state. With a body force the physical velocity is half a
force step earlier: `u - g/2`.

## How the fast kernels get rid of the branch

"If that node is solid" in the inner loop defeats vectorization. The C++ solver removes it:

* Every array has a one-cell **halo** that is refreshed with the opposite edge before each step, so the
  periodic wrap-around needs no modulo.
* Before each step, for every (solid node, direction) pair that some fluid node will pull from (a
  **link**), the reflected value is written *into the solid node*. The main loop then pulls from x - c_i
  unconditionally, for all nodes, fluid or solid.
* After the main loop the solid nodes are put back to rest.

The link pass, the halo and the reset touch only boundaries. The main loop is nine loads from shifted
positions in nine arrays, the collision, nine stores.

## Files

Both formats are one line of text followed by raw little-endian arrays, row by row from y = 0.

    LBMCASE1 nx ny tau gx gy
        solid (1 byte per node), wall_ux, wall_uy, rho, ux, uy (8-byte floats)

    LBMFIELD1 nx ny steps
        rho, ux, uy (8-byte floats)

A case file is the whole problem: geometry, wall velocities, initial state, viscosity and force. The
Python package writes it and every solver reads it, so all of them start from the same bytes. In a
field file solid nodes have density 1 and velocity 0.

## The test problems

| Case | Geometry | Checked against |
|---|---|---|
| Taylor-Green vortex | periodic box, no walls | exact: kinetic energy decays as exp(-4 nu k^2 t), k = 2 pi / n |
| Channel | two walls, periodic along the flow, body force | exact: a parabola with peak g H^2 / (8 nu) |
| Lid-driven cavity | closed box, top wall moving | Ghia, Ghia and Shin (1982), Reynolds number 100 |
| Cylinder in a channel | as the channel, with a round obstacle | nothing: used for a picture and for timing |
