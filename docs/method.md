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
