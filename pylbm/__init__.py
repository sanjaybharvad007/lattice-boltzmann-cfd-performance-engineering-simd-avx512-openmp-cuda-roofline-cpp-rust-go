"""The Python side of the lattice Boltzmann project.

lattice     the D2Q9 constants every implementation shares
fields      the case and field file formats
cases       the test problems: Taylor-Green vortex, channel flow, lid-driven cavity, flow past a cylinder
reference   the solver in NumPy, written for clarity; the compiled kernels are checked against it
runner      how to run the compiled solvers
validate    analytic solutions and published reference data
analysis    the DuckDB queries over benchmark records
"""
