-- Benchmark records written by the sweep runner: one row per execution.
-- :records is the path of bench.jsonl. The Python wrapper (pylbm/analysis.py) runs one statement at a time.

-- name: load
CREATE OR REPLACE TABLE runs AS
SELECT label, kernel, "precision", nx, ny, threads, mlups, seconds, repeat
FROM read_json(:records, format = 'newline_delimited',
               columns = {label: 'VARCHAR', kernel: 'VARCHAR', "precision": 'VARCHAR', nx: 'INTEGER', ny: 'INTEGER', threads: 'INTEGER',
                          mlups: 'DOUBLE', seconds: 'DOUBLE', repeat: 'INTEGER', ok: 'BOOLEAN'})
WHERE ok;

-- name: medians
-- One row per configuration: the median over repeats, with the spread.
CREATE OR REPLACE TABLE medians AS
SELECT kernel, "precision", nx, ny, threads,
       count(*)                          AS repeats,
       median(mlups)                     AS mlups,
       min(mlups)                        AS slowest,
       max(mlups)                        AS fastest,
       (max(mlups) - min(mlups)) / median(mlups) AS spread
FROM runs
GROUP BY kernel, "precision", nx, ny, threads;

-- name: ladder
-- Each kernel against the legacy code at the same grid size: the optimization ladder.
SELECT m.nx, m.kernel, m."precision", m.threads,
       round(m.mlups, 1)                 AS mlups,
       round(m.mlups / base.mlups, 2)    AS speedup_over_legacy,
       round(m.spread, 3)                AS spread
FROM medians m
JOIN medians base ON base.kernel = 'legacy' AND base.nx = m.nx AND base.ny = m.ny
ORDER BY m.nx, m.mlups;

-- name: scaling
-- Two threads against one, per kernel and size. 1.0 is perfect scaling.
SELECT two.nx, two.kernel, two."precision",
       round(one.mlups, 1)                       AS one_thread,
       round(two.mlups, 1)                       AS two_threads,
       round(two.mlups / one.mlups / 2, 2)       AS efficiency
FROM medians two
JOIN medians one USING (kernel, "precision", nx, ny)
WHERE two.threads = 2 AND one.threads = 1
ORDER BY two.nx, two.kernel;

-- name: best
-- The fastest configuration at each size.
SELECT nx, arg_max(kernel, mlups) AS kernel, arg_max("precision", mlups) AS "precision", arg_max(threads, mlups) AS threads, round(max(mlups), 1) AS mlups
FROM medians
GROUP BY nx
ORDER BY nx;
